"""Interactive scan loop: camera -> tracking -> fusion (TSDF or ZED spatial mapping) -> export.

Everything runs on the main thread except TSDF integration, which is delegated to an
``AsyncIntegrator`` worker so the UI never blocks. Whatever was captured is saved when the
user finishes (F/ENTER), closes the window, presses Ctrl+C, an SVO ends, ``max_seconds``
elapses, or an unexpected error happens mid-scan. Only an explicit double Q/ESC discards.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import hud, postprocess
from .camera import CameraConfig, Frame, ZedCamera
from .postprocess import PostOptions
from .presets import Preset

WINDOW_NAME = "ZedMesh"
MAX_DISPLAY_WIDTH = 1600          # composed window width cap (pixels)
LIVE3D_MIN_INTERVAL = 1.5         # s between live 3D refreshes (adaptive, see below)
LIVE3D_MAX_POINTS = 200_000
SPATIAL_PREVIEW_INTERVAL = 1.0    # s between spatial map preview requests
SPATIAL_PREVIEW_TIMEOUT = 5.0     # s before re-requesting a preview that never arrived
CAMERA_MARKER_INTERVAL = 0.1      # s between camera marker updates in the 3D view
QUIT_CONFIRM_SECONDS = 3.0

# BGR colors for the HUD
GREEN = (80, 220, 80)
YELLOW = (60, 220, 240)
ORANGE = (40, 160, 255)
RED = (60, 60, 255)
WHITE = (240, 240, 240)
GRAY = (190, 190, 190)

HELP_KEYS = [
    ("ESPACO", "iniciar/pausar"),
    ("R", "reiniciar"),
    ("F/ENTER", "finalizar e salvar"),
    ("D", "profundidade"),
    ("Q/ESC x2", "sair sem salvar"),
]

STATE_WAITING = "AGUARDANDO"
STATE_CAPTURING = "CAPTURANDO"
STATE_PAUSED = "PAUSADO"


@dataclass
class ScanOptions:
    preset: Preset
    out_dir: Path
    camera: CameraConfig       # depth_min/max already filled from preset by cli
    live3d: bool = True
    auto_postprocess: bool = True
    autostart: bool = False    # start capturing immediately (default: wait for SPACE)
    max_seconds: float = 0     # 0 = unlimited; >0 auto-finish (useful for SVO / tests)
    headless: bool = False     # no windows (SVO batch processing)


def post_options_from_preset(preset: Preset) -> PostOptions:
    """Default post-processing options for a preset (used by auto-postprocess and `process`)."""
    return PostOptions(
        keep_largest_component=preset.keep_largest_component,
        remove_plane=preset.remove_plane,
        target_triangles=preset.target_triangles,
    )


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _center_depth(depth: np.ndarray) -> float:
    """Median valid depth (m) in a small window at the image center, 0 if none."""
    h, w = depth.shape[:2]
    r = max(4, min(h, w) // 20)
    patch = depth[h // 2 - r:h // 2 + r, w // 2 - r:w // 2 + r]
    valid = patch[patch > 0]
    return float(np.median(valid)) if valid.size else 0.0


class _ScanSession:
    """Holds all mutable state of one scan run."""

    def __init__(self, opts: ScanOptions):
        self.opts = opts
        self.preset = opts.preset
        self.engine = opts.preset.engine
        self.svo = bool(opts.camera.svo_path)
        self.headless = bool(opts.headless)
        self.autostart = bool(opts.autostart or self.svo or self.headless)
        self.dmin = float(opts.camera.depth_min)
        self.dmax = float(opts.camera.depth_max)

        self.cam: ZedCamera | None = None
        # tsdf engine
        self.fusion = None
        self.selector = None
        self.integrator = None
        # spatial engine
        self.mapper = None
        self.mapper_started = False
        self.mapper_paused = False
        self.spatial_frames = 0
        self.preview_pending = False
        self.preview_requested_at = 0.0
        # ui
        self.live3d = None
        self.window_open = False
        self.show_depth = True
        self.quit_armed_until = 0.0
        self.last_live3d = 0.0
        self.live3d_interval = LIVE3D_MIN_INTERVAL
        self.last_marker = 0.0
        # run state
        self.state = STATE_WAITING
        self.status = "ok"           # ok | interrompido | cancelado | fim_svo | tempo_esgotado | janela_fechada | erro
        self.frames = 0
        self.tracking_lost_frames = 0
        self.capture_started_at: float | None = None
        self.capture_seconds = 0.0   # accumulated time spent in CAPTURANDO
        self.capture_resumed_at: float | None = None
        self.t_start = time.monotonic()
        self.fps = 0.0
        self._last_frame_t: float | None = None
        self.last_frame: Frame | None = None
        self._reported_error: BaseException | None = None

    # ------------------------------------------------------------------ setup
    def setup(self) -> None:
        print("Abrindo a câmera ZED...")
        self.cam = ZedCamera(self.opts.camera)
        self.cam.open()  # prints the chosen resolution / depth mode itself
        self.cam.enable_tracking()

        if self.engine == "tsdf":
            from .tsdf import AsyncIntegrator, KeyframeSelector, TsdfFusion

            p = self.preset
            self.fusion = TsdfFusion(self.cam.intrinsics, p.voxel_size, p.voxel_size * p.sdf_trunc_factor,
                                     self.dmin, self.dmax)
            self.selector = KeyframeSelector(p.keyframe_translation, p.keyframe_rotation_deg,
                                             p.max_integrate_every_n)
            self.integrator = AsyncIntegrator(self.fusion)
        elif self.engine == "spatial":
            from .spatial import SpatialMapper

            self.mapper = SpatialMapper(self.cam, self.preset.voxel_size, self.dmax, save_texture=True)
        else:
            raise ValueError(f"Motor desconhecido no preset: {self.engine!r}")

        if not self.headless:
            import cv2

            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            self.window_open = True
            if self.opts.live3d:
                try:
                    from .live3d import Live3DView

                    self.live3d = Live3DView()
                except Exception as exc:  # optional feature: never fatal
                    print(f"Aviso: visualização 3D desativada ({exc}).")
                    self.live3d = None

        if self.autostart:
            self.start_or_toggle()
        else:
            print("Pronto. Pressione ESPAÇO na janela 'ZedMesh' para começar a capturar.")

    # ---------------------------------------------------------------- control
    def start_or_toggle(self) -> None:
        now = time.monotonic()
        if self.state in (STATE_WAITING, STATE_PAUSED):
            if self.engine == "spatial":
                if not self.mapper_started:
                    self.mapper.start()
                    self.mapper_started = True
                    self.mapper_paused = False
                elif self.mapper_paused:
                    self.mapper.pause(False)
                    self.mapper_paused = False
            if self.capture_started_at is None:
                self.capture_started_at = now
            self.capture_resumed_at = now
            self.state = STATE_CAPTURING
            print("Capturando... mova a câmera devagar.")
        else:  # capturing -> paused
            if self.engine == "spatial" and self.mapper_started and not self.mapper_paused:
                self.mapper.pause(True)
                self.mapper_paused = True
            self._accumulate_capture_time(now)
            self.state = STATE_PAUSED
            print("Pausado.")

    def _accumulate_capture_time(self, now: float) -> None:
        if self.capture_resumed_at is not None:
            self.capture_seconds += now - self.capture_resumed_at
            self.capture_resumed_at = None

    def capture_elapsed(self) -> float:
        extra = (time.monotonic() - self.capture_resumed_at) if self.capture_resumed_at is not None else 0.0
        return self.capture_seconds + extra

    def reset(self) -> None:
        print("Reiniciando: rastreamento e reconstrução apagados.")
        if self.engine == "tsdf":
            self.integrator.flush(timeout=30)
            self.fusion.reset()
            self.selector.reset()
        else:
            if self.mapper_started:
                self.mapper.stop()
            self.mapper_started = False
            self.mapper_paused = False
            self.spatial_frames = 0
            self.preview_pending = False
        self.cam.reset_tracking()
        self._accumulate_capture_time(time.monotonic())
        self.capture_seconds = 0.0
        self.capture_started_at = None
        self.state = STATE_WAITING
        if self.live3d is not None:
            try:
                self.live3d.clear()
            except Exception:
                pass
        self.last_live3d = 0.0
        self.live3d_interval = LIVE3D_MIN_INTERVAL

    def n_integrated(self) -> int:
        if self.engine == "tsdf":
            return int(self.fusion.n_integrated) if self.fusion is not None else 0
        return self.spatial_frames

    def has_data(self) -> bool:
        if self.engine == "tsdf":
            return self.fusion is not None and (
                self.fusion.n_integrated > 0 or (self.integrator is not None and self.frames > 0))
        return self.mapper_started

    # ------------------------------------------------------------------- loop
    def loop(self) -> None:
        max_seconds = float(self.opts.max_seconds or 0)
        while True:
            got = self.cam.grab()
            if not got:
                if self.cam.is_svo_end():
                    print("Fim do arquivo SVO.")
                    self.status = "fim_svo"
                    return
                # transient grab failure: keep the UI alive
                if not self.headless and not self.handle_ui(None):
                    return
                continue

            frame = self.cam.get_frame()
            self.last_frame = frame
            self.frames += 1
            now = time.monotonic()
            if self._last_frame_t is not None:
                dt = now - self._last_frame_t
                if dt > 0:
                    inst = 1.0 / dt
                    self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
            self._last_frame_t = now

            if not frame.tracking_ok:
                self.tracking_lost_frames += 1

            if self.state == STATE_CAPTURING and frame.tracking_ok:
                if self.engine == "tsdf":
                    if self.selector.should_integrate(frame.pose, frame.index):
                        # offline (SVO / headless): never drop a keyframe, wait for the worker
                        queued = self.integrator.submit(frame.color, frame.depth, frame.pose,
                                                        block=self.svo or self.headless)
                        if not queued:
                            # dropped (queue full): let the next frame become the keyframe
                            self.selector.undo()
                else:
                    self.spatial_frames += 1

            err = getattr(self.integrator, "error", None) if self.integrator is not None else None
            if err is not None and err is not self._reported_error:
                # the worker keeps running; report once and continue
                print(f"Aviso: falha ao integrar um quadro ({err}).")
                self._reported_error = err

            if max_seconds > 0 and self.capture_started_at is not None and self.capture_elapsed() >= max_seconds:
                print(f"Tempo máximo atingido ({max_seconds:.0f} s).")
                self.status = "tempo_esgotado"
                return

            if self.headless:
                if self.frames % 100 == 0:
                    print(f"  quadros: {self.frames} | integrados: {self.n_integrated()}")
                continue

            self.update_live3d(frame)
            if not self.handle_ui(frame):
                return

    # --------------------------------------------------------------- live 3D
    def update_live3d(self, frame: Frame) -> None:
        if self.live3d is None:
            return
        now = time.monotonic()
        try:
            if self.engine == "tsdf":
                if self.state == STATE_CAPTURING and now - self.last_live3d >= self.live3d_interval:
                    t0 = time.monotonic()
                    pcd = self.fusion.extract_point_cloud()
                    voxel = self.preset.voxel_size * 2.0
                    tries = 0
                    while len(pcd.points) > LIVE3D_MAX_POINTS and tries < 8:
                        pcd = pcd.voxel_down_sample(voxel)
                        voxel *= 1.5
                        tries += 1
                    if len(pcd.points) > 0:
                        self.live3d.update(pcd)
                    cost = time.monotonic() - t0
                    # adaptive: never spend more than ~10% of the time extracting previews
                    self.live3d_interval = max(LIVE3D_MIN_INTERVAL, cost * 10.0)
                    self.last_live3d = time.monotonic()
            elif self.mapper_started and not self.mapper_paused:
                if self.preview_pending:
                    mesh = self.mapper.poll_preview()
                    if mesh is not None:
                        self.preview_pending = False
                        if len(mesh.triangles) > 0:
                            self.live3d.update(mesh)
                    elif now - self.preview_requested_at > SPATIAL_PREVIEW_TIMEOUT:
                        self.preview_pending = False
                elif now - self.preview_requested_at >= SPATIAL_PREVIEW_INTERVAL:
                    self.mapper.request_preview()
                    self.preview_pending = True
                    self.preview_requested_at = now

            if frame.tracking_ok and now - self.last_marker >= CAMERA_MARKER_INTERVAL:
                self.live3d.update_camera_marker(frame.pose)
                self.last_marker = now
            if not self.live3d.tick():
                print("Janela 3D fechada (o scan continua).")
                self.live3d.close()
                self.live3d = None
        except Exception as exc:
            print(f"Aviso: visualização 3D desativada ({exc}).")
            try:
                self.live3d.close()
            except Exception:
                pass
            self.live3d = None

    # -------------------------------------------------------------------- UI
    def status_lines(self, frame: Frame | None) -> list[tuple[str, tuple]]:
        color = {STATE_WAITING: YELLOW, STATE_CAPTURING: GREEN, STATE_PAUSED: ORANGE}[self.state]
        lines: list[tuple[str, tuple]] = [(f"Estado: {self.state}", color)]
        if frame is not None:
            if frame.tracking_ok:
                lines.append(("Rastreamento: OK", GREEN))
            else:
                lines.append((f"Rastreamento perdido - volte devagar ({frame.tracking_state})", RED))
        lines.append((f"Quadros integrados: {self.n_integrated()}  (lidos: {self.frames})", WHITE))
        lines.append((f"FPS: {self.fps:.1f}", WHITE))
        dist = _center_depth(frame.depth) if frame is not None else 0.0
        dist_txt = f"{dist:.2f} m" if dist > 0 else "--"
        lines.append((f"Faixa: {self.dmin:.2f}-{self.dmax:.2f} m  centro: {dist_txt}", WHITE))
        if self.engine == "tsdf":
            pending = getattr(self.integrator, "pending", 0)
            dropped = getattr(self.integrator, "dropped", 0)
            lines.append((f"Fila: {pending}  descartados: {dropped}", GRAY))
            if self._reported_error is not None:
                lines.append(("Erro na integracao (veja o terminal)", RED))
        else:
            map_state = "--"
            if self.mapper_started:
                try:
                    map_state = self.mapper.state()
                except Exception:
                    map_state = "?"
            lines.append((f"Mapa ZED: {map_state}", GRAY))
        lines.append((f"Tempo: {_fmt_duration(self.capture_elapsed())}", WHITE))
        if time.monotonic() < self.quit_armed_until:
            lines.append(("Pressione Q de novo para SAIR SEM SALVAR", RED))
        return lines

    def render(self, frame: Frame) -> np.ndarray:
        import cv2

        color = frame.color
        depth = frame.depth
        h, w = color.shape[:2]
        panels = 2 if self.show_depth else 1
        scale = min(1.0, MAX_DISPLAY_WIDTH / float(w * panels))
        if scale < 1.0:
            size = (max(1, int(w * scale)), max(1, int(h * scale)))
            color = cv2.resize(color, size, interpolation=cv2.INTER_AREA)
            depth = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
        left = cv2.cvtColor(np.ascontiguousarray(color), cv2.COLOR_RGB2BGR)
        left = hud.overlay_range_mask(left, depth, self.dmin, self.dmax)
        left = hud.draw_status(left, self.status_lines(frame))
        if self.show_depth:
            right = hud.depth_colormap(depth, self.dmin, self.dmax)
            img = hud.compose(left, right)
        else:
            img = left
        return hud.draw_help(img, HELP_KEYS)

    def handle_ui(self, frame: Frame | None) -> bool:
        """Draw + process keys. Returns False when the loop must end."""
        import cv2

        if frame is not None:
            cv2.imshow(WINDOW_NAME, self.render(frame))
        key = cv2.waitKey(1)
        # window closed by the user (X button) -> finish and save
        try:
            visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            visible = 0
        if visible < 1:
            print("Janela fechada: finalizando e salvando.")
            self.window_open = False
            self.status = "janela_fechada"
            return False
        if key < 0:
            return True
        key &= 0xFF
        if key in (ord("q"), ord("Q"), 27):
            now = time.monotonic()
            if now < self.quit_armed_until:
                self.status = "cancelado"
                print("Saindo sem salvar.")
                return False
            self.quit_armed_until = now + QUIT_CONFIRM_SECONDS
            print("Pressione Q (ou ESC) de novo em 3 s para sair SEM salvar.")
            return True
        self.quit_armed_until = 0.0
        if key == 32:
            self.start_or_toggle()
        elif key in (ord("r"), ord("R")):
            self.reset()
        elif key in (ord("f"), ord("F"), 13, 10):
            print("Finalizando...")
            self.status = "ok"
            return False
        elif key in (ord("d"), ord("D")):
            self.show_depth = not self.show_depth
        return True

    # --------------------------------------------------------------- finish
    def finalize(self) -> dict:
        """Extract the reconstruction, save raw + post-processed files and scan.json."""
        out_dir = Path(self.opts.out_dir)
        self._accumulate_capture_time(time.monotonic())
        summary: dict = {
            "status": self.status,
            "preset": self.preset.name,
            "engine": self.engine,
            "camera": dict(self.cam.info) if self.cam is not None else {},
            "svo": self.opts.camera.svo_path,
            "frames": self.frames,
            "tracking_lost_frames": self.tracking_lost_frames,
            "integrated": 0,
            "duration_s": round(time.monotonic() - self.t_start, 2),
            "capture_s": round(self.capture_seconds, 2),
            "date": datetime.now().isoformat(timespec="seconds"),
            "out_dir": str(out_dir),
            "files": {},
            "vertices": 0,
            "triangles": 0,
            "steps": [],
        }
        if self.status == "cancelado":
            return summary

        raw_mesh = None
        if self.engine == "tsdf" and self.fusion is not None:
            print("Aguardando a integração dos últimos quadros...")
            try:
                self.integrator.flush(timeout=120)
            except Exception as exc:
                print(f"Aviso: falha ao esvaziar a fila de integração ({exc}).")
            summary["dropped"] = int(getattr(self.integrator, "dropped", 0) or 0)
            summary["integrated"] = int(self.fusion.n_integrated)
            if self.fusion.n_integrated > 0:
                print("Extraindo a malha (pode levar alguns segundos)...")
                raw_mesh = self.fusion.extract_mesh()
        elif self.engine == "spatial" and self.mapper is not None and self.mapper_started:
            summary["integrated"] = self.spatial_frames
            print("Extraindo o mapa espacial da ZED (pode levar alguns segundos)...")
            out_dir.mkdir(parents=True, exist_ok=True)
            res = self.mapper.finish(out_dir)
            if res.get("textured_obj"):
                summary["files"]["zed_textured_obj"] = str(res["textured_obj"])
            raw_mesh = res.get("o3d_mesh")

        if raw_mesh is None or len(raw_mesh.triangles) == 0:
            print("Nada foi reconstruído: nenhuma superfície dentro da faixa de profundidade "
                  f"({self.dmin:.2f}-{self.dmax:.2f} m). Aproxime a câmera do objeto ou use outro preset. "
                  "Nenhuma malha salva.")
            if summary["files"] or self.frames > 0:
                self._write_json(out_dir, summary)
            return summary

        import open3d as o3d

        out_dir.mkdir(parents=True, exist_ok=True)
        raw_path = out_dir / "raw_mesh.ply"
        o3d.io.write_triangle_mesh(str(raw_path), raw_mesh)
        summary["files"]["raw_mesh"] = str(raw_path)
        summary["vertices"] = len(raw_mesh.vertices)
        summary["triangles"] = len(raw_mesh.triangles)
        print(f"Malha bruta salva: {raw_path} ({len(raw_mesh.vertices)} vértices, "
              f"{len(raw_mesh.triangles)} triângulos)")

        if self.opts.auto_postprocess:
            print("Pós-processando (limpeza, decimação, exportação)...")
            try:
                result = postprocess.run(raw_mesh, post_options_from_preset(self.preset), out_dir, "modelo")
                for fmt, path in (result.get("files") or {}).items():
                    summary["files"][f"modelo_{fmt}"] = str(path)
                summary["vertices"] = int(result.get("vertices", summary["vertices"]))
                summary["triangles"] = int(result.get("triangles", summary["triangles"]))
                summary["steps"] = list(result.get("steps", []))
            except Exception as exc:
                print(f"Aviso: o pós-processamento falhou ({exc}). A malha bruta foi mantida; "
                      f"tente: python -m zedmesh process \"{raw_path}\"")
                summary["postprocess_error"] = str(exc)

        self._write_json(out_dir, summary)
        return summary

    @staticmethod
    def _write_json(out_dir: Path, summary: dict) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "scan.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)
        summary["files"]["scan_json"] = str(path)

    # -------------------------------------------------------------- cleanup
    def cleanup(self) -> None:
        def safe(fn, *args):
            try:
                fn(*args)
            except Exception:
                pass

        if self.integrator is not None:
            safe(self.integrator.stop)
        if self.mapper is not None and self.mapper_started:
            safe(self.mapper.stop)
            self.mapper_started = False
        if self.live3d is not None:
            safe(self.live3d.close)
            self.live3d = None
        if not self.headless:
            try:
                import cv2

                cv2.destroyAllWindows()
                cv2.waitKey(1)
            except Exception:
                pass
        if self.cam is not None:
            safe(self.cam.close)


def _print_summary(summary: dict) -> None:
    status_txt = {
        "ok": "concluido",
        "interrompido": "interrompido (Ctrl+C) - o que foi capturado foi salvo",
        "cancelado": "cancelado pelo usuário (nada salvo)",
        "fim_svo": "fim do arquivo SVO",
        "tempo_esgotado": "tempo máximo atingido",
        "janela_fechada": "janela fechada",
        "erro": "erro durante o scan - o que foi capturado foi salvo",
    }.get(summary.get("status", ""), summary.get("status", ""))
    print()
    print("=" * 60)
    print(f"Resumo do scan: {status_txt}")
    print(f"  Preset: {summary.get('preset')} (motor {summary.get('engine')})")
    print(f"  Quadros lidos: {summary.get('frames')} | integrados: {summary.get('integrated')}")
    print(f"  Tempo de captura: {_fmt_duration(summary.get('capture_s', 0))}")
    if summary.get("triangles"):
        print(f"  Malha final: {summary.get('vertices')} vértices, {summary.get('triangles')} triângulos")
    files = summary.get("files") or {}
    if files:
        print("  Arquivos:")
        for key, path in files.items():
            print(f"    {key}: {path}")
    print("=" * 60)


def run_scan(opts: ScanOptions) -> dict:
    """Run an interactive (or headless/SVO) scan. Returns the summary also written to scan.json."""
    session = _ScanSession(opts)
    summary: dict = {}
    error: BaseException | None = None
    try:
        session.setup()
        session.loop()
    except KeyboardInterrupt:
        print("\nCtrl+C recebido: salvando o que foi capturado...")
        session.status = "interrompido"
    except BaseException as exc:  # save what we have, then re-raise
        error = exc
        if session.cam is not None and session.has_data():
            print(f"\nErro durante o scan ({exc}). Tentando salvar o que foi capturado...")
        session.status = "erro"
    finally:
        try:
            if session.cam is not None and (error is None or session.has_data()):
                summary = session.finalize()
        except KeyboardInterrupt:
            print("Salvamento interrompido.")
        except Exception as exc:
            print(f"Erro ao salvar o scan: {exc}")
            if error is None:
                error = exc
        finally:
            session.cleanup()
    if error is not None:
        raise error
    if summary:
        _print_summary(summary)
    return summary
