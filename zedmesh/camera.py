"""ZED camera wrapper (live or SVO) plus pure, unit-testable helpers.

Coordinate frame: sl.COORDINATE_SYSTEM.IMAGE (x right, y down, z forward), units meters.
Poses returned are camera->world 4x4 matrices directly usable with Open3D
(extrinsic = inv(cam_to_world)).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

try:  # keep pure helpers importable even without the ZED SDK
    import pyzed.sl as sl
except Exception:  # pragma: no cover - depends on the machine
    sl = None


class ZedError(RuntimeError):
    """Camera error with a pt-BR, actionable message."""


# ----------------------------------------------------------------------------
# Configuration / data containers
# ----------------------------------------------------------------------------

@dataclass
class CameraConfig:
    svo_path: str | None = None       # replay an SVO instead of live camera
    resolution: str = "AUTO"          # AUTO | VGA | HD720 | HD1080 | HD1200 | HD2K
    fps: int = 0                      # 0 = SDK default for the resolution
    depth_mode: str = "AUTO"          # AUTO | NEURAL | NEURAL_LIGHT | NEURAL_PLUS | ULTRA | QUALITY | PERFORMANCE
    depth_min: float = 0.3
    depth_max: float = 3.0
    tracking_mode: str = "GEN_1"
    svo_realtime: bool = False
    record_svo: str | None = None     # path; H264, fallback H265 / LOSSLESS
    confidence_threshold: int = 50
    texture_confidence_threshold: int = 100


@dataclass
class Frame:
    color: np.ndarray        # HxWx3 uint8 RGB (contiguous copy)
    depth: np.ndarray        # HxW float32 meters, invalid/out-of-range -> 0.0 (contiguous copy)
    pose: np.ndarray         # 4x4 float64 camera->world (IMAGE frame)
    tracking_ok: bool
    tracking_state: str      # short name e.g. "OK", "SEARCHING", "OFF"
    timestamp_ns: int
    index: int               # grab counter


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


# ----------------------------------------------------------------------------
# Pure helpers
# ----------------------------------------------------------------------------

def sanitize_depth(depth, dmin: float, dmax: float) -> np.ndarray:
    """NaN / inf / <=0 / outside [dmin, dmax] -> 0. Returns a new contiguous float32 array."""
    d = np.asarray(depth, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d > 0.0) & (d >= dmin) & (d <= dmax)
    out = np.where(valid, d, np.float32(0.0)).astype(np.float32, copy=False)
    return np.ascontiguousarray(out)


def bgra_to_rgb(img) -> np.ndarray:
    """BGRA (HxWx4) or BGR (HxWx3) -> contiguous uint8 RGB copy. Grayscale HxW -> replicated RGB."""
    a = np.asarray(img)
    if a.ndim == 2:
        rgb = np.stack([a, a, a], axis=-1)
    elif a.ndim == 3 and a.shape[2] in (3, 4):
        rgb = a[:, :, 2::-1]
    else:
        raise ValueError(f"unsupported image shape {a.shape}")
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def resolution_candidates(res: str) -> list[str]:
    """'AUTO' -> ['HD720', 'VGA']; anything else -> [res] (upper-cased)."""
    r = str(res).strip().upper()
    if r == "AUTO":
        return ["HD720", "VGA"]
    return [r]


def depth_mode_candidates(mode: str) -> list[str]:
    """'AUTO' -> ['NEURAL', 'ULTRA', 'QUALITY']; anything else -> [mode] (upper-cased)."""
    m = str(mode).strip().upper()
    if m == "AUTO":
        return ["NEURAL", "ULTRA", "QUALITY"]
    return [m]


def pose_delta(a, b) -> tuple[float, float]:
    """(translation in m, rotation in degrees) between two 4x4 rigid transforms."""
    A = np.asarray(a, dtype=np.float64)
    B = np.asarray(b, dtype=np.float64)
    trans = float(np.linalg.norm(B[:3, 3] - A[:3, 3]))
    r_rel = A[:3, :3].T @ B[:3, :3]
    cos_angle = (float(np.trace(r_rel)) - 1.0) / 2.0
    cos_angle = min(1.0, max(-1.0, cos_angle))
    rot = math.degrees(math.acos(cos_angle))
    return trans, rot


_KNOWN_SIZES = {
    (672, 376): "VGA",
    (960, 600): "SVGA",
    (1280, 720): "HD720",
    (1920, 1080): "HD1080",
    (1920, 1200): "HD1200",
    (2208, 1242): "HD2K",
}


def _resolution_name_from_size(width: int, height: int) -> str:
    return _KNOWN_SIZES.get((int(width), int(height)), f"{int(width)}x{int(height)}")


# ----------------------------------------------------------------------------
# Camera wrapper
# ----------------------------------------------------------------------------

def _require_sdk() -> None:
    if sl is None:
        raise ZedError(
            "Não foi possível importar o pyzed (ZED SDK). Instale o ZED SDK e rode "
            "'python get_python_api.py' na pasta do SDK."
        )


def _enum(enum_cls, name: str, what: str):
    try:
        return enum_cls[str(name).strip().upper()]
    except KeyError:
        valid = ", ".join(k for k in enum_cls.__members__ if k != "LAST")
        raise ZedError(f"{what} inválido: '{name}'. Opções: {valid}") from None


def _ok(err) -> bool:
    """SDK 5: negative codes are warnings, SUCCESS is 0, positive codes are errors."""
    return err <= sl.ERROR_CODE.SUCCESS


def _err_name(err) -> str:
    return getattr(err, "name", str(err))


# Open errors meaning "this depth mode cannot run here" -> try next depth mode.
_DEPTH_MODE_ERRORS = ("NO_GPU_COMPATIBLE", "AI_MODEL_NOT_AVAILABLE", "NOT_ENOUGH_GPU_MEMORY",
                      "MODULE_NOT_COMPATIBLE_WITH_CUDA_VERSION")
# Open errors meaning "camera could not start at this resolution" -> try next resolution.
_SETUP_ERRORS = ("CAMERA_FAILED_TO_SETUP", "CAMERA_NOT_INITIALIZED", "LOW_USB_BANDWIDTH",
                 "CAMERA_EXCEEDS_BANDWIDTH", "INVALID_RESOLUTION", "CANNOT_START_CAMERA_STREAM",
                 "CAMERA_DETECTION_ISSUE", "FAILURE")
# Grab errors that will not go away by retrying.
_FATAL_GRAB_ERRORS = ("CAMERA_NOT_DETECTED", "CAMERA_NOT_INITIALIZED", "INVALID_SVO_FILE",
                      "CUDA_ERROR", "CORRUPTED_SDK_INSTALLATION", "DRIVER_FAILURE")
_MAX_CONSECUTIVE_GRAB_FAILURES = 300


def _open_hint(name: str) -> str:
    hints = {
        "CAMERA_NOT_DETECTED": "Câmera não detectada. Verifique o cabo USB e se outro programa "
                               "(ZED Explorer, ZED Depth Viewer, outro script) não está usando a câmera.",
        "CAMERA_FAILED_TO_SETUP": "A câmera não conseguiu iniciar. Use uma porta USB 3 direta (azul), "
                                  "sem hub, ou escolha uma resolução menor (--resolution VGA).",
        "LOW_USB_BANDWIDTH": "Banda USB insuficiente. Conecte em uma porta USB 3 direta.",
        "CAMERA_EXCEEDS_BANDWIDTH": "Banda USB insuficiente. Conecte em uma porta USB 3 direta.",
        "NO_GPU_COMPATIBLE": "A GPU não suporta este modo de profundidade. Use --depth-mode ULTRA ou QUALITY.",
        "INVALID_SVO_FILE": "Arquivo SVO inválido ou corrompido.",
        "NVIDIA_DRIVER_OUT_OF_DATE": "Driver NVIDIA desatualizado. Atualize o driver da placa de vídeo.",
        "NO_GPU_DETECTED": "Nenhuma GPU NVIDIA detectada. O ZED SDK precisa de uma GPU NVIDIA com CUDA.",
    }
    return hints.get(name, "Verifique a conexão da câmera e se nenhum outro programa a está usando.")


class ZedCamera:
    """Thin wrapper around sl.Camera with automatic depth-mode / resolution fallback."""

    def __init__(self, config: CameraConfig):
        _require_sdk()
        self.config = config
        self.info: dict = {}
        self._zed = None
        self._opened = False
        self._tracking = False
        self._recording = False
        self._svo_end = False
        self._index = 0
        self._consecutive_failures = 0
        self.corrupted_frames = 0
        self._intrinsics: Intrinsics | None = None
        self._runtime = sl.RuntimeParameters(
            confidence_threshold=int(config.confidence_threshold),
            texture_confidence_threshold=int(config.texture_confidence_threshold),
        )
        self._runtime.enable_fill_mode = False
        # Allocated once, reused for every frame.
        self._mat_image = sl.Mat()
        self._mat_depth = sl.Mat()
        self._pose = sl.Pose()

    # -- opening -------------------------------------------------------------

    def _make_init(self, depth_name: str, res_name: str | None):
        cfg = self.config
        init = sl.InitParameters()
        init.depth_mode = _enum(sl.DEPTH_MODE, depth_name, "Modo de profundidade")
        init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
        init.coordinate_units = sl.UNIT.METER
        init.depth_minimum_distance = float(cfg.depth_min)
        init.depth_maximum_distance = float(cfg.depth_max)
        init.sdk_verbose = 0
        if cfg.svo_path:
            init.set_from_svo_file(str(cfg.svo_path))
            init.svo_real_time_mode = bool(cfg.svo_realtime)
        else:
            init.camera_resolution = _enum(sl.RESOLUTION, res_name, "Resolução")
            init.camera_fps = int(cfg.fps)
            init.open_timeout_sec = 5.0
        return init

    def open(self) -> None:
        if self._opened:
            return
        cfg = self.config
        is_svo = bool(cfg.svo_path)
        if is_svo and not os.path.isfile(cfg.svo_path):
            raise FileNotFoundError(f"Arquivo SVO não encontrado: {cfg.svo_path}")

        depth_modes = depth_mode_candidates(cfg.depth_mode)
        resolutions: list[str | None] = [None] if is_svo else resolution_candidates(cfg.resolution)
        bad_resolutions: set[str] = set()
        usb_hint_shown = False
        attempts: list[str] = []

        for depth_name in depth_modes:
            for res_name in resolutions:
                if res_name is not None and res_name in bad_resolutions:
                    continue
                init = self._make_init(depth_name, res_name)
                zed = sl.Camera()
                label = f"{res_name or 'SVO'}/{depth_name}"
                print(f"[ZedMesh] Abrindo câmera ({label})...")
                err = zed.open(init)
                if _ok(err):
                    self._zed = zed
                    self._opened = True
                    self._finish_open(depth_name, res_name, is_svo)
                    return
                name = _err_name(err)
                attempts.append(f"{label}: {name}")
                try:
                    zed.close()
                except Exception:
                    pass

                if name in _DEPTH_MODE_ERRORS:
                    print(f"[ZedMesh] Modo de profundidade {depth_name} não suportado nesta GPU "
                          f"({name}); tentando o próximo.")
                    break  # next depth mode
                if name in _SETUP_ERRORS and not is_svo:
                    if res_name is not None:
                        bad_resolutions.add(res_name)
                    print(f"[ZedMesh] Falha ao iniciar em {res_name} ({name}); tentando a próxima resolução.")
                    if not usb_hint_shown:
                        print("[ZedMesh] Dica: conecte a câmera direto em uma porta USB 3 (sem hub) "
                              "para usar resoluções maiores.")
                        usb_hint_shown = True
                    continue  # next resolution
                # Anything else (camera not detected, invalid SVO, driver...) is fatal.
                raise ZedError(f"Não foi possível abrir a câmera ({name}). {_open_hint(name)}")

        raise ZedError(
            "Não foi possível abrir a câmera com nenhuma combinação de resolução/modo de profundidade. "
            f"Tentativas: {'; '.join(attempts) or 'nenhuma'}. "
            "Use uma porta USB 3 direta e tente --resolution VGA --depth-mode ULTRA."
        )

    def _finish_open(self, depth_name: str, res_name: str | None, is_svo: bool) -> None:
        cam_info = self._zed.get_camera_information()
        conf = cam_info.camera_configuration
        width, height = int(conf.resolution.width), int(conf.resolution.height)
        self.info = {
            "model": str(cam_info.camera_model),
            "serial": int(cam_info.serial_number),
            "resolution": res_name if res_name else _resolution_name_from_size(width, height),
            "width": width,
            "height": height,
            "fps": float(conf.fps),
            "depth_mode": depth_name,
            "svo": is_svo,
        }
        left = conf.calibration_parameters.left_cam
        self._intrinsics = Intrinsics(
            width=width, height=height,
            fx=float(left.fx), fy=float(left.fy), cx=float(left.cx), cy=float(left.cy),
        )
        print(f"[ZedMesh] Câmera aberta: {self.info['model']} #{self.info['serial']} "
              f"{self.info['resolution']} ({width}x{height}) @ {self.info['fps']:.0f} fps, "
              f"profundidade {depth_name}")
        if self.config.record_svo:
            self._start_recording(self.config.record_svo)

    def _start_recording(self, path: str) -> None:
        last = None
        for comp in ("H264", "H265", "LOSSLESS"):
            params = sl.RecordingParameters()
            params.video_filename = str(path)
            params.compression_mode = getattr(sl.SVO_COMPRESSION_MODE, comp)
            err = self._zed.enable_recording(params)
            if _ok(err):
                self._recording = True
                print(f"[ZedMesh] Gravando SVO em {path} (compressão {comp})")
                return
            last = _err_name(err)
            print(f"[ZedMesh] Gravação com {comp} falhou ({last}); tentando outra compressão.")
        self.close()
        raise ZedError(f"Não foi possível iniciar a gravação do SVO em '{path}' ({last}). "
                       "Verifique se a pasta existe e se há espaço em disco.")

    # -- tracking ------------------------------------------------------------

    def _check_open(self) -> None:
        if not self._opened:
            raise ZedError("A câmera não está aberta. Chame open() primeiro.")

    def enable_tracking(self) -> None:
        self._check_open()
        if self._tracking:
            return
        params = sl.PositionalTrackingParameters()
        params.mode = _enum(sl.POSITIONAL_TRACKING_MODE, self.config.tracking_mode, "Modo de rastreamento")
        params.set_floor_as_origin = False
        err = self._zed.enable_positional_tracking(params)
        if not _ok(err):
            raise ZedError(f"Não foi possível ativar o rastreamento de posição ({_err_name(err)}). "
                           "Tente --tracking GEN_1.")
        self._tracking = True

    def reset_tracking(self) -> None:
        self._check_open()
        if not self._tracking:
            return
        err = self._zed.reset_positional_tracking(sl.Transform())
        if not _ok(err):
            raise ZedError(f"Falha ao reiniciar o rastreamento ({_err_name(err)}).")

    # -- frames --------------------------------------------------------------

    def grab(self) -> bool:
        """True if a new frame is available. False at end of SVO or on transient errors.

        Raises ZedError only for fatal errors (camera unplugged, invalid SVO, ...) or after
        too many consecutive failures.
        """
        self._check_open()
        if self._svo_end:
            return False
        err = self._zed.grab(self._runtime)
        if _err_name(err) == "CORRUPTED_FRAME":
            # A warning code (<= SUCCESS), but the image has invalid colors: never fuse it.
            self.corrupted_frames += 1
            if self.corrupted_frames == 1:
                print("[ZedMesh] Aviso: quadro corrompido recebido da câmera (ignorado). "
                      "Se repetir, verifique o cabo/porta USB.")
            return False
        if _ok(err):
            self._index += 1
            self._consecutive_failures = 0
            return True
        name = _err_name(err)
        if name == "END_OF_SVOFILE_REACHED":
            self._svo_end = True
            return False
        if name in _FATAL_GRAB_ERRORS:
            raise ZedError(f"Erro fatal da câmera ({name}). {_open_hint(name)}")
        self._consecutive_failures += 1
        if self._consecutive_failures >= _MAX_CONSECUTIVE_GRAB_FAILURES:
            raise ZedError(f"A câmera parou de enviar imagens ({name}). {_open_hint(name)}")
        return False

    def is_svo_end(self) -> bool:
        return self._svo_end

    def get_frame(self) -> Frame:
        """Retrieve the last grabbed frame (left RGB, depth in meters, camera->world pose)."""
        self._check_open()
        self._zed.retrieve_image(self._mat_image, sl.VIEW.LEFT)
        self._zed.retrieve_measure(self._mat_depth, sl.MEASURE.DEPTH)
        color = bgra_to_rgb(self._mat_image.get_data())
        raw_depth = self._mat_depth.get_data()
        if raw_depth.ndim == 3:  # defensive: HxWx1
            raw_depth = raw_depth[:, :, 0]
        depth = sanitize_depth(raw_depth, self.config.depth_min, self.config.depth_max)

        if self._tracking:
            state = self._zed.get_position(self._pose, sl.REFERENCE_FRAME.WORLD)
            pose = np.array(self._pose.pose_data(sl.Transform()).m, dtype=np.float64, copy=True)
            state_name = _err_name(state)
            tracking_ok = state == sl.POSITIONAL_TRACKING_STATE.OK
        else:
            pose = np.eye(4, dtype=np.float64)
            state_name = "OFF"
            tracking_ok = False

        ts = int(self._zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds())
        return Frame(color=color, depth=depth, pose=pose, tracking_ok=bool(tracking_ok),
                     tracking_state=state_name, timestamp_ns=ts, index=self._index)

    # -- properties ----------------------------------------------------------

    @property
    def intrinsics(self) -> Intrinsics:
        self._check_open()
        return self._intrinsics

    @property
    def zed(self):
        return self._zed

    @property
    def runtime(self):
        return self._runtime

    @property
    def is_open(self) -> bool:
        return self._opened

    # -- shutdown ------------------------------------------------------------

    def close(self) -> None:
        """Disable recording/tracking and close the camera. Idempotent."""
        if not self._opened or self._zed is None:
            self._opened = False
            return
        zed = self._zed
        self._opened = False
        if self._recording:
            try:
                zed.disable_recording()
            except Exception:
                pass
            self._recording = False
        if self._tracking:
            try:
                zed.disable_positional_tracking()
            except Exception:
                pass
            self._tracking = False
        try:
            zed.close()
        except Exception:
            pass

    def __enter__(self) -> "ZedCamera":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self):  # best effort
        try:
            self.close()
        except Exception:
            pass
