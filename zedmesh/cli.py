"""Command line interface: info | scan | process | view (help text in pt-BR)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

from . import __version__
from .presets import PRESETS, get_preset

RESOLUTIONS = ["AUTO", "VGA", "HD720", "HD1080", "HD1200", "HD2K"]
DEPTH_MODES = ["AUTO", "NEURAL", "NEURAL_LIGHT", "NEURAL_PLUS", "ULTRA", "QUALITY", "PERFORMANCE"]
TRACKING_MODES = ["GEN_1", "GEN_2", "GEN_3"]
FORMATS = ("ply", "obj", "stl")


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _user_error_types() -> tuple:
    """Exceptions reported as a short pt-BR message (no traceback)."""
    types: list[type] = [FileNotFoundError, KeyError, ValueError]
    try:
        from .camera import ZedError

        types.insert(0, ZedError)
    except Exception:
        pass
    return tuple(types)


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"número inválido: {text!r}")
    if value <= 0:
        raise argparse.ArgumentTypeError(f"o valor deve ser maior que zero: {text!r}")
    return value


def _non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"número inteiro inválido: {text!r}")
    if value < 0:
        raise argparse.ArgumentTypeError(f"o valor não pode ser negativo: {text!r}")
    return value


def _formats(text: str) -> tuple:
    items = tuple(f.strip().lower().lstrip(".") for f in text.split(",") if f.strip())
    bad = [f for f in items if f not in FORMATS]
    if not items or bad:
        raise argparse.ArgumentTypeError(
            f"formatos inválidos: {', '.join(bad) or text!r} (use uma lista de: {','.join(FORMATS)})")
    return items


def _upper_choice(choices: list[str]):
    def parse(text: str) -> str:
        value = text.strip().upper()
        if value not in choices:
            raise argparse.ArgumentTypeError(f"valor inválido: {text!r} (opções: {', '.join(choices)})")
        return value
    return parse


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    preset_names = list(PRESETS.keys())
    preset_help = "; ".join(f"{name}: {PRESETS[name].description}" for name in preset_names)

    parser = argparse.ArgumentParser(
        prog="python -m zedmesh",
        description="ZedMesh - transforma a câmera ZED 2i em um scanner 3D (malhas PLY/OBJ/STL).",
        epilog="Use 'python -m zedmesh <comando> --help' para ver as opções de cada comando.",
    )
    parser.add_argument("--version", action="version", version=f"ZedMesh {__version__}")
    parser.add_argument("--debug", action="store_true", help="mostra o traceback completo em caso de erro")
    sub = parser.add_subparsers(dest="command", metavar="COMANDO")

    # info -------------------------------------------------------------------
    p_info = sub.add_parser("info", help="lista as câmeras e testa a abertura (resolução, modo de profundidade)",
                            description="Lista as câmeras ZED conectadas, abre a câmera e mostra a resolução "
                                        "e o modo de profundidade escolhidos e os parâmetros intrínsecos.")
    p_info.add_argument("--resolution", type=_upper_choice(RESOLUTIONS), default="AUTO",
                        help="resolução a testar (padrão: AUTO = tenta HD720 e depois VGA)")
    p_info.add_argument("--depth-mode", type=_upper_choice(DEPTH_MODES), default="AUTO",
                        help="modo de profundidade a testar (padrão: AUTO = NEURAL, depois ULTRA, depois QUALITY)")

    # scan -------------------------------------------------------------------
    p_scan = sub.add_parser("scan", help="faz um scan 3D interativo (ou processa um arquivo SVO)",
                            description="Abre a câmera (ou um arquivo SVO) e reconstrói uma malha 3D. "
                                        "Teclas na janela: ESPAÇO iniciar/pausar, R reiniciar, F ou ENTER "
                                        "finalizar e salvar, D mostra/esconde a profundidade, Q/ESC duas vezes "
                                        "sai sem salvar. Ctrl+C no terminal também salva o que foi capturado.")
    p_scan.add_argument("--preset", choices=preset_names, default="objeto",
                        help=f"tipo de scan (padrão: objeto). {preset_help}")
    p_scan.add_argument("--out", metavar="PASTA",
                        help="pasta de saída (padrão: scans/AAAAMMDD_HHMMSS_<preset ou nome>)")
    p_scan.add_argument("--name", metavar="NOME", help="nome do scan, usado no nome da pasta de saída")
    p_scan.add_argument("--resolution", type=_upper_choice(RESOLUTIONS), default="AUTO",
                        help="resolução da câmera: AUTO|VGA|HD720|HD1080|HD1200|HD2K (padrão: AUTO, com fallback "
                             "para VGA se a porta USB não aguentar)")
    p_scan.add_argument("--depth-mode", type=_upper_choice(DEPTH_MODES), default="AUTO",
                        help="modo de profundidade: AUTO|NEURAL|NEURAL_LIGHT|NEURAL_PLUS|ULTRA|QUALITY|PERFORMANCE "
                             "(padrão: AUTO = NEURAL se a GPU suportar, senão ULTRA)")
    p_scan.add_argument("--tracking", type=_upper_choice(TRACKING_MODES), default="GEN_1",
                        help="modo de rastreamento posicional: GEN_1|GEN_2|GEN_3 (padrão: GEN_1)")
    p_scan.add_argument("--min-depth", type=_positive_float, metavar="M",
                        help="distância mínima em metros (padrão: do preset)")
    p_scan.add_argument("--max-depth", type=_positive_float, metavar="M",
                        help="distância máxima em metros (padrão: do preset)")
    p_scan.add_argument("--voxel", type=_positive_float, metavar="M",
                        help="tamanho do voxel / resolução do mapa em metros (padrão: do preset; menor = mais "
                             "detalhe e mais memória)")
    p_scan.add_argument("--record", metavar="ARQUIVO.svo",
                        help="grava também um arquivo SVO (vídeo + profundidade) para reprocessar depois")
    p_scan.add_argument("--svo", metavar="ARQUIVO.svo",
                        help="usa um arquivo SVO gravado em vez da câmera ao vivo (inicia automaticamente)")
    p_scan.add_argument("--no-3d", action="store_true", help="não abre a janela de visualização 3D ao vivo")
    p_scan.add_argument("--no-post", action="store_true",
                        help="não faz o pós-processamento automático (salva só a malha bruta)")
    p_scan.add_argument("--autostart", action="store_true",
                        help="começa a capturar imediatamente, sem esperar o ESPAÇO")
    p_scan.add_argument("--max-seconds", type=float, default=0, metavar="S",
                        help="finaliza automaticamente após S segundos de captura (0 = sem limite)")
    p_scan.add_argument("--headless", action="store_true",
                        help="sem janelas (útil para processar SVO em lote); implica --autostart")

    # process ----------------------------------------------------------------
    p_proc = sub.add_parser("process", help="pós-processa uma malha (limpeza, Poisson, suavização, exportação)",
                            description="Pós-processa uma malha ou nuvem de pontos (.ply/.obj/.stl) ou a pasta de "
                                        "um scan (usa raw_mesh.ply). Os padrões vêm do preset; as opções abaixo "
                                        "os substituem.")
    p_proc.add_argument("entrada", metavar="ENTRADA",
                        help="arquivo .ply/.obj/.stl ou pasta de um scan (contendo raw_mesh.ply)")
    p_proc.add_argument("--out", metavar="PASTA",
                        help="pasta de saída (padrão: <pasta da entrada>/processado_AAAAMMDD_HHMMSS)")
    p_proc.add_argument("--preset", choices=preset_names, default=None,
                        help="preset usado para os padrões (padrão: o do scan.json da pasta, ou 'objeto')")
    p_proc.add_argument("--poisson", action="store_true",
                        help="reconstrói uma superfície fechada (Poisson) - bom para impressão 3D")
    p_proc.add_argument("--poisson-depth", type=_non_negative_int, default=9, metavar="N",
                        help="profundidade do Poisson (padrão: 9; 10-11 = mais detalhe, mais lento)")
    p_proc.add_argument("--keep-largest", action=argparse.BooleanOptionalAction, default=None,
                        help="mantém só o maior pedaço conectado (padrão: do preset)")
    p_proc.add_argument("--remove-plane", action=argparse.BooleanOptionalAction, default=None,
                        help="remove o plano dominante (mesa/chão) (padrão: do preset)")
    p_proc.add_argument("--smooth", type=_non_negative_int, default=None, metavar="N",
                        help="iterações de suavização Taubin (padrão: 0)")
    p_proc.add_argument("--target-tris", type=_non_negative_int, default=None, metavar="N",
                        help="número alvo de triângulos na decimação (0 = não reduz; padrão: do preset)")
    p_proc.add_argument("--fill-holes", action="store_true", help="tenta fechar buracos pequenos")
    p_proc.add_argument("--scale", type=_positive_float, default=1.0, metavar="S",
                        help="escala na exportação (padrão: 1 = metros; 1000 = milímetros)")
    p_proc.add_argument("--no-y-up", action="store_true",
                        help="não converte para Y para cima (mantém o sistema da câmera: Y para baixo, Z para frente)")
    p_proc.add_argument("--formats", type=_formats, default=FORMATS, metavar="LISTA",
                        help="formatos de saída separados por vírgula (padrão: ply,obj,stl)")

    # view -------------------------------------------------------------------
    p_view = sub.add_parser("view", help="abre uma malha ou nuvem de pontos em uma janela 3D",
                            description="Mostra um arquivo .ply/.obj/.stl em uma janela 3D (mouse: girar, "
                                        "rodinha: zoom, Q: fechar).")
    p_view.add_argument("arquivo", metavar="ARQUIVO", help="arquivo .ply/.obj/.stl")

    for sp in (p_info, p_scan, p_proc, p_view):
        sp.add_argument("--debug", action="store_true", default=argparse.SUPPRESS,
                        help="mostra o traceback completo em caso de erro")
    return parser


# ------------------------------------------------------------------------ commands
def cmd_info(args) -> int:
    import pyzed.sl as sl

    from .camera import CameraConfig, ZedCamera

    devices = sl.Camera.get_device_list()
    if not devices:
        print("Nenhuma câmera ZED encontrada. Verifique o cabo USB (use uma porta USB 3 direto no PC) "
              "e se o ZED SDK está instalado.")
        return 1
    print(f"Câmeras encontradas: {len(devices)}")
    for dev in devices:
        print(f"  - id {dev.id}: {dev.camera_model} | série {dev.serial_number} | estado {dev.camera_state}")

    cfg = CameraConfig(resolution=args.resolution, depth_mode=args.depth_mode)
    print("Abrindo a câmera para teste...")
    with ZedCamera(cfg) as cam:
        info = cam.info
        print("Câmera aberta com sucesso:")
        for key in ("model", "serial", "resolution", "width", "height", "fps", "depth_mode", "svo"):
            if key in info:
                print(f"  {key}: {info[key]}")
        intr = cam.intrinsics
        print(f"  intrínsecos: {intr.width}x{intr.height} fx={intr.fx:.2f} fy={intr.fy:.2f} "
              f"cx={intr.cx:.2f} cy={intr.cy:.2f}")
        if str(info.get("resolution", "")).upper() == "VGA" and args.resolution == "AUTO":
            print("Dica: só VGA funcionou. Se a câmera estiver em um hub/porta USB 2.0, ligue-a direto "
                  "em uma porta USB 3 (azul) do PC para usar HD720/HD1080.")
    return 0


def cmd_scan(args) -> int:
    from .camera import CameraConfig
    from .scanner import ScanOptions, run_scan

    preset = get_preset(args.preset)
    replace: dict = {}
    if args.min_depth is not None:
        replace["depth_min"] = args.min_depth
    if args.max_depth is not None:
        replace["depth_max"] = args.max_depth
    if args.voxel is not None:
        replace["voxel_size"] = args.voxel
    if replace:
        preset = dataclasses.replace(preset, **replace)
    if preset.depth_min >= preset.depth_max:
        raise ValueError(f"distância mínima ({preset.depth_min} m) deve ser menor que a máxima "
                         f"({preset.depth_max} m).")

    svo_path = None
    if args.svo:
        svo = Path(args.svo)
        if not svo.is_file():
            raise FileNotFoundError(f"Arquivo SVO não encontrado: {svo}")
        svo_path = str(svo.resolve())

    record = None
    if args.record:
        rec = Path(args.record)
        if rec.suffix.lower() not in (".svo", ".svo2"):
            rec = rec.with_suffix(".svo2")
        rec.parent.mkdir(parents=True, exist_ok=True)
        record = str(rec.resolve())

    cam_cfg = CameraConfig(
        svo_path=svo_path,
        resolution=args.resolution,
        depth_mode=args.depth_mode,
        depth_min=preset.depth_min,
        depth_max=preset.depth_max,
        tracking_mode=args.tracking,
        record_svo=record,
        confidence_threshold=preset.depth_confidence,
        texture_confidence_threshold=preset.texture_confidence,
    )

    if args.out:
        out_dir = Path(args.out)
    else:
        label = args.name or preset.name
        label = "".join(c if (c.isalnum() or c in "-_") else "_" for c in label).strip("_") or preset.name
        out_dir = Path("scans") / f"{_timestamp()}_{label}"

    opts = ScanOptions(
        preset=preset,
        out_dir=out_dir,
        camera=cam_cfg,
        live3d=not args.no_3d and not args.headless,
        auto_postprocess=not args.no_post,
        autostart=args.autostart or bool(svo_path) or args.headless,
        max_seconds=max(0.0, float(args.max_seconds or 0)),
        headless=args.headless,
    )
    print(f"Preset '{preset.name}': {preset.description}")
    print(f"Faixa de profundidade: {preset.depth_min:.2f}-{preset.depth_max:.2f} m | voxel {preset.voxel_size} m")
    print(f"Pasta de saída: {out_dir.resolve()}")
    summary = run_scan(opts)
    if summary.get("status") == "cancelado":
        return 0
    if not summary.get("files"):
        return 1 if summary.get("frames", 0) == 0 else 0
    return 0


def _resolve_process_input(entrada: str) -> tuple[Path, Path | None]:
    """Return (mesh file, scan.json or None)."""
    path = Path(entrada)
    if path.is_dir():
        for candidate in ("raw_mesh.ply", "modelo.ply"):
            if (path / candidate).is_file():
                path = path / candidate
                break
        else:
            raise FileNotFoundError(f"Nenhum raw_mesh.ply encontrado na pasta: {entrada}")
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {entrada}")
    scan_json = path.parent / "scan.json"
    return path, (scan_json if scan_json.is_file() else None)


def build_post_options(args, preset):
    """PostOptions = preset defaults + command line overrides."""
    from .scanner import post_options_from_preset

    opts = post_options_from_preset(preset)
    if args.keep_largest is not None:
        opts.keep_largest_component = args.keep_largest
    if args.remove_plane is not None:
        opts.remove_plane = args.remove_plane
    if args.target_tris is not None:
        opts.target_triangles = args.target_tris
    if args.smooth is not None:
        opts.smooth_iterations = args.smooth
    opts.poisson = bool(args.poisson)
    opts.poisson_depth = int(args.poisson_depth)
    opts.fill_holes = bool(args.fill_holes)
    opts.y_up = not args.no_y_up
    opts.scale = float(args.scale)
    opts.formats = tuple(args.formats)
    return opts


def cmd_process(args) -> int:
    from . import postprocess

    mesh_path, scan_json = _resolve_process_input(args.entrada)
    preset_name = args.preset
    if preset_name is None and scan_json is not None:
        try:
            preset_name = json.loads(scan_json.read_text(encoding="utf-8")).get("preset")
        except Exception:
            preset_name = None
        if preset_name not in PRESETS:
            preset_name = None
    preset = get_preset(preset_name or "objeto")
    post = build_post_options(args, preset)

    if mesh_path.stem.lower().startswith("modelo") and post.y_up:
        print("Aviso: este arquivo parece já ter sido exportado (já está com Y para cima). "
              "Prefira processar o raw_mesh.ply, ou use --no-y-up para não girar de novo.")

    out_dir = Path(args.out) if args.out else mesh_path.parent / f"processado_{_timestamp()}"
    print(f"Entrada: {mesh_path}")
    print(f"Preset de referência: {preset.name} | saída: {out_dir.resolve()}")
    print("Carregando...")
    mesh = postprocess.load_any(mesh_path)
    print("Processando...")
    result = postprocess.run(mesh, post, out_dir, "modelo")
    for step in result.get("steps", []):
        print(f"  - {step}")
    files = result.get("files") or {}
    print(f"Resultado: {result.get('vertices', 0)} vértices, {result.get('triangles', 0)} triângulos")
    if not files:
        print("Nenhum arquivo foi gerado (malha vazia após o processamento?).")
        return 1
    print("Arquivos gerados:")
    for fmt, path in files.items():
        print(f"  {fmt}: {path}")
    return 0


def cmd_view(args) -> int:
    import open3d as o3d

    path = Path(args.arquivo)
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")
    geom = o3d.io.read_triangle_mesh(str(path))
    if len(geom.triangles) > 0:
        if not geom.has_vertex_normals():
            geom.compute_vertex_normals()
        print(f"Malha: {len(geom.vertices)} vértices, {len(geom.triangles)} triângulos")
    else:
        geom = o3d.io.read_point_cloud(str(path))
        if len(geom.points) == 0:
            raise ValueError(f"O arquivo não contém malha nem pontos: {path}")
        print(f"Nuvem de pontos: {len(geom.points)} pontos")
    print("Mouse: girar | rodinha: zoom | Q ou ESC: fechar")
    o3d.visualization.draw_geometries([geom], window_name=f"ZedMesh - {path.name}")
    return 0


COMMANDS = {"info": cmd_info, "scan": cmd_scan, "process": cmd_process, "view": cmd_view}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 1
    try:
        return int(COMMANDS[args.command](args) or 0)
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário.")
        return 130
    except Exception as exc:
        if args.debug:
            traceback.print_exc()
        if isinstance(exc, _user_error_types()):
            msg = exc.args[0] if (isinstance(exc, KeyError) and exc.args) else exc
            print(f"Erro: {msg}", file=sys.stderr)
            return 1
        if not args.debug:
            print(f"Erro inesperado: {type(exc).__name__}: {exc}", file=sys.stderr)
            print("Rode de novo com --debug para ver os detalhes.", file=sys.stderr)
        return 1
