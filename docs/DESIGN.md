# ZedMesh — design / module contract

Goal: turn a Stereolabs **ZED 2i** into a handheld 3D scanner on Windows, producing meshes
(OBJ / PLY / STL) ready for Blender, MeshLab, Fusion 360, etc.

User is Brazilian: **all user-facing text (CLI help, prints, README) in Portuguese (pt-BR)**.
Exception: text drawn with `cv2.putText` must be **ASCII only** (OpenCV cannot render accents) —
write it in Portuguese without accents ("Rastreamento OK", "Pausado", ...).
Code identifiers / docstrings / comments in English.

## Verified environment (this exact PC)

- Windows 11, Python 3.12.6, `pyzed` 5.6 (ZED SDK 5.6.0 at `C:\Program Files (x86)\ZED SDK`),
  `open3d` 0.20.0 (CPU build, no CUDA), `opencv-python` 5.1, `numpy` 2.5, `scipy` 1.18.
  No pytest -> tests use stdlib `unittest`.
- GPU Quadro P4000 (Pascal, sm_61). `DEPTH_MODE.NEURAL*` -> `open()` returns `ERROR_CODE.NO_GPU_COMPATIBLE`.
  `PERFORMANCE`, `QUALITY`, `ULTRA` work (SDK prints "ULTRA is deprecated" — harmless).
- Camera is behind a USB 2.0 hub: default HD720 fails with `ERROR_CODE.CAMERA_FAILED_TO_SETUP`;
  `RESOLUTION.VGA` (672x376) @15fps works. On a direct USB3 port higher res should work, so
  resolution must be AUTO with fallback, never hard-coded.
- `POSITIONAL_TRACKING_MODE` GEN_1 / GEN_2 / GEN_3 all work (GEN_2/GEN_3 may auto-download a
  ~33 MB model on first use — that is SDK behaviour). Default GEN_1 (fast, no download).
- Spatial mapping MESH and FUSED_POINT_CLOUD work; `MAPPING_RESOLUTION.HIGH` + `save_texture=True`
  + `extract_whole_spatial_map` + `mesh.apply_texture(sl.MESH_TEXTURE_FORMAT.RGB)` + `mesh.save(path)` verified.
- Only ONE process can hold the camera. Sub-agents must NOT open the camera; verify pyzed API by
  introspection (`python -c "import pyzed.sl as sl; help(sl.X)"`) and the SDK python samples in
  `C:\Program Files (x86)\ZED SDK\samples\**\python`.

## Package layout

```
zedmesh/
  __init__.py        __version__ = "0.1.0"
  __main__.py        from .cli import main; raise SystemExit(main())
  presets.py         Preset dataclass + PRESETS dict
  camera.py          ZedCamera wrapper + pure helpers
  tsdf.py            TsdfFusion (Open3D ScalableTSDFVolume) + keyframe selector
  spatial.py         SpatialMapper (ZED built-in spatial mapping)
  postprocess.py     mesh cleanup / poisson / decimation / export
  hud.py             OpenCV overlay rendering (pure functions on numpy images)
  live3d.py          optional non-blocking Open3D preview window
  scanner.py         interactive scan loop (ties everything together)
  cli.py             argparse CLI: info | scan | process | view
tests/
  test_camera_utils.py  test_tsdf.py  test_postprocess.py  test_hud.py
scan_objeto.bat  scan_ambiente.bat  processar.bat
requirements.txt  README.md
```

## Coordinate conventions

- Camera opened with `coordinate_system = sl.COORDINATE_SYSTEM.IMAGE`, `coordinate_units = sl.UNIT.METER`.
  IMAGE = x right, y down, z forward = OpenCV/Open3D pinhole convention, so the ZED pose
  (`sl.Pose` with `sl.REFERENCE_FRAME.WORLD`, `pose.pose_data(sl.Transform()).m` -> 4x4) is directly
  the camera->world transform usable by Open3D: `extrinsic = np.linalg.inv(cam_to_world)`.
- Everything internal (TSDF, spatial map, raw files) stays in this frame.
- Final export (postprocess.export) converts to **Y-up right-handed** with
  `diag(1,-1,-1)` (flip y and z), unless `y_up=False`. Units: meters (STL also meters; README tells user
  to set units on import; option `--scale` e.g. 1000 for mm).

## presets.py

```python
@dataclass(frozen=True)
class Preset:
    name: str                # "objeto" | "pessoa" | "ambiente"
    description: str         # pt-BR one-liner
    engine: str              # "tsdf" | "spatial"
    depth_min: float         # meters
    depth_max: float
    voxel_size: float        # tsdf voxel (m) / spatial mapping resolution (m)
    sdf_trunc_factor: float  # tsdf trunc = voxel*factor
    keyframe_translation: float  # m, tsdf keyframe gating
    keyframe_rotation_deg: float
    max_integrate_every_n: int   # integrate at least every N grabbed frames if moved at all
    depth_confidence: int    # RuntimeParameters.confidence_threshold (0-100)
    texture_confidence: int  # RuntimeParameters.texture_confidence_threshold
    keep_largest_component: bool
    remove_plane: bool
    target_triangles: int    # decimation target in auto-postprocess (0 = none)
PRESETS = {
  "objeto":   tsdf,  0.25-1.2 m, voxel 0.003, trunc 4, kf 0.01 m / 3 deg, every 10, conf 50, tex 100, keep_largest True,  remove_plane False, 300_000
  "pessoa":   tsdf,  0.4-2.5 m,  voxel 0.006, trunc 4, kf 0.02 m / 4 deg, every 10, conf 50, tex 100, keep_largest True,  remove_plane False, 300_000
  "ambiente": spatial, 0.3-6.0 m, voxel 0.02 (spatial resolution), conf 50, tex 100, keep_largest False, remove_plane False, 500_000
}
def get_preset(name) -> Preset   # KeyError with pt-BR message listing valid names
```

## camera.py

```python
class ZedError(RuntimeError): ...   # message in pt-BR with actionable hint

@dataclass
class CameraConfig:
    svo_path: str | None = None       # replay an SVO instead of live camera
    resolution: str = "AUTO"          # AUTO | VGA | HD720 | HD1080 | HD1200 | HD2K
    fps: int = 0                      # 0 = SDK default for the resolution (VGA->15 is fine)
    depth_mode: str = "AUTO"          # AUTO | NEURAL | NEURAL_LIGHT | NEURAL_PLUS | ULTRA | QUALITY | PERFORMANCE
    depth_min: float = 0.3
    depth_max: float = 3.0
    tracking_mode: str = "GEN_1"
    svo_realtime: bool = False
    record_svo: str | None = None     # path; H264 compression (sl.SVO_COMPRESSION_MODE.H264), fallback H265/LOSSLESS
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
    width: int; height: int; fx: float; fy: float; cx: float; cy: float

# pure helpers (unit tested)
def sanitize_depth(depth, dmin, dmax) -> np.ndarray   # NaN/inf/<=0/out of [dmin,dmax] -> 0, float32
def bgra_to_rgb(img) -> np.ndarray                      # contiguous uint8 RGB
def resolution_candidates(res: str) -> list[str]        # "AUTO" -> ["HD720", "VGA"]; else [res]
def depth_mode_candidates(mode: str) -> list[str]       # "AUTO" -> ["NEURAL", "ULTRA", "QUALITY"]; else [mode]
def pose_delta(a, b) -> tuple[float, float]             # (translation m, rotation deg) between two 4x4

class ZedCamera:
    def __init__(self, config: CameraConfig): ...
    def open(self) -> None
        # Tries depth_mode_candidates x resolution_candidates (resolution ignored for SVO).
        # NO_GPU_COMPATIBLE -> next depth mode; CAMERA_FAILED_TO_SETUP / CAMERA_NOT_INITIALIZED etc.
        # -> next resolution (print pt-BR hint about USB 3 port). init.open_timeout_sec = 5 for live,
        # depth_minimum_distance / depth_maximum_distance from config, sdk_verbose 0.
        # Records the chosen values in self.info. Raises ZedError if everything fails.
        # If record_svo: enable_recording(sl.RecordingParameters(...)).
    def enable_tracking(self) -> None   # PositionalTrackingParameters(mode=...), set_floor_as_origin False
    def reset_tracking(self) -> None    # reset_positional_tracking(sl.Transform())
    def grab(self) -> bool              # True new frame; False on END_OF_SVOFILE_REACHED; transient errors -> False w/o raising? -> raise ZedError only for fatal (CAMERA_NOT_DETECTED etc.)
    def is_svo_end(self) -> bool
    def get_frame(self) -> Frame        # retrieve VIEW.LEFT + MEASURE.DEPTH + get_position(WORLD)
    @property intrinsics -> Intrinsics  # from get_camera_information().camera_configuration.calibration_parameters.left_cam at the opened resolution
    @property zed -> sl.Camera          # raw handle (spatial mapping)
    @property runtime -> sl.RuntimeParameters
    info: dict  # model, serial, resolution(str), width, height, fps, depth_mode, svo(bool)
    def close(self) -> None             # disable recording/tracking, close; idempotent
    __enter__/__exit__
```
Reuse `sl.Mat` objects across frames (allocate once). `get_frame` returns copies.

## tsdf.py

```python
class KeyframeSelector:
    def __init__(self, min_translation, min_rotation_deg, max_every_n): ...
    def should_integrate(self, pose: np.ndarray, frame_index: int) -> bool
        # True on first call; True if pose_delta(last_integrated, pose) exceeds a threshold;
        # True if frames since last >= max_every_n AND any motion (>1 mm or >0.2 deg); updates state when True.
    def reset(self)
    def undo(self)   # forget the last accepted keyframe (used when submit() dropped it)

class TsdfFusion:
    def __init__(self, intrinsics: Intrinsics, voxel_size: float, sdf_trunc: float,
                 depth_min: float, depth_max: float): ...
        # o3d.pipelines.integration.ScalableTSDFVolume(color_type=RGB8)
    def integrate(self, color_rgb: np.ndarray, depth_m: np.ndarray, cam_to_world: np.ndarray) -> None
        # o3d.geometry.RGBDImage.create_from_color_and_depth(depth_scale=1.0, depth_trunc=depth_max,
        #   convert_rgb_to_intensity=False); extrinsic = inv(cam_to_world). Thread-safe (internal Lock).
    def extract_mesh(self) -> o3d.geometry.TriangleMesh       # vertex colors, normals computed
    def extract_point_cloud(self) -> o3d.geometry.PointCloud
    def reset(self) -> None
    n_integrated: int (property)

class AsyncIntegrator:
    # background worker thread with queue.Queue(maxsize=4); submit() drops the frame (returns False)
    # if the queue is full so the UI never blocks; stop() joins; exposes .busy, .dropped, .error
    def __init__(self, fusion: TsdfFusion): ...
    def submit(self, color, depth, pose, block=False) -> bool   # block=True waits for room (SVO/headless: no drops)
    def flush(self, timeout=None) -> None   # wait until queue drained
    def stop(self) -> None
```

## spatial.py

```python
class SpatialMapper:
    def __init__(self, cam: ZedCamera, resolution_m: float, range_m: float, save_texture: bool = True): ...
    def start(self) -> None        # SpatialMappingParameters(resolution_meter, range_meter, save_texture, map_type MESH,
                                   #   use_chunk_only=True); enable_spatial_mapping
    def pause(self, paused: bool)  # pause_spatial_mapping
    def state(self) -> str         # get_spatial_mapping_state name
    def request_preview(self) -> None                  # request_spatial_map_async (rate-limited by caller)
    def poll_preview(self) -> o3d.geometry.TriangleMesh | None  # if get_spatial_map_request_status_async()==SUCCESS:
                                   # retrieve_spatial_map_async(mesh) -> convert vertices/triangles to o3d (no texture)
    def finish(self, out_dir: Path, filter_level: str = "MEDIUM") -> dict
        # extract_whole_spatial_map(sl.Mesh); mesh.filter(MeshFilterParameters(LOW|MEDIUM|HIGH)); if texture:
        # apply_texture(MESH_TEXTURE_FORMAT.RGB); mesh.save(out_dir/"zed_textured.obj", MESH_FILE_FORMAT.OBJ)
        # Returns {"textured_obj": path or None, "o3d_mesh": TriangleMesh (no texture, from sl.Mesh vertices/triangles,
        #           vertex colors sampled if available else none)}
    def stop(self) -> None         # disable_spatial_mapping
def sl_mesh_to_o3d(mesh: sl.Mesh) -> o3d.geometry.TriangleMesh   # mesh.vertices (Nx3 float), mesh.triangles (Mx3 int)
```

## postprocess.py  (pure Open3D/numpy, unit tested with synthetic meshes)

```python
@dataclass
class PostOptions:
    keep_largest_component: bool = False
    min_component_ratio: float = 0.01   # drop connected components with < ratio of largest's triangle count
    remove_plane: bool = False          # RANSAC dominant plane removal (table/floor), on vertices
    plane_distance: float = 0.005
    crop_min: tuple | None = None       # axis-aligned crop in internal frame (x,y,z) m
    crop_max: tuple | None = None
    poisson: bool = False               # rebuild watertight surface from vertices+normals
    poisson_depth: int = 9
    poisson_density_quantile: float = 0.02  # trim low-density vertices
    smooth_iterations: int = 0          # Taubin
    target_triangles: int = 0           # quadric decimation if mesh larger
    fill_holes: bool = False            # close boundary loops <= hole_size (numpy fan triangulation; o3d.t fill_holes
                                        # crashes / corrupts memory in Open3D 0.20 on this PC, so it is NOT used)
    y_up: bool = True
    scale: float = 1.0                  # e.g. 1000 -> millimeters
    formats: tuple = ("ply", "obj", "stl")

def clean(mesh, opts) -> mesh               # remove degenerate/duplicated/unreferenced, non-manifold edges, small components, plane, crop
def poisson_rebuild(mesh_or_pcd, depth, density_quantile) -> mesh   # transfers colors via nearest neighbour if source has colors
def decimate(mesh, target) -> mesh
def smooth(mesh, iterations) -> mesh
def to_export_frame(mesh, y_up, scale) -> mesh
def export(mesh, out_dir: Path, basename="modelo", formats=...) -> dict[str, Path]
    # PLY binary w/ vertex colors+normals; OBJ (write_vertex_colors=True); STL (normals computed, no colors).
def run(mesh, opts, out_dir, basename="modelo") -> dict   # full pipeline; returns {"files":..., "vertices":N, "triangles":M, "steps":[log strings]}
def load_any(path) -> mesh                  # .ply/.obj/.stl mesh; if file has no triangles but points -> PointCloud->poisson
```
All functions must never crash on empty meshes (return empty mesh + log warning).

## hud.py  (pure functions, numpy in/out, ASCII text only)

```python
def depth_colormap(depth_m, dmin, dmax) -> BGR uint8   # invalid=black, cv2.COLORMAP_TURBO
def overlay_range_mask(bgr, depth_m, dmin, dmax, alpha=0.35) -> BGR  # tint in-range pixels green, too-far dark
def draw_status(bgr, lines: list[tuple[str, tuple]], ...) -> BGR       # semi-transparent panel top-left
def draw_help(bgr, keys: list[tuple[str,str]]) -> BGR                  # bottom bar
def compose(left_bgr, right_bgr) -> BGR                                 # side by side, same height
```

## live3d.py

```python
class Live3DView:   # optional; must degrade gracefully (any exception -> disabled, warning printed)
    def __init__(self, title="ZedMesh - 3D", width=960, height=720)
    def update(self, geometry)   # replace displayed geometry (PointCloud or TriangleMesh); reset view on first
                                 # (viewpoint = ZED's: front (0,0,-1), up (0,-1,0)); empty geometry -> clear()
    def clear(self)              # remove the displayed reconstruction (scanner reset)
    def update_camera_marker(self, cam_to_world)   # small coordinate frame at the camera pose
    def tick(self) -> bool       # poll_events + update_renderer; False if user closed the window
    def close(self)
```
Uses `o3d.visualization.Visualizer` (legacy, non-blocking) from the MAIN thread only.

## scanner.py

```python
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

def run_scan(opts: ScanOptions) -> dict   # returns summary dict, also written to out_dir/scan.json
```
Loop (single main thread): `grab()` -> `get_frame()` -> if capturing & tracking_ok: tsdf -> KeyframeSelector ->
AsyncIntegrator.submit; spatial engine -> mapping runs inside SDK, preview via request/poll every ~1.0 s.
Live3D refresh every ~1.5 s (tsdf: `extract_point_cloud()` voxel-downsampled to <=200k pts).
OpenCV window "ZedMesh" = compose(left image with range overlay + status, depth colormap).
Keys (pt-BR help bar, ASCII): `ESPACO` iniciar/pausar, `R` reiniciar (reset tracking + fusion), `F` ou `ENTER`
finalizar e salvar, `D` alterna mapa de profundidade, `Q`/`ESC` sair sem salvar (asks confirmation by pressing Q twice).
Status lines: estado (AGUARDANDO/CAPTURANDO/PAUSADO), rastreamento, quadros integrados, FPS, faixa de profundidade,
fila/descartados, tempo. Warn in red when tracking lost ("Rastreamento perdido - volte devagar").
On finish: flush integrator, extract mesh -> save `out_dir/raw_mesh.ply` (internal frame) -> if auto_postprocess:
postprocess.run(PostOptions from preset) -> files `modelo.ply/obj/stl` -> write `scan.json`
(preset, camera info, frames, integrated, duration, files, vertex/triangle counts) -> print pt-BR summary.
SVO mode (`camera.svo_path`): autostart=True, run until end-of-file, headless allowed.
Ctrl+C must still save what was captured (try/finally) — ask nothing, just save as "interrompido".

## cli.py

```
python -m zedmesh info                         # lists cameras (sl.Camera.get_device_list()), opens it, prints chosen res/depth mode, intrinsics
python -m zedmesh scan [--preset objeto|pessoa|ambiente] [--out DIR] [--name NOME]
                       [--resolution AUTO|VGA|HD720|HD1080] [--depth-mode AUTO|ULTRA|...] [--tracking GEN_1|GEN_2|GEN_3]
                       [--min-depth M] [--max-depth M] [--voxel M] [--record arquivo.svo] [--svo arquivo.svo]
                       [--no-3d] [--no-post] [--autostart] [--max-seconds S] [--headless]
python -m zedmesh process ENTRADA [--out DIR] [--preset ...] [--poisson] [--poisson-depth N] [--keep-largest]
                       [--remove-plane] [--smooth N] [--target-tris N] [--fill-holes] [--scale S] [--no-y-up]
                       [--formats ply,obj,stl]
python -m zedmesh view ARQUIVO                 # o3d.visualization.draw_geometries
```
Default out dir: `scans/<AAAAMMDD_HHMMSS>_<preset>` (or `<name>`) relative to CWD. `main(argv=None) -> int`.
Errors (ZedError, FileNotFoundError) -> pt-BR message, exit code 1, no traceback (unless `--debug`).

## .bat launchers (in repo root, `@echo off`, `cd /d "%~dp0"`, `chcp 65001 >nul`)
- `scan_objeto.bat`  -> `python -m zedmesh scan --preset objeto %*` then `pause`
- `scan_ambiente.bat` -> `--preset ambiente`
- `processar.bat` -> `python -m zedmesh process %*` (drag & drop a file onto it), then `pause`

## README.md (pt-BR)
Install check, how to scan (lighting, textured surfaces, move slowly, 360° around object, keep 30-100 cm,
avoid shiny/transparent/black objects, put object on a textured surface/newspaper to help tracking),
presets table, keys, outputs, post-processing recipes, importing in Blender (PLY keeps colors; set unit scale),
limitations found on this PC (USB 2 -> VGA; Pascal GPU -> no NEURAL), troubleshooting table.
