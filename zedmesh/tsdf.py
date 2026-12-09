"""TSDF fusion of RGB-D frames (Open3D ScalableTSDFVolume) + keyframe gating.

All poses are camera->world 4x4 matrices in the ZED IMAGE coordinate frame
(x right, y down, z forward), which is the same pinhole convention Open3D uses,
so the Open3D extrinsic is simply ``inv(cam_to_world)``.
"""

from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np
import open3d as o3d

from .camera import Intrinsics, pose_delta

log = logging.getLogger(__name__)

# Minimum motion required for the "every N frames" rule of KeyframeSelector.
_MIN_MOTION_TRANSLATION = 0.001  # m
_MIN_MOTION_ROTATION_DEG = 0.2


class KeyframeSelector:
    """Decides which frames are worth integrating into the TSDF volume."""

    def __init__(self, min_translation: float, min_rotation_deg: float, max_every_n: int):
        self.min_translation = float(min_translation)
        self.min_rotation_deg = float(min_rotation_deg)
        self.max_every_n = int(max_every_n)
        self._last_pose: np.ndarray | None = None
        self._last_index: int | None = None
        self._prev: tuple | None = None

    def should_integrate(self, pose: np.ndarray, frame_index: int) -> bool:
        """True on the first call, when the camera moved enough since the last
        integrated frame, or when ``max_every_n`` frames passed and the camera
        moved at all (> 1 mm or > 0.2 deg). Updates internal state when True."""
        pose = np.asarray(pose, dtype=np.float64)
        if self._last_pose is None:
            self._accept(pose, frame_index)
            return True
        dt, dr = pose_delta(self._last_pose, pose)
        if dt >= self.min_translation or dr >= self.min_rotation_deg:
            self._accept(pose, frame_index)
            return True
        if (
            self.max_every_n > 0
            and frame_index - self._last_index >= self.max_every_n
            and (dt > _MIN_MOTION_TRANSLATION or dr > _MIN_MOTION_ROTATION_DEG)
        ):
            self._accept(pose, frame_index)
            return True
        return False

    def _accept(self, pose: np.ndarray, frame_index: int) -> None:
        self._prev = (self._last_pose, self._last_index)
        self._last_pose = pose.copy()
        self._last_index = int(frame_index)

    def undo(self) -> None:
        """Forget the last accepted keyframe (e.g. it was dropped by a full
        integration queue) so the next frame can become the keyframe instead."""
        prev = getattr(self, "_prev", None)
        if prev is not None:
            self._last_pose, self._last_index = prev
            self._prev = None

    def reset(self) -> None:
        self._last_pose = None
        self._last_index = None
        self._prev = None


_SCALABLE_OK: bool | None = None


def scalable_tsdf_works() -> bool:
    """Self-test of the legacy ``ScalableTSDFVolume`` (cached).

    The Open3D 0.20.0 CPU wheel on the target PC silently integrates nothing
    for surfaces farther than one volume unit (16 voxels) from the origin
    (a flat wall at 1 m yields an empty volume, while UniformTSDFVolume and
    the tensor VoxelBlockGrid work). When this probe fails TsdfFusion falls
    back to ``o3d.t.geometry.VoxelBlockGrid`` with identical semantics."""
    global _SCALABLE_OK
    if _SCALABLE_OK is None:
        try:
            w, h = 64, 48
            color = np.full((h, w, 3), 128, np.uint8)
            depth = np.full((h, w), 1.0, np.float32)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(color), o3d.geometry.Image(depth),
                depth_scale=1.0, depth_trunc=3.0, convert_rgb_to_intensity=False)
            vol = o3d.pipelines.integration.ScalableTSDFVolume(
                voxel_length=0.01, sdf_trunc=0.04,
                color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
            vol.integrate(rgbd, o3d.camera.PinholeCameraIntrinsic(w, h, 60.0, 60.0, 32.0, 24.0), np.eye(4))
            _SCALABLE_OK = len(vol.extract_triangle_mesh().triangles) > 0
        except Exception as exc:
            log.warning("auto-teste do ScalableTSDFVolume falhou: %s", exc)
            _SCALABLE_OK = False
        if not _SCALABLE_OK:
            log.info("ScalableTSDFVolume com defeito nesta versao do Open3D; usando VoxelBlockGrid")
    return _SCALABLE_OK


class _LegacyBackend:
    """``o3d.pipelines.integration.ScalableTSDFVolume`` (contract default)."""

    name = "scalable"

    def __init__(self, voxel_size: float, sdf_trunc: float, depth_max: float):
        self.depth_max = depth_max
        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )

    def integrate(self, color: np.ndarray, depth: np.ndarray, k: Intrinsics, extrinsic: np.ndarray) -> None:
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(color),
            o3d.geometry.Image(depth),
            depth_scale=1.0,
            depth_trunc=self.depth_max,
            convert_rgb_to_intensity=False,
        )
        intr = o3d.camera.PinholeCameraIntrinsic(depth.shape[1], depth.shape[0], k.fx, k.fy, k.cx, k.cy)
        self.volume.integrate(rgbd, intr, extrinsic)

    def extract_mesh(self) -> o3d.geometry.TriangleMesh:
        return self.volume.extract_triangle_mesh()

    def extract_point_cloud(self) -> o3d.geometry.PointCloud:
        return self.volume.extract_point_cloud()


class _BlockGridBackend:
    """``o3d.t.geometry.VoxelBlockGrid`` (CPU) with tsdf/weight/color attributes."""

    name = "voxelblockgrid"
    BLOCK_RESOLUTION = 8      # 8^3 voxels per block (keeps memory per block small)
    INITIAL_BLOCKS = 10000    # hash map grows automatically
    # Open3D compares ``weight > threshold`` (strict), so 1.0 would drop voxels seen
    # only once. 0.5 keeps any observed voxel, like ScalableTSDFVolume.
    WEIGHT_THRESHOLD = 0.5

    def __init__(self, voxel_size: float, sdf_trunc: float, depth_max: float):
        import open3d.core as o3c

        self._o3c = o3c
        self.depth_max = float(depth_max)
        self.trunc_mult = max(float(sdf_trunc) / float(voxel_size), 1.0)
        self.grid = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
            attr_channels=((1), (1), (3)),
            voxel_size=float(voxel_size),
            block_resolution=self.BLOCK_RESOLUTION,
            block_count=self.INITIAL_BLOCKS,
            device=o3c.Device("CPU:0"),
        )

    def integrate(self, color: np.ndarray, depth: np.ndarray, k: Intrinsics, extrinsic: np.ndarray) -> None:
        o3c = self._o3c
        if not np.any(depth > 0):
            return  # nothing to integrate (the hash map rejects empty key sets)
        K = o3c.Tensor(np.array([[k.fx, 0.0, k.cx], [0.0, k.fy, k.cy], [0.0, 0.0, 1.0]]), o3c.float64)
        ext = o3c.Tensor(np.ascontiguousarray(extrinsic, dtype=np.float64))
        depth_img = o3d.t.geometry.Image(o3c.Tensor(depth))
        # VoxelBlockGrid accepts (float depth, float color); colors stored in [0, 1].
        color_img = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(color, dtype=np.float32) / 255.0))
        blocks = self.grid.compute_unique_block_coordinates(
            depth_img, K, ext, 1.0, self.depth_max, self.trunc_mult)
        if blocks.shape[0] == 0:
            return
        self.grid.integrate(blocks, depth_img, color_img, K, K, ext, 1.0, self.depth_max, self.trunc_mult)

    def _has_blocks(self) -> bool:
        return self.grid.hashmap().size() > 0

    def extract_mesh(self) -> o3d.geometry.TriangleMesh:
        if not self._has_blocks():
            return o3d.geometry.TriangleMesh()
        try:
            return self.grid.extract_triangle_mesh(weight_threshold=self.WEIGHT_THRESHOLD).to_legacy()
        except RuntimeError as exc:  # e.g. no surface crossing yet
            log.warning("extracao da malha falhou: %s", exc)
            return o3d.geometry.TriangleMesh()

    def extract_point_cloud(self) -> o3d.geometry.PointCloud:
        if not self._has_blocks():
            return o3d.geometry.PointCloud()
        try:
            return self.grid.extract_point_cloud(weight_threshold=self.WEIGHT_THRESHOLD).to_legacy()
        except RuntimeError as exc:
            log.warning("extracao da nuvem de pontos falhou: %s", exc)
            return o3d.geometry.PointCloud()


class TsdfFusion:
    """Thread-safe TSDF volume.

    Uses ``o3d.pipelines.integration.ScalableTSDFVolume`` (RGB8) as specified;
    if that class fails its self-test (see ``scalable_tsdf_works``) the
    equivalent ``o3d.t.geometry.VoxelBlockGrid`` backend is used instead.
    ``backend`` may force "scalable" or "voxelblockgrid" (default "auto")."""

    def __init__(self, intrinsics: Intrinsics, voxel_size: float, sdf_trunc: float,
                 depth_min: float, depth_max: float, backend: str = "auto"):
        self.intrinsics = intrinsics
        self.voxel_size = float(voxel_size)
        self.sdf_trunc = float(sdf_trunc)
        self.depth_min = float(depth_min)
        self.depth_max = float(depth_max)
        if backend == "auto":
            backend = "scalable" if scalable_tsdf_works() else "voxelblockgrid"
        if backend not in ("scalable", "voxelblockgrid"):
            raise ValueError(f"backend desconhecido: {backend}")
        self.backend = backend
        self._lock = threading.Lock()
        self._volume = self._new_volume()
        self._n_integrated = 0

    def _new_volume(self):
        cls = _LegacyBackend if self.backend == "scalable" else _BlockGridBackend
        return cls(self.voxel_size, self.sdf_trunc, self.depth_max)

    def _scaled_intrinsics(self, width: int, height: int) -> Intrinsics:
        """Intrinsics for an image of (width, height); rescaled if the image
        size differs from the calibrated size."""
        k = self.intrinsics
        if (width, height) == (k.width, k.height):
            return k
        sx = width / float(k.width)
        sy = height / float(k.height)
        return type(k)(width=int(width), height=int(height), fx=k.fx * sx, fy=k.fy * sy,
                       cx=(k.cx + 0.5) * sx - 0.5, cy=(k.cy + 0.5) * sy - 0.5)  # pixel-center convention

    def integrate(self, color_rgb: np.ndarray, depth_m: np.ndarray, cam_to_world: np.ndarray) -> None:
        """Integrate one RGB-D frame. ``color_rgb`` HxWx3 uint8 RGB, ``depth_m``
        HxW float meters (0 = invalid), ``cam_to_world`` 4x4 (IMAGE frame)."""
        depth = np.asarray(depth_m, dtype=np.float32)
        color = np.asarray(color_rgb)
        if depth.ndim != 2:
            raise ValueError("depth must be HxW")
        if color.ndim != 3 or color.shape[2] < 3 or color.shape[:2] != depth.shape:
            raise ValueError("color must be HxWx3 with the same size as depth")
        color = np.ascontiguousarray(color[:, :, :3], dtype=np.uint8)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth = np.where((depth >= self.depth_min) & (depth <= self.depth_max), depth, 0.0)
        depth = np.ascontiguousarray(depth, dtype=np.float32)

        extrinsic = np.linalg.inv(np.asarray(cam_to_world, dtype=np.float64))
        k = self._scaled_intrinsics(depth.shape[1], depth.shape[0])
        with self._lock:
            self._volume.integrate(color, depth, k, extrinsic)
            self._n_integrated += 1

    def extract_mesh(self) -> o3d.geometry.TriangleMesh:
        """Triangle mesh with vertex colors and normals (internal IMAGE frame)."""
        with self._lock:
            mesh = self._volume.extract_mesh()
        if len(mesh.triangles) > 0:
            mesh.compute_vertex_normals()
        return mesh

    def extract_point_cloud(self) -> o3d.geometry.PointCloud:
        with self._lock:
            return self._volume.extract_point_cloud()

    def reset(self) -> None:
        with self._lock:
            self._volume = self._new_volume()
            self._n_integrated = 0

    @property
    def n_integrated(self) -> int:
        return self._n_integrated


_STOP = object()


class AsyncIntegrator:
    """Runs ``TsdfFusion.integrate`` on a background thread.

    ``submit`` does not block by default: when the queue (maxsize 4) is full the
    frame is dropped and ``dropped`` is incremented (``block=True`` waits instead). The last exception raised by the
    worker is kept in ``error`` (the worker keeps running)."""

    MAXSIZE = 4

    def __init__(self, fusion: TsdfFusion):
        self.fusion = fusion
        self._queue: queue.Queue = queue.Queue(maxsize=self.MAXSIZE)
        self.dropped = 0
        self.error: BaseException | None = None
        self._working = False
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="ZedMeshTsdf", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _STOP:
                    return
                self._working = True
                color, depth, pose = item
                try:
                    self.fusion.integrate(color, depth, pose)
                except Exception as exc:  # keep the worker alive
                    self.error = exc
                    log.warning("Falha ao integrar quadro: %s", exc)
            finally:
                self._working = False
                self._queue.task_done()

    def submit(self, color, depth, pose, block: bool = False) -> bool:
        """Queue a frame; returns False (frame dropped) if the queue is full or stopped.

        ``block=True`` waits for room in the queue instead of dropping (offline
        SVO / headless processing, where no frame should be lost)."""
        if self._stopped:
            return False
        item = (color, depth, np.array(pose, dtype=np.float64))
        try:
            if block:
                while not self._stopped:
                    if not self._thread.is_alive():
                        self.dropped += 1
                        return False
                    try:
                        self._queue.put(item, timeout=0.5)
                        return True
                    except queue.Full:
                        continue
                return False
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    @property
    def busy(self) -> bool:
        return self._working or self._queue.unfinished_tasks > 0

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    def flush(self, timeout=None) -> None:
        """Wait until every queued frame has been integrated (or timeout seconds)."""
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while self._queue.unfinished_tasks > 0 and self._thread.is_alive():
            if deadline is not None and time.monotonic() >= deadline:
                return
            time.sleep(0.005)

    def stop(self) -> None:
        """Integrate what is already queued, then stop and join the worker. Idempotent."""
        if self._stopped:
            return
        self._stopped = True
        if self._thread.is_alive():
            self._queue.put(_STOP)
            self._thread.join()
