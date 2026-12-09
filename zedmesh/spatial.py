"""ZED SDK built-in spatial mapping (used by the "ambiente" preset).

The SDK does the fusion internally while ``grab()`` is called; this module
only configures it, fetches previews for the live 3D view and extracts /
filters / textures / saves the final mesh.

pyzed API notes (verified by introspection of pyzed 5.6 and the official
"spatial mapping" Python sample):
- ``sl.SpatialMappingParameters(...)`` ctor kwargs take *presets*
  (resolution=MAPPING_RESOLUTION, mapping_range=MAPPING_RANGE, save_texture,
  use_chunk_only, map_type, ...); metric values are set afterwards through the
  ``resolution_meter`` / ``range_meter`` attributes and must fit
  ``allowed_resolution`` / ``allowed_range`` (numpy [min, max] arrays).
- With ``use_chunk_only=True`` the async retrieved ``sl.Mesh`` only updates
  its ``chunks`` (``mesh.vertices`` may stay empty), exactly like the sample's
  OpenGL viewer which reads ``mesh.chunks[i].vertices/triangles``.
- ``Mesh.vertices`` is Nx3 float32, ``Mesh.triangles`` Mx3 (cast to int32),
  ``Mesh.colors`` Nx3 uint8 (may be empty), ``Mesh.uv`` Nx2 float (only after
  ``apply_texture``; origin bottom-left as in OBJ/OpenGL).
- ``Mesh.filter`` must happen before ``apply_texture`` (filter erases textures).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import open3d as o3d
import pyzed.sl as sl

from .camera import ZedError

if TYPE_CHECKING:  # pragma: no cover
    from .camera import ZedCamera

_FILTERS = {"LOW": sl.MESH_FILTER.LOW, "MEDIUM": sl.MESH_FILTER.MEDIUM, "HIGH": sl.MESH_FILTER.HIGH}

# Give up waiting for an async preview after this many seconds so the caller can re-request.
_PREVIEW_TIMEOUT_S = 10.0


def _ok(err) -> bool:
    """True for SUCCESS and SDK warnings (negative codes), as the official samples do."""
    return err <= sl.ERROR_CODE.SUCCESS


def _arrays_from_chunks(mesh: sl.Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Concatenate all chunks of an ``sl.Mesh`` into (vertices, triangles, colors|None)."""
    verts, tris, cols = [], [], []
    offset = 0
    colors_ok = True
    for chunk in mesh.chunks:
        v = np.asarray(chunk.vertices)
        t = np.asarray(chunk.triangles)
        if v.size == 0 or t.size == 0:
            continue
        v = v.reshape(-1, v.shape[-1])[:, :3].astype(np.float64)
        t = t.reshape(-1, 3).astype(np.int64) + offset
        verts.append(v)
        tris.append(t)
        c = np.asarray(chunk.colors)
        if colors_ok and c.size and c.reshape(-1, c.shape[-1]).shape[0] == v.shape[0]:
            cols.append(c.reshape(-1, c.shape[-1])[:, :3])
        else:
            colors_ok = False
        offset += v.shape[0]
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), None
    colors = np.concatenate(cols) if colors_ok and len(cols) == len(verts) else None
    return np.concatenate(verts), np.concatenate(tris), colors


def _build_o3d(vertices: np.ndarray, triangles: np.ndarray,
               colors: np.ndarray | None = None) -> o3d.geometry.TriangleMesh:
    mesh = o3d.geometry.TriangleMesh()
    if vertices.size == 0 or triangles.size == 0:
        return mesh
    vertices = np.ascontiguousarray(vertices[:, :3], dtype=np.float64)
    triangles = np.ascontiguousarray(triangles.reshape(-1, 3), dtype=np.int32)
    # Drop triangles referencing out-of-range vertices (defensive).
    good = np.all((triangles >= 0) & (triangles < vertices.shape[0]), axis=1)
    triangles = triangles[good]
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    if colors is not None and len(colors) == len(vertices):
        c = np.asarray(colors, dtype=np.float64)[:, :3]
        if c.max(initial=0.0) > 1.0:
            c = c / 255.0
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(c, 0.0, 1.0))
    mesh.compute_vertex_normals()
    return mesh


def sl_mesh_to_o3d(mesh: sl.Mesh) -> o3d.geometry.TriangleMesh:
    """Convert an ``sl.Mesh`` to an Open3D TriangleMesh (geometry + vertex colors if present).

    Uses the global ``vertices``/``triangles`` arrays when populated, otherwise
    concatenates the chunks (``use_chunk_only`` mode). No texture.
    """
    v = np.asarray(mesh.vertices)
    t = np.asarray(mesh.triangles)
    if v.size and t.size:
        v = v.reshape(-1, v.shape[-1])
        c = np.asarray(mesh.colors)
        colors = None
        if c.size:
            c = c.reshape(-1, c.shape[-1])
            if c.shape[0] == v.shape[0]:
                colors = c
        return _build_o3d(v, t, colors)
    v, t, colors = _arrays_from_chunks(mesh)
    return _build_o3d(v, t, colors)


def _read_obj_texture_path(obj_path: Path) -> Path | None:
    """Find the diffuse texture image referenced by an OBJ's .mtl file."""
    try:
        mtl_name = None
        with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("mtllib"):
                    mtl_name = line.split(None, 1)[1].strip()
                    break
                if line.startswith(("v ", "f ")):
                    break
        candidates = []
        if mtl_name:
            candidates.append(obj_path.parent / mtl_name)
        candidates.append(obj_path.with_suffix(".mtl"))
        for mtl in candidates:
            if not mtl.is_file():
                continue
            with open(mtl, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.strip().lower().startswith("map_kd"):
                        tex = obj_path.parent / line.strip().split(None, 1)[1].strip()
                        if tex.is_file():
                            return tex
        for ext in (".png", ".jpg", ".jpeg"):
            tex = obj_path.with_suffix(ext)
            if tex.is_file():
                return tex
    except Exception:  # noqa: BLE001
        pass
    return None


def _sample_texture(image_rgb: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Nearest-neighbour sample an RGB image at OBJ-style uv (origin bottom-left)."""
    h, w = image_rgb.shape[:2]
    u = np.clip(uv[:, 0], 0.0, 1.0)
    v = np.clip(uv[:, 1], 0.0, 1.0)
    cols = np.rint(u * (w - 1)).astype(np.int64)
    rows = np.rint((1.0 - v) * (h - 1)).astype(np.int64)
    return image_rgb[rows, cols, :3]


def _texture_vertex_colors(mesh: sl.Mesh, obj_path: Path | None) -> np.ndarray | None:
    """Per-vertex RGB colors sampled from the mesh texture, or None."""
    try:
        uv = np.asarray(mesh.uv, dtype=np.float64)
        nverts = np.asarray(mesh.vertices).reshape(-1, 3).shape[0]
        if uv.size == 0 or uv.reshape(-1, 2).shape[0] != nverts:
            return None
        uv = uv.reshape(-1, 2)
        image = None
        # Prefer the texture file written by mesh.save(): standard image file, known channel order.
        tex_path = _read_obj_texture_path(obj_path) if obj_path is not None else None
        if tex_path is not None:
            import cv2
            bgr = cv2.imread(str(tex_path), cv2.IMREAD_COLOR)
            if bgr is not None:
                image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if image is None:
            # In-memory texture, assumed RGB(A) as requested by MESH_TEXTURE_FORMAT.RGB.
            data = np.asarray(mesh.texture.get_data())
            if data.ndim == 3 and data.shape[2] >= 3:
                image = data[:, :, :3]
        if image is None or image.size == 0:
            return None
        return _sample_texture(image, uv)
    except Exception as exc:  # noqa: BLE001
        print(f"[ZedMesh] Aviso: não foi possível amostrar as cores da textura ({exc}).")
        return None


class SpatialMapper:
    """Thin wrapper around the ZED spatial mapping module (map_type MESH)."""

    def __init__(self, cam: "ZedCamera", resolution_m: float, range_m: float,
                 save_texture: bool = True):
        self.cam = cam
        self.resolution_m = float(resolution_m)
        self.range_m = float(range_m)
        self.save_texture = bool(save_texture)
        self._enabled = False
        self._paused = False
        self._pending_since: float | None = None
        self._preview_mesh = sl.Mesh()
        self.params: sl.SpatialMappingParameters | None = None

    # ------------------------------------------------------------------ setup
    def _make_params(self) -> sl.SpatialMappingParameters:
        params = sl.SpatialMappingParameters(
            resolution=sl.MAPPING_RESOLUTION.MEDIUM,
            mapping_range=sl.MAPPING_RANGE.MEDIUM,
            max_memory_usage=2048,
            save_texture=self.save_texture,
            use_chunk_only=True,
            reverse_vertex_order=False,
            map_type=sl.SPATIAL_MAP_TYPE.MESH,
        )
        rmin, rmax = (float(x) for x in np.asarray(params.allowed_resolution).ravel()[:2])
        res = float(np.clip(self.resolution_m, rmin, rmax))
        if not np.isclose(res, self.resolution_m):
            print(f"[ZedMesh] Aviso: resolução do mapeamento {self.resolution_m:.3f} m fora do "
                  f"intervalo permitido [{rmin:.3f}, {rmax:.3f}] m; usando {res:.3f} m.")
        params.resolution_meter = res
        if self.range_m > 0:
            gmin, gmax = (float(x) for x in np.asarray(params.allowed_range).ravel()[:2])
            rng = float(np.clip(self.range_m, gmin, gmax))
            if not np.isclose(rng, self.range_m):
                print(f"[ZedMesh] Aviso: alcance do mapeamento {self.range_m:.2f} m fora do "
                      f"intervalo permitido [{gmin:.1f}, {gmax:.1f}] m; usando {rng:.2f} m.")
            params.range_meter = rng
        else:
            params.range_meter = 0.0  # SDK computes it from the resolution
        params.save_texture = self.save_texture
        params.use_chunk_only = True
        params.map_type = sl.SPATIAL_MAP_TYPE.MESH
        return params

    def start(self) -> None:
        """Enable spatial mapping (positional tracking must already be enabled)."""
        if self._enabled:
            return
        self.params = self._make_params()
        err = self.cam.zed.enable_spatial_mapping(self.params)
        if not _ok(err):
            raise ZedError(
                f"Não foi possível iniciar o mapeamento espacial da ZED ({err}). "
                "Verifique se o rastreamento de posição está ativo e se há memória/GPU disponível."
            )
        self._enabled = True
        self._paused = False
        self._pending_since = None
        self._preview_mesh.clear()

    def pause(self, paused: bool) -> None:
        if not self._enabled:
            return
        self.cam.zed.pause_spatial_mapping(bool(paused))
        self._paused = bool(paused)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def paused(self) -> bool:
        return self._paused

    def state(self) -> str:
        """Short name of the SDK spatial mapping state (e.g. "OK", "INITIALIZING")."""
        try:
            st = self.cam.zed.get_spatial_mapping_state()
            return getattr(st, "name", str(st).split(".")[-1])
        except Exception:  # noqa: BLE001
            return "DESCONHECIDO"

    # ---------------------------------------------------------------- preview
    def request_preview(self) -> None:
        """Ask the SDK for an async mesh update (caller rate-limits, ~1 Hz)."""
        if not self._enabled:
            return
        now = time.monotonic()
        if self._pending_since is not None and now - self._pending_since < _PREVIEW_TIMEOUT_S:
            return  # previous request still running
        self.cam.zed.request_spatial_map_async()
        self._pending_since = now

    def poll_preview(self) -> o3d.geometry.TriangleMesh | None:
        """Return a new preview mesh when the async request finished, else None."""
        if not self._enabled or self._pending_since is None:
            return None
        if not _ok(self.cam.zed.get_spatial_map_request_status_async()):
            return None
        self._pending_since = None
        err = self.cam.zed.retrieve_spatial_map_async(self._preview_mesh)
        if not _ok(err):
            return None
        return sl_mesh_to_o3d(self._preview_mesh)

    # ----------------------------------------------------------------- finish
    def finish(self, out_dir: Path, filter_level: str = "MEDIUM") -> dict:
        """Extract the whole map, filter, texture and save it.

        Returns ``{"textured_obj": Path | None, "o3d_mesh": TriangleMesh}``.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        result: dict = {"textured_obj": None, "o3d_mesh": o3d.geometry.TriangleMesh()}
        if not self._enabled:
            print("[ZedMesh] Aviso: mapeamento espacial não estava ativo; nada para extrair.")
            return result

        mesh = sl.Mesh()
        print("[ZedMesh] Extraindo a malha do mapeamento espacial da ZED...")
        err = self.cam.zed.extract_whole_spatial_map(mesh)
        if not _ok(err):
            print(f"[ZedMesh] Aviso: falha ao extrair a malha da ZED ({err}).")
            return result
        if mesh.get_number_of_triangles() == 0:
            print("[ZedMesh] Aviso: a malha da ZED está vazia (nenhuma superfície mapeada).")
            return result

        level = _FILTERS.get(str(filter_level).upper(), sl.MESH_FILTER.MEDIUM)
        fparams = sl.MeshFilterParameters()
        fparams.set(level)
        print("[ZedMesh] Filtrando a malha...")
        if not mesh.filter(fparams, False):
            print("[ZedMesh] Aviso: o filtro da malha da ZED falhou; usando a malha sem filtro.")

        textured = False
        if self.save_texture:
            print("[ZedMesh] Aplicando a textura (pode demorar)...")
            textured = bool(mesh.apply_texture(sl.MESH_TEXTURE_FORMAT.RGB))
            if not textured:
                print("[ZedMesh] Aviso: não foi possível aplicar a textura; salvando sem textura.")

        obj_path = out_dir / "zed_textured.obj"
        saved = bool(mesh.save(os.fspath(obj_path), sl.MESH_FILE_FORMAT.OBJ))
        if saved and obj_path.is_file():
            result["textured_obj"] = obj_path
            print(f"[ZedMesh] Malha da ZED salva em: {obj_path}")
        else:
            print(f"[ZedMesh] Aviso: falha ao salvar {obj_path}.")

        o3d_mesh = sl_mesh_to_o3d(mesh)
        if textured and len(o3d_mesh.vertices) > 0:
            colors = _texture_vertex_colors(mesh, result["textured_obj"])
            if colors is not None and len(colors) == len(o3d_mesh.vertices):
                o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(
                    np.asarray(colors, dtype=np.float64) / 255.0)
        result["o3d_mesh"] = o3d_mesh
        return result

    def stop(self) -> None:
        """Disable spatial mapping; idempotent and never raises."""
        if not self._enabled:
            return
        self._enabled = False
        self._pending_since = None
        try:
            self.cam.zed.disable_spatial_mapping()
        except Exception as exc:  # noqa: BLE001
            print(f"[ZedMesh] Aviso: erro ao desativar o mapeamento espacial ({exc}).")


__all__ = ["SpatialMapper", "sl_mesh_to_o3d"]
