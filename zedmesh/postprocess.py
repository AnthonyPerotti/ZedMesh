"""Mesh post-processing: cleanup, Poisson rebuild, smoothing, decimation, export.

Pure Open3D / numpy. Every function tolerates empty meshes (returns an empty
mesh and logs a warning instead of raising). Log / step messages are pt-BR.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d

log = logging.getLogger(__name__)

# Diagonal-relative radius of the holes filled when PostOptions.fill_holes is set.
FILL_HOLES_RATIO = 0.25
# Plane removal only happens if the plane has at least this fraction of the vertices.
PLANE_MIN_INLIER_RATIO = 0.05

Y_UP = np.diag([1.0, -1.0, -1.0])


@dataclass
class PostOptions:
    keep_largest_component: bool = False
    min_component_ratio: float = 0.01   # drop components with < ratio of largest's triangle count
    remove_plane: bool = False          # RANSAC dominant plane removal (table/floor), on vertices
    plane_distance: float = 0.005
    crop_min: tuple | None = None       # axis-aligned crop in internal frame (x, y, z) m
    crop_max: tuple | None = None
    poisson: bool = False               # rebuild watertight surface from vertices + normals
    poisson_depth: int = 9
    poisson_density_quantile: float = 0.02  # trim low-density vertices
    smooth_iterations: int = 0          # Taubin
    target_triangles: int = 0           # quadric decimation if mesh larger
    fill_holes: bool = False            # close small boundary loops (numpy; see fill_holes)
    y_up: bool = True
    scale: float = 1.0                  # e.g. 1000 -> millimeters
    formats: tuple = ("ply", "obj", "stl")


# --------------------------------------------------------------------------- helpers

def _copy(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    return o3d.geometry.TriangleMesh(mesh)


def _is_empty(mesh) -> bool:
    if mesh is None:
        return True
    if isinstance(mesh, o3d.geometry.PointCloud):
        return len(mesh.points) == 0
    return len(mesh.vertices) == 0 or len(mesh.triangles) == 0


def _note(steps: list | None, msg: str, warn: bool = False) -> None:
    (log.warning if warn else log.info)(msg)
    if steps is not None:
        steps.append(msg)


def _empty_warning(fn: str, steps: list | None = None) -> o3d.geometry.TriangleMesh:
    _note(steps, f"{fn}: malha vazia, nada a fazer", warn=True)
    return o3d.geometry.TriangleMesh()


def _remove_triangles(mesh: o3d.geometry.TriangleMesh, mask: np.ndarray) -> None:
    mesh.remove_triangles_by_mask(np.asarray(mask, dtype=bool).tolist())
    mesh.remove_unreferenced_vertices()


def _diag(geom) -> float:
    bb = geom.get_axis_aligned_bounding_box()
    return float(np.linalg.norm(bb.get_extent()))


# --------------------------------------------------------------------------- pipeline steps

def clean(mesh: o3d.geometry.TriangleMesh, opts: PostOptions, steps: list | None = None
          ) -> o3d.geometry.TriangleMesh:
    """Remove degenerate / duplicated / unreferenced elements and non-manifold
    edges, then crop, remove the dominant plane and small components."""
    if _is_empty(mesh):
        return _empty_warning("limpeza", steps)
    m = _copy(mesh)
    n0 = len(m.triangles)
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    m.remove_duplicated_triangles()
    m.remove_non_manifold_edges()
    m.remove_unreferenced_vertices()
    _note(steps, f"limpeza basica: {n0} -> {len(m.triangles)} triangulos")

    if opts.crop_min is not None or opts.crop_max is not None:
        lo = np.full(3, -np.inf) if opts.crop_min is None else np.asarray(opts.crop_min, float)
        hi = np.full(3, np.inf) if opts.crop_max is None else np.asarray(opts.crop_max, float)
        v = np.asarray(m.vertices)
        inside = np.all((v >= lo) & (v <= hi), axis=1)
        tris = np.asarray(m.triangles)
        _remove_triangles(m, ~np.all(inside[tris], axis=1))
        _note(steps, f"recorte da caixa: {len(m.triangles)} triangulos restantes")
        if _is_empty(m):
            return _empty_warning("recorte", steps)

    if opts.remove_plane and len(m.vertices) >= 3:
        pcd = o3d.geometry.PointCloud(m.vertices)
        o3d.utility.random.seed(0)
        _, inliers = pcd.segment_plane(distance_threshold=float(opts.plane_distance),
                                       ransac_n=3, num_iterations=1000)
        if len(inliers) >= PLANE_MIN_INLIER_RATIO * len(m.vertices):
            vmask = np.zeros(len(m.vertices), dtype=bool)
            vmask[np.asarray(inliers, dtype=np.int64)] = True
            m.remove_vertices_by_mask(vmask.tolist())
            m.remove_unreferenced_vertices()
            _note(steps, f"plano dominante removido ({len(inliers)} vertices)")
        else:
            _note(steps, "nenhum plano dominante encontrado")
        if _is_empty(m):
            return _empty_warning("remocao de plano", steps)

    if opts.keep_largest_component or opts.min_component_ratio > 0:
        labels, counts, _ = m.cluster_connected_triangles()
        labels = np.asarray(labels)
        counts = np.asarray(counts)
        if len(counts) > 1:
            largest = int(np.argmax(counts))
            if opts.keep_largest_component:
                remove = labels != largest
                desc = "mantido apenas o maior componente"
            else:
                small = counts < opts.min_component_ratio * counts[largest]
                remove = small[labels]
                desc = f"removidos {int(small.sum())} componentes pequenos"
            _remove_triangles(m, remove)
            _note(steps, f"{desc} ({len(counts)} componentes; {len(m.triangles)} triangulos)")

    m.remove_unreferenced_vertices()
    if len(m.triangles) > 0:
        m.compute_vertex_normals()
    return m


def _to_oriented_pcd(src) -> o3d.geometry.PointCloud:
    if isinstance(src, o3d.geometry.TriangleMesh):
        pcd = o3d.geometry.PointCloud(src.vertices)
        if not src.has_vertex_normals() and len(src.triangles) > 0:
            src = _copy(src)
            src.compute_vertex_normals()
        if src.has_vertex_normals():
            pcd.normals = src.vertex_normals
        if src.has_vertex_colors():
            pcd.colors = src.vertex_colors
    else:
        pcd = o3d.geometry.PointCloud(src)
    if not pcd.has_normals() and len(pcd.points) >= 3:
        radius = max(_diag(pcd) / 50.0, 1e-4)
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
        try:
            pcd.orient_normals_consistent_tangent_plane(15)
        except Exception as exc:  # degenerate graphs
            log.warning("orientacao de normais falhou: %s", exc)
    return pcd


def _transfer_colors(dst: o3d.geometry.TriangleMesh, src: o3d.geometry.PointCloud) -> None:
    if not src.has_colors() or len(dst.vertices) == 0:
        return
    pts = np.asarray(src.points)
    cols = np.asarray(src.colors)
    q = np.asarray(dst.vertices)
    try:
        from scipy.spatial import cKDTree
        _, idx = cKDTree(pts).query(q, k=1)
    except ImportError:
        tree = o3d.geometry.KDTreeFlann(src)
        idx = np.array([tree.search_knn_vector_3d(p, 1)[1][0] for p in q], dtype=np.int64)
    dst.vertex_colors = o3d.utility.Vector3dVector(cols[idx])


def poisson_rebuild(mesh_or_pcd, depth: int = 9, density_quantile: float = 0.02,
                    steps: list | None = None) -> o3d.geometry.TriangleMesh:
    """Screened Poisson reconstruction from mesh vertices (+normals) or a point
    cloud. Low-density vertices (below ``density_quantile``) are trimmed and the
    result is cropped to the (slightly enlarged) input bounding box. Colors are
    transferred by nearest neighbour when the source has colors."""
    if _is_empty(mesh_or_pcd) and not (
        isinstance(mesh_or_pcd, o3d.geometry.TriangleMesh) and len(mesh_or_pcd.vertices) > 0
    ):
        return _empty_warning("poisson", steps)
    pcd = _to_oriented_pcd(mesh_or_pcd)
    if len(pcd.points) < 10 or not pcd.has_normals():
        return _empty_warning("poisson (pontos insuficientes)", steps)
    rec, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=int(depth))
    densities = np.asarray(densities)
    if len(rec.triangles) == 0:
        return _empty_warning("poisson (sem resultado)", steps)
    if density_quantile > 0 and len(densities) == len(rec.vertices):
        thr = np.quantile(densities, float(density_quantile))
        rec.remove_vertices_by_mask((densities < thr).tolist())
    bb = pcd.get_axis_aligned_bounding_box()
    margin = 0.02 * max(np.linalg.norm(bb.get_extent()), 1e-6)
    bb = o3d.geometry.AxisAlignedBoundingBox(bb.min_bound - margin, bb.max_bound + margin)
    rec = rec.crop(bb)
    rec.remove_unreferenced_vertices()
    if pcd.has_colors():
        _transfer_colors(rec, pcd)
    else:  # Poisson fills an all-black color array for colorless input
        rec.vertex_colors = o3d.utility.Vector3dVector()
    if len(rec.triangles) > 0:
        rec.compute_vertex_normals()
    _note(steps, f"poisson (profundidade {depth}): {len(rec.vertices)} vertices, {len(rec.triangles)} triangulos")
    return rec


def decimate(mesh: o3d.geometry.TriangleMesh, target: int, steps: list | None = None
             ) -> o3d.geometry.TriangleMesh:
    """Quadric decimation to ~``target`` triangles if the mesh is larger."""
    if _is_empty(mesh):
        return _empty_warning("decimacao", steps)
    n = len(mesh.triangles)
    if target is None or target <= 0 or n <= target:
        return _copy(mesh)
    m = mesh.simplify_quadric_decimation(target_number_of_triangles=int(target))
    m.remove_unreferenced_vertices()
    if len(m.triangles) > 0:
        m.compute_vertex_normals()
    _note(steps, f"decimacao: {n} -> {len(m.triangles)} triangulos")
    return m


def smooth(mesh: o3d.geometry.TriangleMesh, iterations: int, steps: list | None = None
           ) -> o3d.geometry.TriangleMesh:
    """Taubin smoothing (does not shrink the surface)."""
    if _is_empty(mesh):
        return _empty_warning("suavizacao", steps)
    if iterations is None or iterations <= 0:
        return _copy(mesh)
    m = mesh.filter_smooth_taubin(number_of_iterations=int(iterations))
    if m.has_vertex_colors():  # Taubin also filters colors and can overshoot [0, 1]
        m.vertex_colors = o3d.utility.Vector3dVector(np.clip(np.asarray(m.vertex_colors), 0.0, 1.0))
    m.compute_vertex_normals()
    _note(steps, f"suavizacao Taubin: {iterations} iteracoes")
    return m


def _boundary_loops(triangles: np.ndarray, max_loop: int = 100_000) -> list[list[int]]:
    """Closed boundary loops of a triangle mesh, each as a vertex list following
    the triangles' winding direction (edge a->b of the loop belongs to a triangle
    with the same directed edge). Open chains (non-manifold spots) are skipped."""
    if len(triangles) == 0:
        return []
    directed = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    undirected = np.sort(directed, axis=1)
    _, inverse, counts = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
    boundary = directed[counts[inverse.reshape(-1)] == 1]
    outgoing: dict[int, list[int]] = {}
    for a, b in boundary.tolist():
        outgoing.setdefault(a, []).append(b)
    loops: list[list[int]] = []
    for start in list(outgoing.keys()):
        while outgoing.get(start):
            loop = [start]
            cur = outgoing[start].pop()
            ok = False
            for _ in range(max_loop):
                if cur == start:
                    ok = True
                    break
                loop.append(cur)
                nxt = outgoing.get(cur)
                if not nxt:
                    break
                cur = nxt.pop()
            if ok and len(loop) >= 3:
                loops.append(loop)
    return loops


def fill_holes(mesh: o3d.geometry.TriangleMesh, hole_size: float | None = None,
               steps: list | None = None) -> o3d.geometry.TriangleMesh:
    """Close boundary loops whose extent (loop bounding-box diagonal) is at most
    ``hole_size`` (default 25% of the mesh bbox diagonal): a triangle for 3-vertex
    holes, otherwise a fan around a new centroid vertex (color = loop average).

    Implemented in numpy on purpose: ``o3d.t.geometry.TriangleMesh.fill_holes``
    in Open3D 0.20 (Windows CPU wheel) corrupts memory - it crashes the process
    with an access violation or returns vertices with garbage coordinates."""
    if _is_empty(mesh):
        return _empty_warning("preenchimento de buracos", steps)
    if hole_size is None:
        hole_size = FILL_HOLES_RATIO * _diag(mesh)
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    has_colors = mesh.has_vertex_colors()
    cols = np.asarray(mesh.vertex_colors) if has_colors else None
    try:
        loops = _boundary_loops(tris)
    except Exception as exc:  # defensive: never break the pipeline
        _note(steps, f"preenchimento de buracos falhou ({exc}); ignorado", warn=True)
        return _copy(mesh)
    new_verts: list[np.ndarray] = []
    new_cols: list[np.ndarray] = []
    new_tris: list[list[int]] = []
    n_filled = 0
    next_index = len(verts)
    for loop in loops:
        idx = np.asarray(loop, dtype=np.int64)
        pts = verts[idx]
        if float(np.linalg.norm(pts.max(0) - pts.min(0))) > hole_size:
            continue
        n_filled += 1
        if len(loop) == 3:
            new_tris.append([loop[2], loop[1], loop[0]])  # reversed winding closes the hole
            continue
        new_verts.append(pts.mean(0))
        if has_colors:
            new_cols.append(cols[idx].mean(0))
        c = next_index
        next_index += 1
        for i in range(len(loop)):
            a, b = loop[i], loop[(i + 1) % len(loop)]
            new_tris.append([b, a, c])
    if n_filled == 0:
        _note(steps, f"nenhum buraco menor que {hole_size:.3g} encontrado")
        return _copy(mesh)
    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(
        np.vstack([verts] + ([np.asarray(new_verts)] if new_verts else [])))
    out.triangles = o3d.utility.Vector3iVector(
        np.vstack([tris, np.asarray(new_tris, dtype=np.int64)]).astype(np.int32))
    if has_colors:
        out.vertex_colors = o3d.utility.Vector3dVector(
            np.vstack([cols] + ([np.asarray(new_cols)] if new_cols else [])))
    out.compute_vertex_normals()
    _note(steps, f"buracos preenchidos: {n_filled} ({len(tris)} -> {len(out.triangles)} triangulos)")
    return out


def to_export_frame(mesh: o3d.geometry.TriangleMesh, y_up: bool = True, scale: float = 1.0
                    ) -> o3d.geometry.TriangleMesh:
    """Internal IMAGE frame (y down, z forward) -> Y-up right-handed via
    diag(1,-1,-1) (a 180 deg rotation about x, so winding is preserved), then scale."""
    m = _copy(mesh) if mesh is not None else o3d.geometry.TriangleMesh()
    if len(m.vertices) == 0:
        log.warning("conversao de eixos: malha vazia")
        return m
    T = np.eye(4)
    R = Y_UP if y_up else np.eye(3)
    T[:3, :3] = R * float(scale)
    m.transform(T)
    if m.has_vertex_normals() and len(m.triangles) > 0:
        m.compute_vertex_normals()
    return m


def export(mesh: o3d.geometry.TriangleMesh, out_dir, basename: str = "modelo",
           formats=("ply", "obj", "stl")) -> dict[str, Path]:
    """Write the mesh in the requested formats. PLY: binary with vertex colors +
    normals; OBJ: vertex colors; STL: normals, no colors. Returns {fmt: path}."""
    out_dir = Path(out_dir)
    if _is_empty(mesh):
        log.warning("exportacao: malha vazia, nenhum arquivo gravado")
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    m = _copy(mesh)
    if not m.has_vertex_normals():
        m.compute_vertex_normals()
    if m.has_vertex_colors():
        m.vertex_colors = o3d.utility.Vector3dVector(np.clip(np.asarray(m.vertex_colors), 0.0, 1.0))
    files: dict[str, Path] = {}
    for fmt in formats:
        fmt = str(fmt).lower().strip().lstrip(".")
        path = out_dir / f"{basename}.{fmt}"
        if fmt == "ply":
            ok = o3d.io.write_triangle_mesh(str(path), m, write_ascii=False,
                                            write_vertex_normals=True, write_vertex_colors=True)
        elif fmt == "obj":
            ok = o3d.io.write_triangle_mesh(str(path), m, write_vertex_normals=True,
                                            write_vertex_colors=True, write_triangle_uvs=False)
        elif fmt == "stl":
            s = _copy(m)
            s.vertex_colors = o3d.utility.Vector3dVector()
            s.compute_triangle_normals()
            s.compute_vertex_normals()
            ok = o3d.io.write_triangle_mesh(str(path), s, write_vertex_colors=False)
        else:
            log.warning("formato desconhecido ignorado: %s", fmt)
            continue
        if ok and path.exists():
            files[fmt] = path
        else:
            log.warning("falha ao gravar %s", path)
    return files


def run(mesh: o3d.geometry.TriangleMesh, opts: PostOptions, out_dir, basename: str = "modelo") -> dict:
    """Full pipeline: clean -> poisson -> fill holes -> smooth -> decimate ->
    export frame -> export. Returns {"files", "vertices", "triangles", "steps"}."""
    steps: list[str] = []
    if _is_empty(mesh):
        _note(steps, "malha de entrada vazia: nada para processar", warn=True)
        return {"files": {}, "vertices": 0, "triangles": 0, "steps": steps}
    m = clean(mesh, opts, steps)
    if opts.poisson and not _is_empty(m):
        m = poisson_rebuild(m, opts.poisson_depth, opts.poisson_density_quantile, steps)
        if opts.keep_largest_component and not _is_empty(m):
            m = clean(m, PostOptions(keep_largest_component=True), steps)
    if opts.fill_holes and not _is_empty(m):
        m = fill_holes(m, steps=steps)
    if opts.smooth_iterations > 0 and not _is_empty(m):
        m = smooth(m, opts.smooth_iterations, steps)
    if opts.target_triangles > 0 and not _is_empty(m):
        m = decimate(m, opts.target_triangles, steps)
    m = to_export_frame(m, opts.y_up, opts.scale)
    if opts.y_up or opts.scale != 1.0:
        _note(steps, f"eixos: {'Y para cima' if opts.y_up else 'originais'}, escala {opts.scale:g}")
    files = export(m, out_dir, basename, opts.formats)
    _note(steps, "arquivos gravados: " + (", ".join(str(p) for p in files.values()) or "nenhum"),
          warn=not files)
    return {"files": files, "vertices": len(m.vertices), "triangles": len(m.triangles), "steps": steps}


def load_any(path) -> o3d.geometry.TriangleMesh:
    """Load a .ply/.obj/.stl mesh. A file with points but no triangles is
    reconstructed with Poisson. Raises FileNotFoundError if missing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.triangles) > 0:
        mesh.remove_duplicated_vertices()  # STL stores 3 vertices per triangle
        mesh.remove_unreferenced_vertices()
        mesh.compute_vertex_normals()
        return mesh
    pcd = o3d.io.read_point_cloud(str(path))
    if len(pcd.points) == 0 and len(mesh.vertices) > 0:
        pcd = o3d.geometry.PointCloud(mesh.vertices)
        if mesh.has_vertex_colors():
            pcd.colors = mesh.vertex_colors
        if mesh.has_vertex_normals():
            pcd.normals = mesh.vertex_normals
    if len(pcd.points) == 0:
        log.warning("arquivo sem triangulos nem pontos: %s", path)
        return o3d.geometry.TriangleMesh()
    log.info("arquivo contem apenas pontos (%d); reconstruindo com Poisson", len(pcd.points))
    return poisson_rebuild(pcd, 9, 0.02)
