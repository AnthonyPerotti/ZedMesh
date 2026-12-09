"""Tests for zedmesh.postprocess with synthetic Open3D meshes."""

import logging
import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d

from zedmesh import postprocess as pp
from zedmesh.postprocess import PostOptions

logging.getLogger("zedmesh.postprocess").setLevel(logging.ERROR)

CENTER = np.array([0.0, 0.0, 0.8])


def sphere(radius=0.1, res=40, center=CENTER, color=(0.8, 0.2, 0.2)):
    m = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=res)
    m.translate(center)
    m.paint_uniform_color(color)
    m.compute_vertex_normals()
    return m


def blob(center, size=0.005):
    m = o3d.geometry.TriangleMesh.create_box(size, size, size)
    m.translate(np.asarray(center) - size / 2)
    m.paint_uniform_color((0.1, 0.1, 0.1))
    return m


def plane(y=0.1, half=0.4, n=30, center=CENTER):
    """Horizontal grid plane at height y (IMAGE frame: y down, so y>0 is below)."""
    xs = np.linspace(-half, half, n) + center[0]
    zs = np.linspace(-half, half, n) + center[2]
    X, Z = np.meshgrid(xs, zs)
    verts = np.stack([X.ravel(), np.full(X.size, center[1] + y), Z.ravel()], 1)
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            tris += [[a, a + n, a + 1], [a + 1, a + n, a + n + 1]]
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(tris))
    m.paint_uniform_color((0.5, 0.5, 0.5))
    return m


def empty():
    return o3d.geometry.TriangleMesh()


class TestClean(unittest.TestCase):
    def test_small_components_removed(self):
        s = sphere()
        m = s + blob([0.3, 0, 0.8]) + blob([-0.3, 0, 0.8])
        out = pp.clean(m, PostOptions(min_component_ratio=0.01))
        self.assertEqual(len(out.triangles), len(s.triangles))
        self.assertTrue(out.has_vertex_colors())

    def test_keep_largest(self):
        s = sphere()
        small = sphere(radius=0.05, res=20, center=[0.4, 0, 0.8])  # big enough to survive ratio
        m = s + small
        out = pp.clean(m, PostOptions(min_component_ratio=0.01))
        self.assertEqual(len(out.triangles), len(s.triangles) + len(small.triangles))
        out = pp.clean(m, PostOptions(keep_largest_component=True))
        self.assertEqual(len(out.triangles), len(s.triangles))

    def test_remove_plane(self):
        s = sphere()
        p = plane(y=0.1 + 0.01)  # just below the sphere, not touching
        out = pp.clean(s + p, PostOptions(remove_plane=True, plane_distance=0.005))
        v = np.asarray(out.vertices)
        self.assertLess(v[:, 1].max(), 0.1 + 1e-6)  # plane at y=0.11 gone
        self.assertGreater(len(out.triangles), 0.9 * len(s.triangles))
        # without removal the plane stays
        out2 = pp.clean(s + p, PostOptions())
        self.assertEqual(len(out2.triangles), len(s.triangles) + len(p.triangles))

    def test_crop(self):
        s = sphere()
        out = pp.clean(s, PostOptions(crop_min=(-1, -1, 0.0), crop_max=(0.0, 1, 2)))
        v = np.asarray(out.vertices)
        self.assertGreater(len(out.triangles), 0)
        self.assertLessEqual(v[:, 0].max(), 1e-9)
        self.assertLess(len(out.triangles), len(s.triangles))
        out = pp.clean(s, PostOptions(crop_min=(5, 5, 5), crop_max=(6, 6, 6)))
        self.assertEqual(len(out.triangles), 0)

    def test_degenerate_and_duplicates(self):
        s = sphere()
        v = np.asarray(s.vertices)
        t = np.asarray(s.triangles)
        t2 = np.vstack([t, t[:10], [[0, 0, 1]]])
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(t2))
        out = pp.clean(m, PostOptions())
        self.assertEqual(len(out.triangles), len(t))


class TestOps(unittest.TestCase):
    def test_poisson_rebuild_mesh_and_pcd(self):
        s = sphere(radius=0.1, res=30)
        out = pp.poisson_rebuild(s, depth=6, density_quantile=0.02)
        self.assertGreater(len(out.triangles), 100)
        d = np.linalg.norm(np.asarray(out.vertices) - CENTER, axis=1)
        self.assertLess(np.abs(d - 0.1).max(), 0.02)
        self.assertTrue(out.has_vertex_colors())
        np.testing.assert_allclose(np.asarray(out.vertex_colors)[0], (0.8, 0.2, 0.2), atol=1e-6)
        pcd = s.sample_points_uniformly(3000)  # no normals -> estimated
        out = pp.poisson_rebuild(pcd, depth=6, density_quantile=0.02)
        self.assertGreater(len(out.triangles), 100)
        self.assertEqual(len(pp.poisson_rebuild(empty(), 6, 0.02).triangles), 0)
        self.assertEqual(len(pp.poisson_rebuild(o3d.geometry.PointCloud(), 6, 0.02).triangles), 0)

    def test_decimate(self):
        s = sphere(res=40)
        out = pp.decimate(s, 500)
        self.assertLessEqual(len(out.triangles), 500)
        self.assertGreater(len(out.triangles), 100)
        self.assertEqual(len(pp.decimate(s, 0).triangles), len(s.triangles))
        self.assertEqual(len(pp.decimate(s, 10**9).triangles), len(s.triangles))

    def test_smooth(self):
        rng = np.random.default_rng(0)
        s = sphere(res=30)
        noisy = o3d.geometry.TriangleMesh(s)
        v = np.asarray(noisy.vertices) + rng.normal(0, 0.003, (len(s.vertices), 3))
        noisy.vertices = o3d.utility.Vector3dVector(v)
        out = pp.smooth(noisy, 10)

        def err(m):
            return np.abs(np.linalg.norm(np.asarray(m.vertices) - CENTER, axis=1) - 0.1).mean()

        self.assertLess(err(out), err(noisy))
        self.assertEqual(len(out.triangles), len(s.triangles))
        self.assertEqual(len(pp.smooth(s, 0).vertices), len(s.vertices))

    def test_to_export_frame(self):
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector([[1, 2, 3], [0, 0, 1], [1, 0, 1]]),
                                      o3d.utility.Vector3iVector([[0, 1, 2]]))
        out = pp.to_export_frame(m, y_up=True, scale=1.0)
        np.testing.assert_allclose(np.asarray(out.vertices)[0], [1, -2, -3])
        out = pp.to_export_frame(m, y_up=True, scale=1000.0)
        np.testing.assert_allclose(np.asarray(out.vertices)[0], [1000, -2000, -3000])
        out = pp.to_export_frame(m, y_up=False, scale=2.0)
        np.testing.assert_allclose(np.asarray(out.vertices)[0], [2, 4, 6])
        np.testing.assert_allclose(np.asarray(m.vertices)[0], [1, 2, 3])  # input untouched
        # winding / outward normals preserved (proper rotation)
        s = sphere()
        out = pp.to_export_frame(s, True, 1.0)
        c = np.asarray(out.vertices).mean(0)
        out.compute_vertex_normals()
        dots = np.sum((np.asarray(out.vertices) - c) * np.asarray(out.vertex_normals), 1)
        self.assertTrue(np.all(dots > 0))

    def test_fill_holes(self):
        s = sphere(res=20)
        tris = np.asarray(s.triangles)
        s2 = o3d.geometry.TriangleMesh(s)
        s2.remove_triangles_by_index(list(range(len(tris) // 2, len(tris) // 2 + 3)))
        out = pp.fill_holes(s2, hole_size=0.05)
        self.assertGreater(len(out.triangles), len(s2.triangles))
        self.assertEqual(len(pp._boundary_loops(np.asarray(s2.triangles))), 1)
        self.assertEqual(len(pp._boundary_loops(np.asarray(out.triangles))), 0)  # hole closed
        self.assertTrue(out.is_edge_manifold(allow_boundary_edges=False))
        v = np.asarray(out.vertices)
        bb = np.asarray(s.vertices)
        self.assertTrue(np.all(np.isfinite(v)))
        self.assertTrue(np.all(v >= bb.min(0) - 1e-9) and np.all(v <= bb.max(0) + 1e-9))
        # holes larger than hole_size are left open; closed meshes are untouched
        self.assertEqual(len(pp.fill_holes(s2, hole_size=1e-6).triangles), len(s2.triangles))
        self.assertEqual(len(pp.fill_holes(s).triangles), len(s.triangles))
        # colors are kept for the new vertices
        s2.paint_uniform_color([0.2, 0.4, 0.6])
        oc = pp.fill_holes(s2, hole_size=0.05)
        np.testing.assert_allclose(np.asarray(oc.vertex_colors), [[0.2, 0.4, 0.6]] * len(oc.vertices))
        self.assertEqual(len(pp.fill_holes(empty()).triangles), 0)


class TestExportAndRun(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_export_reload_counts(self):
        s = sphere(res=20)
        files = pp.export(s, self.tmp / "out", "modelo")
        self.assertEqual(set(files), {"ply", "obj", "stl"})
        for fmt, path in files.items():
            self.assertTrue(path.is_file(), fmt)
            self.assertEqual(path.name, f"modelo.{fmt}")
            r = o3d.io.read_triangle_mesh(str(path))
            self.assertEqual(len(r.triangles), len(s.triangles), fmt)
            if fmt != "stl":
                self.assertEqual(len(r.vertices), len(s.vertices), fmt)
        ply = o3d.io.read_triangle_mesh(str(files["ply"]))
        self.assertTrue(ply.has_vertex_colors())
        self.assertTrue(ply.has_vertex_normals())
        with open(files["ply"], "rb") as f:
            self.assertIn(b"binary", f.read(200))
        self.assertTrue(o3d.io.read_triangle_mesh(str(files["obj"])).has_vertex_colors())
        files = pp.export(s, self.tmp / "o2", "x", formats=("stl", "bogus"))
        self.assertEqual(list(files), ["stl"])

    def test_export_empty(self):
        self.assertEqual(pp.export(empty(), self.tmp / "e"), {})

    def test_run_pipeline(self):
        s = sphere(res=40)
        m = s + blob([0.3, 0, 0.8]) + plane(y=0.11)
        opts = PostOptions(keep_largest_component=True, remove_plane=True, smooth_iterations=2,
                           target_triangles=1000, scale=1000.0)
        res = pp.run(m, opts, self.tmp / "run", "modelo")
        self.assertEqual(set(res["files"]), {"ply", "obj", "stl"})
        self.assertLessEqual(res["triangles"], 1000)
        self.assertGreater(res["triangles"], 100)
        self.assertGreater(len(res["steps"]), 3)
        self.assertTrue(all(isinstance(x, str) for x in res["steps"]))
        r = o3d.io.read_triangle_mesh(str(res["files"]["ply"]))
        self.assertEqual(len(r.triangles), res["triangles"])
        self.assertEqual(len(r.vertices), res["vertices"])
        c = np.asarray(r.vertices).mean(0)
        np.testing.assert_allclose(c, [0, 0, -800], atol=15)  # y-up flip + mm scale
        ext = np.ptp(np.asarray(r.vertices), axis=0)
        np.testing.assert_allclose(ext, [200, 200, 200], atol=15)

    def test_run_poisson_and_fill(self):
        s = sphere(res=30)
        opts = PostOptions(poisson=True, poisson_depth=6, fill_holes=True, formats=("ply",), y_up=False)
        res = pp.run(s, opts, self.tmp / "p")
        self.assertEqual(list(res["files"]), ["ply"])
        self.assertGreater(res["triangles"], 100)

    def test_run_empty(self):
        res = pp.run(empty(), PostOptions(), self.tmp / "e")
        self.assertEqual(res["files"], {})
        self.assertEqual(res["vertices"], 0)
        self.assertEqual(res["triangles"], 0)

    def test_load_any(self):
        s = sphere(res=20)
        files = pp.export(s, self.tmp, "m")
        for fmt in ("ply", "obj", "stl"):
            r = pp.load_any(files[fmt])
            self.assertEqual(len(r.triangles), len(s.triangles), fmt)
        self.assertEqual(len(pp.load_any(files["stl"]).vertices), len(s.vertices))
        pcd = s.sample_points_uniformly(3000)
        pcd.estimate_normals()
        pcd.orient_normals_towards_camera_location(CENTER)
        pcd.normals = o3d.utility.Vector3dVector(-np.asarray(pcd.normals))  # outward
        path = self.tmp / "pts.ply"
        o3d.io.write_point_cloud(str(path), pcd)
        r = pp.load_any(path)
        self.assertGreater(len(r.triangles), 100)
        with self.assertRaises(FileNotFoundError):
            pp.load_any(self.tmp / "nao_existe.ply")


class TestEmptySafety(unittest.TestCase):
    def test_all_functions_accept_empty(self):
        e = empty()
        self.assertEqual(len(pp.clean(e, PostOptions(remove_plane=True, keep_largest_component=True)).triangles), 0)
        self.assertEqual(len(pp.decimate(e, 100).triangles), 0)
        self.assertEqual(len(pp.smooth(e, 3).triangles), 0)
        self.assertEqual(len(pp.to_export_frame(e, True, 1000).vertices), 0)
        self.assertEqual(len(pp.poisson_rebuild(e, 8, 0.02).triangles), 0)
        verts_only = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.zeros((3, 3))),
                                               o3d.utility.Vector3iVector())
        self.assertEqual(len(pp.clean(verts_only, PostOptions()).triangles), 0)


if __name__ == "__main__":
    unittest.main()
