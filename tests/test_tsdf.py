"""Tests for zedmesh.tsdf using analytically rendered RGB-D frames of a sphere."""

import threading
import time
import unittest

import numpy as np

from zedmesh.camera import Intrinsics
from zedmesh.tsdf import AsyncIntegrator, KeyframeSelector, TsdfFusion, scalable_tsdf_works

W, H = 160, 120
INTR = Intrinsics(width=W, height=H, fx=140.0, fy=140.0, cx=79.5, cy=59.5)
CENTER = np.array([0.05, -0.02, 0.9])
RADIUS = 0.15
VOXEL = 0.01


def look_at(eye, target):
    """camera->world 4x4 in the IMAGE convention (x right, y down, z forward)."""
    eye = np.asarray(eye, float)
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    down = np.array([0.0, 1.0, 0.0])
    x = np.cross(down, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def render_sphere(cam_to_world, background_depth=5.0):
    """Ray-cast the sphere: returns (rgb uint8 HxWx3, depth float32 HxW meters)."""
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    d_cam = np.stack([(u - INTR.cx) / INTR.fx, (v - INTR.cy) / INTR.fy, np.ones_like(u)], -1)
    R, t = cam_to_world[:3, :3], cam_to_world[:3, 3]
    d_w = d_cam @ R.T  # ray direction with camera-z component 1
    oc = t - CENTER
    a = np.sum(d_w * d_w, -1)
    b = 2.0 * np.sum(d_w * oc, -1)
    c = oc @ oc - RADIUS ** 2
    disc = b * b - 4 * a * c
    hit = disc > 0
    s = np.where(hit, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), 0.0)
    hit &= s > 0
    depth = np.where(hit, s, background_depth).astype(np.float32)  # s == camera z (d_cam.z == 1)
    p = t + d_w * s[..., None]
    n = (p - CENTER) / RADIUS
    rgb = np.where(hit[..., None], (n * 0.5 + 0.5) * 255, 40).clip(0, 255).astype(np.uint8)
    return rgb, depth


def sphere_poses():
    poses = []
    for elev in (-0.25, 0.0, 0.3):
        for k in range(12):
            a = 2 * np.pi * k / 12
            eye = CENTER + 0.6 * np.array([np.sin(a), elev, np.cos(a)]) / np.linalg.norm([1, elev])
            poses.append(look_at(eye, CENTER))
    return poses


class TestTsdfFusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = [(*render_sphere(T), T) for T in sphere_poses()]

    def make_fusion(self):
        return TsdfFusion(INTR, voxel_size=VOXEL, sdf_trunc=4 * VOXEL, depth_min=0.1, depth_max=2.0)

    def test_render_sanity(self):
        rgb, depth = render_sphere(look_at(CENTER - [0, 0, 0.6], CENTER))
        self.assertAlmostEqual(float(depth[60, 80]), 0.6 - RADIUS, delta=0.005)
        self.assertEqual(rgb.shape, (H, W, 3))

    def test_fused_sphere_matches_ground_truth(self):
        self.check_sphere(self.make_fusion())

    def test_fused_sphere_voxelblockgrid_backend(self):
        self.check_sphere(TsdfFusion(INTR, VOXEL, 4 * VOXEL, 0.1, 2.0, backend="voxelblockgrid"))

    def test_fused_sphere_scalable_backend(self):
        if not scalable_tsdf_works():
            self.skipTest("ScalableTSDFVolume com defeito nesta versao do Open3D")
        self.check_sphere(TsdfFusion(INTR, VOXEL, 4 * VOXEL, 0.1, 2.0, backend="scalable"))

    def test_resized_frames_use_scaled_intrinsics(self):
        fusion = self.make_fusion()
        half = Intrinsics(W // 2, H // 2, INTR.fx / 2, INTR.fy / 2, (INTR.cx + 0.5) / 2 - 0.5,
                          (INTR.cy + 0.5) / 2 - 0.5)
        k = fusion._scaled_intrinsics(W // 2, H // 2)
        self.assertAlmostEqual(k.fx, half.fx)
        self.assertAlmostEqual(k.fy, half.fy)
        self.assertAlmostEqual(k.cx, half.cx)
        self.assertAlmostEqual(k.cy, half.cy)
        self.assertEqual((k.width, k.height), (W // 2, H // 2))

    def check_sphere(self, fusion):
        for rgb, depth, T in self.frames:
            fusion.integrate(rgb, depth, T)
        self.assertEqual(fusion.n_integrated, len(self.frames))
        mesh = fusion.extract_mesh()
        self.assertGreater(len(mesh.triangles), 500)
        self.assertTrue(mesh.has_vertex_colors())
        self.assertTrue(mesh.has_vertex_normals())
        v = np.asarray(mesh.vertices)
        dist = np.linalg.norm(v - CENTER, axis=1)
        err = np.abs(dist - RADIUS)
        self.assertLess(err.max(), 2 * VOXEL, f"max error {err.max():.4f}")
        self.assertLess(err.mean(), 0.5 * VOXEL)
        bb_min, bb_max = v.min(0), v.max(0)
        np.testing.assert_allclose(bb_min, CENTER - RADIUS, atol=2 * VOXEL)
        np.testing.assert_allclose(bb_max, CENTER + RADIUS, atol=2 * VOXEL)
        # background at 5 m is beyond depth_max -> nothing far away was fused
        self.assertLess(dist.max(), RADIUS + 2 * VOXEL)

        pcd = fusion.extract_point_cloud()
        self.assertGreater(len(pcd.points), 100)

        fusion.reset()
        self.assertEqual(fusion.n_integrated, 0)
        self.assertEqual(len(fusion.extract_mesh().triangles), 0)

    def test_depth_min_filters_near_points(self):
        fusion = TsdfFusion(INTR, VOXEL, 4 * VOXEL, depth_min=1.0, depth_max=2.0)
        rgb, depth, T = self.frames[0]  # sphere at ~0.45-0.6 m from camera -> all filtered
        fusion.integrate(rgb, depth, T)
        self.assertEqual(len(fusion.extract_mesh().triangles), 0)

    def test_single_frame_produces_surface(self):
        # Regression: Open3D extracts voxels with weight > threshold (strict);
        # a single integration (weight 1) must still yield a mesh.
        for backend in ("auto", "voxelblockgrid"):
            fusion = TsdfFusion(INTR, VOXEL, 4 * VOXEL, 0.1, 2.0, backend=backend)
            rgb, depth, T = self.frames[0]
            fusion.integrate(rgb, depth, T)
            self.assertGreater(len(fusion.extract_mesh().triangles), 50, backend)
            self.assertGreater(len(fusion.extract_point_cloud().points), 50, backend)

    def test_shape_mismatch_raises(self):
        fusion = self.make_fusion()
        rgb, depth, T = self.frames[0]
        with self.assertRaises(ValueError):
            fusion.integrate(rgb[:-1], depth, T)

    def test_empty_volume(self):
        fusion = self.make_fusion()
        self.assertEqual(len(fusion.extract_mesh().vertices), 0)
        self.assertEqual(len(fusion.extract_point_cloud().points), 0)


def translated(dx=0.0, rot_deg=0.0):
    T = np.eye(4)
    a = np.radians(rot_deg)
    T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    T[0, 3] = dx
    return T


class TestKeyframeSelector(unittest.TestCase):
    def test_rules(self):
        ks = KeyframeSelector(min_translation=0.01, min_rotation_deg=3.0, max_every_n=10)
        self.assertTrue(ks.should_integrate(translated(), 0))          # first
        self.assertFalse(ks.should_integrate(translated(0.005), 1))    # small move
        self.assertTrue(ks.should_integrate(translated(0.02), 2))      # translation
        self.assertFalse(ks.should_integrate(translated(0.02, 1.0), 3))
        self.assertTrue(ks.should_integrate(translated(0.02, 4.0), 4))  # rotation
        # no motion at all: never, even after many frames
        self.assertFalse(ks.should_integrate(translated(0.02, 4.0), 50))
        # tiny motion (2 mm) but >= max_every_n frames since last keyframe
        self.assertFalse(ks.should_integrate(translated(0.022, 4.0), 13))
        self.assertTrue(ks.should_integrate(translated(0.022, 4.0), 14))
        # tiny motion below 1 mm / 0.2 deg does not count as movement
        self.assertFalse(ks.should_integrate(translated(0.0225, 4.1), 40))

    def test_reset(self):
        ks = KeyframeSelector(0.01, 3.0, 10)
        self.assertTrue(ks.should_integrate(translated(), 0))
        self.assertFalse(ks.should_integrate(translated(), 1))
        ks.reset()
        self.assertTrue(ks.should_integrate(translated(), 2))

    def test_undo_restores_previous_keyframe(self):
        ks = KeyframeSelector(0.01, 3.0, 10)
        self.assertTrue(ks.should_integrate(translated(), 0))
        self.assertTrue(ks.should_integrate(translated(0.02), 1))
        ks.undo()  # keyframe 1 was dropped -> the next nearby frame is accepted again
        self.assertTrue(ks.should_integrate(translated(0.021), 2))
        self.assertFalse(ks.should_integrate(translated(0.022), 3))


class FakeFusion:
    def __init__(self, gate=None, fail_on=None):
        self.gate = gate
        self.started = threading.Event()
        self.calls = []
        self.fail_on = fail_on

    def integrate(self, color, depth, pose):
        self.started.set()
        if self.gate is not None:
            self.gate.wait(5)
        if self.fail_on is not None and color == self.fail_on:
            raise RuntimeError("boom")
        self.calls.append(color)


class TestAsyncIntegrator(unittest.TestCase):
    def test_drop_when_full_flush_and_stop(self):
        gate = threading.Event()
        fake = FakeFusion(gate)
        ai = AsyncIntegrator(fake)
        try:
            self.assertTrue(ai.submit(0, None, np.eye(4)))
            self.assertTrue(fake.started.wait(2))          # worker holds frame 0
            for i in range(1, 5):
                self.assertTrue(ai.submit(i, None, np.eye(4)))  # fills queue (maxsize 4)
            t0 = time.monotonic()
            self.assertFalse(ai.submit(5, None, np.eye(4)))     # dropped, non-blocking
            self.assertFalse(ai.submit(6, None, np.eye(4)))
            self.assertLess(time.monotonic() - t0, 0.5)
            self.assertEqual(ai.dropped, 2)
            self.assertTrue(ai.busy)
            ai.flush(timeout=0.05)                               # times out, still blocked
            self.assertTrue(ai.busy)
            gate.set()
            ai.flush()
            self.assertFalse(ai.busy)
            self.assertEqual(fake.calls, [0, 1, 2, 3, 4])
            self.assertIsNone(ai.error)
        finally:
            gate.set()
            ai.stop()
        self.assertFalse(ai._thread.is_alive())
        self.assertFalse(ai.submit(7, None, np.eye(4)))
        ai.stop()  # idempotent

    def test_blocking_submit_never_drops(self):
        gate = threading.Event()
        fake = FakeFusion(gate)
        ai = AsyncIntegrator(fake)
        try:
            self.assertTrue(ai.submit(0, None, np.eye(4)))
            self.assertTrue(fake.started.wait(2))
            for i in range(1, 5):
                self.assertTrue(ai.submit(i, None, np.eye(4)))  # queue full now
            threading.Timer(0.3, gate.set).start()
            t0 = time.monotonic()
            self.assertTrue(ai.submit(5, None, np.eye(4), block=True))  # waits for room
            self.assertGreaterEqual(time.monotonic() - t0, 0.2)
            ai.flush()
            self.assertEqual(fake.calls, [0, 1, 2, 3, 4, 5])
            self.assertEqual(ai.dropped, 0)
        finally:
            gate.set()
            ai.stop()

    def test_stop_processes_pending(self):
        gate = threading.Event()
        fake = FakeFusion(gate)
        ai = AsyncIntegrator(fake)
        for i in range(3):
            ai.submit(i, None, np.eye(4))
        gate.set()
        ai.stop()
        self.assertEqual(fake.calls, [0, 1, 2])

    def test_error_is_recorded_and_worker_survives(self):
        fake = FakeFusion(fail_on=1)
        ai = AsyncIntegrator(fake)
        try:
            for i in range(3):
                ai.submit(i, None, np.eye(4))
            ai.flush(timeout=5)
            self.assertIsInstance(ai.error, RuntimeError)
            self.assertEqual(fake.calls, [0, 2])
        finally:
            ai.stop()

    def test_with_real_fusion(self):
        fusion = TsdfFusion(INTR, VOXEL, 4 * VOXEL, 0.1, 2.0)
        ai = AsyncIntegrator(fusion)
        submitted = 0
        try:
            for T in sphere_poses()[:12]:
                rgb, depth = render_sphere(T)
                while not ai.submit(rgb, depth, T):
                    time.sleep(0.01)
                submitted += 1
            ai.flush(timeout=30)
        finally:
            ai.stop()
        self.assertEqual(fusion.n_integrated, submitted)
        self.assertGreater(len(fusion.extract_mesh().triangles), 100)


if __name__ == "__main__":
    unittest.main()
