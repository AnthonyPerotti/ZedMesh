"""Unit tests for zedmesh.camera pure helpers and zedmesh.presets (no camera needed)."""

import dataclasses
import math
import unittest

import numpy as np

from zedmesh import __version__
from zedmesh.camera import (
    CameraConfig,
    Frame,
    Intrinsics,
    ZedError,
    _resolution_name_from_size,
    bgra_to_rgb,
    depth_mode_candidates,
    pose_delta,
    resolution_candidates,
    sanitize_depth,
)
from zedmesh.presets import PRESETS, Preset, get_preset


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    m = np.eye(4)
    m[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return m


class TestSanitizeDepth(unittest.TestCase):
    def test_invalid_and_out_of_range_become_zero(self):
        d = np.array([[np.nan, np.inf, -np.inf, -1.0],
                      [0.0, 0.2, 0.5, 3.5],
                      [0.3, 3.0, 1.0, 2.999]], dtype=np.float32)
        out = sanitize_depth(d, 0.3, 3.0)
        expected = np.array([[0, 0, 0, 0],
                             [0, 0, 0.5, 0],
                             [0.3, 3.0, 1.0, 2.999]], dtype=np.float32)
        np.testing.assert_allclose(out, expected)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        self.assertTrue(np.all(np.isfinite(out)))

    def test_returns_copy_and_converts_dtype(self):
        d = np.full((4, 5), 1.0, dtype=np.float64)
        out = sanitize_depth(d, 0.1, 2.0)
        self.assertEqual(out.dtype, np.float32)
        out[0, 0] = 99
        self.assertEqual(d[0, 0], 1.0)
        d32 = np.full((2, 2), 1.0, dtype=np.float32)
        out32 = sanitize_depth(d32, 0.1, 2.0)
        out32[0, 0] = 5
        self.assertEqual(d32[0, 0], 1.0)

    def test_non_contiguous_input(self):
        d = np.arange(1, 41, dtype=np.float32).reshape(4, 10)[:, ::2] / 10.0
        out = sanitize_depth(d, 0.0, 10.0)
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        np.testing.assert_allclose(out, d)


class TestBgraToRgb(unittest.TestCase):
    def test_bgra(self):
        img = np.zeros((2, 3, 4), dtype=np.uint8)
        img[..., 0] = 10   # B
        img[..., 1] = 20   # G
        img[..., 2] = 30   # R
        img[..., 3] = 255  # A
        rgb = bgra_to_rgb(img)
        self.assertEqual(rgb.shape, (2, 3, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertTrue(rgb.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(rgb[0, 0], [30, 20, 10])

    def test_bgr_and_copy(self):
        img = np.array([[[1, 2, 3]]], dtype=np.uint8)
        rgb = bgra_to_rgb(img)
        np.testing.assert_array_equal(rgb[0, 0], [3, 2, 1])
        rgb[0, 0, 0] = 200
        self.assertEqual(img[0, 0, 2], 3)

    def test_gray(self):
        rgb = bgra_to_rgb(np.full((2, 2), 7, dtype=np.uint8))
        self.assertEqual(rgb.shape, (2, 2, 3))
        self.assertTrue(np.all(rgb == 7))

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            bgra_to_rgb(np.zeros((2, 2, 2), dtype=np.uint8))


class TestCandidates(unittest.TestCase):
    def test_resolution(self):
        self.assertEqual(resolution_candidates("AUTO"), ["HD720", "VGA"])
        self.assertEqual(resolution_candidates("auto"), ["HD720", "VGA"])
        self.assertEqual(resolution_candidates("VGA"), ["VGA"])
        self.assertEqual(resolution_candidates("hd1080"), ["HD1080"])

    def test_depth_mode(self):
        self.assertEqual(depth_mode_candidates("AUTO"), ["NEURAL", "ULTRA", "QUALITY"])
        self.assertEqual(depth_mode_candidates("ultra"), ["ULTRA"])
        self.assertEqual(depth_mode_candidates("PERFORMANCE"), ["PERFORMANCE"])

    def test_candidate_names_exist_in_sdk(self):
        try:
            import pyzed.sl as sl
        except Exception:
            self.skipTest("pyzed not installed")
        for r in resolution_candidates("AUTO") + ["HD1080", "HD1200", "HD2K"]:
            self.assertIn(r, sl.RESOLUTION.__members__)
        for m in depth_mode_candidates("AUTO") + ["NEURAL_LIGHT", "NEURAL_PLUS", "PERFORMANCE"]:
            self.assertIn(m, sl.DEPTH_MODE.__members__)
        for g in ("GEN_1", "GEN_2", "GEN_3"):
            self.assertIn(g, sl.POSITIONAL_TRACKING_MODE.__members__)

    def test_resolution_name_from_size(self):
        self.assertEqual(_resolution_name_from_size(672, 376), "VGA")
        self.assertEqual(_resolution_name_from_size(1280, 720), "HD720")
        self.assertEqual(_resolution_name_from_size(100, 50), "100x50")


class TestPoseDelta(unittest.TestCase):
    def test_identity(self):
        t, r = pose_delta(np.eye(4), np.eye(4))
        self.assertAlmostEqual(t, 0.0)
        self.assertAlmostEqual(r, 0.0, places=5)

    def test_translation(self):
        b = np.eye(4)
        b[:3, 3] = [0.3, 0.4, 0.0]
        t, r = pose_delta(np.eye(4), b)
        self.assertAlmostEqual(t, 0.5)
        self.assertAlmostEqual(r, 0.0, places=5)

    def test_rotation(self):
        t, r = pose_delta(np.eye(4), _rot_z(30))
        self.assertAlmostEqual(t, 0.0)
        self.assertAlmostEqual(r, 30.0, places=4)
        _, r = pose_delta(_rot_z(10), _rot_z(-80))
        self.assertAlmostEqual(r, 90.0, places=4)
        _, r = pose_delta(np.eye(4), _rot_z(180))
        self.assertAlmostEqual(r, 180.0, places=4)

    def test_returns_python_floats(self):
        t, r = pose_delta(np.eye(4, dtype=np.float32), _rot_z(5).astype(np.float32))
        self.assertIsInstance(t, float)
        self.assertIsInstance(r, float)


class TestDataclasses(unittest.TestCase):
    def test_camera_config_defaults(self):
        c = CameraConfig()
        self.assertIsNone(c.svo_path)
        self.assertEqual(c.resolution, "AUTO")
        self.assertEqual(c.fps, 0)
        self.assertEqual(c.depth_mode, "AUTO")
        self.assertEqual((c.depth_min, c.depth_max), (0.3, 3.0))
        self.assertEqual(c.tracking_mode, "GEN_1")
        self.assertFalse(c.svo_realtime)
        self.assertIsNone(c.record_svo)
        self.assertEqual(c.confidence_threshold, 50)
        self.assertEqual(c.texture_confidence_threshold, 100)

    def test_intrinsics_frozen(self):
        k = Intrinsics(672, 376, 260.0, 260.0, 336.0, 188.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            k.fx = 1.0  # type: ignore[misc]

    def test_frame_fields(self):
        names = [f.name for f in dataclasses.fields(Frame)]
        self.assertEqual(names, ["color", "depth", "pose", "tracking_ok", "tracking_state",
                                 "timestamp_ns", "index"])

    def test_zed_error_is_runtime_error(self):
        self.assertTrue(issubclass(ZedError, RuntimeError))

    def test_version(self):
        self.assertEqual(__version__, "0.1.0")


class TestPresets(unittest.TestCase):
    def test_names(self):
        self.assertEqual(set(PRESETS), {"objeto", "pessoa", "ambiente"})
        for name, p in PRESETS.items():
            self.assertIsInstance(p, Preset)
            self.assertEqual(p.name, name)
            self.assertIn(p.engine, ("tsdf", "spatial"))
            self.assertLess(p.depth_min, p.depth_max)
            self.assertTrue(0 <= p.depth_confidence <= 100)
            self.assertTrue(0 <= p.texture_confidence <= 100)
            self.assertGreater(p.voxel_size, 0)
            self.assertTrue(p.description)

    def test_objeto(self):
        p = get_preset("objeto")
        self.assertEqual(p.engine, "tsdf")
        self.assertEqual((p.depth_min, p.depth_max), (0.25, 1.2))
        self.assertEqual(p.voxel_size, 0.003)
        self.assertEqual(p.sdf_trunc_factor, 4)
        self.assertEqual((p.keyframe_translation, p.keyframe_rotation_deg), (0.01, 3))
        self.assertEqual(p.max_integrate_every_n, 10)
        self.assertEqual((p.depth_confidence, p.texture_confidence), (50, 100))
        self.assertTrue(p.keep_largest_component)
        self.assertFalse(p.remove_plane)
        self.assertEqual(p.target_triangles, 300_000)

    def test_pessoa(self):
        p = get_preset("pessoa")
        self.assertEqual(p.engine, "tsdf")
        self.assertEqual((p.depth_min, p.depth_max), (0.4, 2.5))
        self.assertEqual(p.voxel_size, 0.006)
        self.assertEqual((p.keyframe_translation, p.keyframe_rotation_deg), (0.02, 4))
        self.assertTrue(p.keep_largest_component)
        self.assertEqual(p.target_triangles, 300_000)

    def test_ambiente(self):
        p = get_preset("ambiente")
        self.assertEqual(p.engine, "spatial")
        self.assertEqual((p.depth_min, p.depth_max), (0.3, 6.0))
        self.assertEqual(p.voxel_size, 0.02)
        self.assertFalse(p.keep_largest_component)
        self.assertFalse(p.remove_plane)
        self.assertEqual(p.target_triangles, 500_000)

    def test_get_preset_case_insensitive(self):
        self.assertIs(get_preset(" OBJETO "), PRESETS["objeto"])

    def test_get_preset_unknown(self):
        with self.assertRaises(KeyError) as cm:
            get_preset("carro")
        msg = str(cm.exception)
        for name in PRESETS:
            self.assertIn(name, msg)

    def test_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            PRESETS["objeto"].voxel_size = 1.0  # type: ignore[misc]

    def test_sdf_trunc(self):
        p = get_preset("objeto")
        self.assertAlmostEqual(p.sdf_trunc, 0.012)


if __name__ == "__main__":
    unittest.main()
