import unittest

import numpy as np

from zedmesh import hud


def _img(h=120, w=200, value=100):
    return np.full((h, w, 3), value, dtype=np.uint8)


class TestAscii(unittest.TestCase):
    def test_accents_removed(self):
        self.assertEqual(hud.to_ascii("Rastreamento perdido - ação"), "Rastreamento perdido - acao")
        self.assertEqual(hud.to_ascii("ESPAÇO"), "ESPACO")

    def test_non_ascii_replaced(self):
        out = hud.to_ascii("ok → x")
        out.encode("ascii")  # must not raise


class TestDepthColormap(unittest.TestCase):
    def test_shape_dtype_and_invalid_black(self):
        d = np.full((40, 60), 1.0, dtype=np.float32)
        d[0, 0] = 0.0
        d[0, 1] = np.nan
        d[0, 2] = np.inf
        d[0, 3] = -1.0
        out = hud.depth_colormap(d, 0.3, 3.0)
        self.assertEqual(out.shape, (40, 60, 3))
        self.assertEqual(out.dtype, np.uint8)
        for j in range(4):
            self.assertTrue(np.all(out[0, j] == 0), j)
        self.assertGreater(int(out[5, 5].sum()), 0)

    def test_near_and_far_differ(self):
        d = np.array([[0.3, 3.0]], dtype=np.float32)
        out = hud.depth_colormap(d, 0.3, 3.0)
        self.assertFalse(np.array_equal(out[0, 0], out[0, 1]))

    def test_out_of_range_clipped_not_black(self):
        d = np.array([[10.0, 0.01]], dtype=np.float32)
        out = hud.depth_colormap(d, 0.3, 3.0)
        self.assertGreater(int(out[0, 0].sum()), 0)
        self.assertGreater(int(out[0, 1].sum()), 0)

    def test_degenerate_range(self):
        out = hud.depth_colormap(np.ones((4, 4), np.float32), 1.0, 1.0)
        self.assertEqual(out.shape, (4, 4, 3))


class TestOverlay(unittest.TestCase):
    def test_tint_and_dark(self):
        img = _img(10, 10, 100)
        d = np.zeros((10, 10), np.float32)
        d[0, 0] = 1.0   # in range
        d[0, 1] = 9.0   # too far
        d[0, 2] = 0.0   # invalid
        d[0, 3] = np.nan
        out = hud.overlay_range_mask(img, d, 0.3, 3.0, alpha=0.5)
        self.assertEqual(out.shape, img.shape)
        self.assertGreater(int(out[0, 0, 1]), 100)       # greener
        self.assertLess(int(out[0, 0, 0]), 100)
        self.assertTrue(np.all(out[0, 1] < 100))         # darker
        self.assertTrue(np.all(out[0, 2] == 100))        # untouched
        self.assertTrue(np.all(out[0, 3] == 100))
        self.assertTrue(np.all(img == 100))              # input not modified

    def test_depth_size_mismatch(self):
        img = _img(20, 30)
        d = np.ones((10, 15), np.float32)
        out = hud.overlay_range_mask(img, d, 0.3, 3.0)
        self.assertEqual(out.shape, img.shape)

    def test_bgra_and_gray_input(self):
        d = np.ones((8, 8), np.float32)
        self.assertEqual(hud.overlay_range_mask(np.zeros((8, 8, 4), np.uint8), d, 0.3, 3).shape, (8, 8, 3))
        self.assertEqual(hud.overlay_range_mask(np.zeros((8, 8), np.uint8), d, 0.3, 3).shape, (8, 8, 3))


class TestText(unittest.TestCase):
    def test_draw_status(self):
        img = _img(200, 300, 128)
        out = hud.draw_status(img, [("Estado: CAPTURANDO", hud.GREEN),
                                    ("Rastreamento perdido - volte devagar", hud.RED),
                                    ("Acentuação ignorada", (255, 255, 255))])
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertFalse(np.array_equal(out, img))
        self.assertTrue(np.all(img == 128))
        # bottom-right corner untouched by the top-left panel
        self.assertTrue(np.all(out[-5:, -5:] == 128))

    def test_draw_status_empty(self):
        img = _img()
        self.assertTrue(np.array_equal(hud.draw_status(img, []), img))

    def test_draw_status_bigger_than_image(self):
        img = _img(20, 30)
        out = hud.draw_status(img, [("x" * 200, hud.WHITE)] * 10)
        self.assertEqual(out.shape, img.shape)

    def test_draw_help(self):
        img = _img(200, 320, 128)
        keys = [("ESPACO", "iniciar/pausar"), ("R", "reiniciar"), ("F/ENTER", "finalizar e salvar"),
                ("D", "mapa de profundidade"), ("Q/ESC", "sair")]
        out = hud.draw_help(img, keys)
        self.assertEqual(out.shape, img.shape)
        self.assertFalse(np.array_equal(out[-10:], img[-10:]))
        self.assertTrue(np.all(out[:5] == 128))  # top untouched

    def test_draw_banner(self):
        img = _img()
        out = hud.draw_banner(img, "Rastreamento perdido")
        self.assertEqual(out.shape, img.shape)
        self.assertFalse(np.array_equal(out, img))


class TestCompose(unittest.TestCase):
    def test_same_height(self):
        out = hud.compose(_img(100, 150), _img(100, 80))
        self.assertEqual(out.shape, (100, 230, 3))

    def test_resize_right(self):
        out = hud.compose(_img(100, 150), _img(50, 40))
        self.assertEqual(out.shape, (100, 230, 3))

    def test_none_right(self):
        out = hud.compose(_img(100, 150), None)
        self.assertEqual(out.shape, (100, 150, 3))

    def test_gray_right(self):
        out = hud.compose(_img(10, 10), np.zeros((10, 5), np.uint8))
        self.assertEqual(out.shape, (10, 15, 3))


if __name__ == "__main__":
    unittest.main()
