# ColorPick palette extraction regression tests
import unittest
from PIL import Image
from colorpick.palette import extract_palette, palette_png, extract_all_color_groups

class PaletteTests(unittest.TestCase):
    def test_single_color(self):
        colors = extract_palette(Image.new('RGB', (30, 30), (255, 0, 0)), 5)
        self.assertEqual(len(colors), 1)
        self.assertEqual(colors[0]['hex'], '#FF0000')
        self.assertEqual(colors[0]['percent'], 100.0)

    def test_two_colors(self):
        im = Image.new('RGB', (20, 10), 'red')
        for x in range(10, 20):
            for y in range(10):
                im.putpixel((x, y), (0, 0, 255))
        colors = extract_palette(im, 2)
        self.assertEqual({x['hex'] for x in colors}, {'#FF0000', '#0000FF'})
        self.assertAlmostEqual(sum(x['percent'] for x in colors), 100, delta=.02)
        self.assertTrue(palette_png(colors).startswith(b'\x89PNG'))

    def test_auto_groups_keep_small_pink_region(self):
        import numpy as np
        arr = np.zeros((100, 100, 3), dtype=np.uint8)
        arr[:] = (45, 115, 65)
        arr[:60, :] = (40, 100, 165)
        arr[70:80, 70:80] = (250, 85, 165)
        groups = extract_all_color_groups(Image.fromarray(arr))
        self.assertGreaterEqual(len(groups), 3)
        self.assertTrue(any(r['rgb'][0] > 180 and r['rgb'][2] > 100 and r['rgb'][1] < 140 for r in groups))

if __name__ == '__main__':
    unittest.main()
