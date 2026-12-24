"""Removal of augmentation artefacts."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.ui import chat_vision
from src.ui.chat_classify import _tidy
from src.vision.image_tidy import find_frame, main, noise_level, tidy_image


def scene(size=(400, 300)):
    """A photo-like picture: shaded background, box with a label."""
    x = np.linspace(150, 215, size[0])[None, :, None]
    image = Image.fromarray(np.broadcast_to(x, (size[1], size[0], 3)).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    draw.rectangle((120, 90, 280, 220), fill=(170, 110, 60))
    draw.rectangle((150, 120, 220, 160), fill=(240, 240, 240))
    draw.rectangle((230, 170, 270, 210), fill=(20, 20, 20))
    return image


def noisy(image, sigma=35):
    noise = np.random.default_rng(0).normal(0, sigma, (image.height, image.width, 3))
    return Image.fromarray((np.asarray(image, float) + noise).clip(0, 255).astype(np.uint8))


def error(a, b):
    """Mean difference in the middle, where no corner was cut off."""
    a, b = (np.asarray(i.resize((200, 150)), float)[40:110, 50:150] for i in (a, b))
    return np.abs(a - b).mean()


class TidyTest(unittest.TestCase):
    def test_rotation_is_undone_for_both_canvas_layouts(self):
        for angle in (-30, 12, 38):
            for expand in (False, True):
                with self.subTest(angle=angle, expand=expand):
                    turned = scene().rotate(angle, Image.Resampling.BICUBIC, expand=expand)
                    result, steps = tidy_image(turned, 400)
                    self.assertIn("straightened", steps)
                    self.assertLess(error(result, scene()), 12)
                    self.assertLess(error(result, scene()), error(turned, scene()) / 2)

    def test_objects_on_a_plain_background_are_not_turned(self):
        for color in ("black", "white"):
            image = Image.new("RGB", (400, 300), color)
            ImageDraw.Draw(image).polygon([(200, 40), (330, 150), (210, 260), (80, 170)],
                                          fill=(170, 110, 60))
            self.assertIsNone(find_frame(image), color)
        self.assertIsNone(find_frame(scene()))

    def test_noise_is_reduced(self):
        result, steps = tidy_image(noisy(scene()), 400)
        self.assertIn("denoised", steps)
        self.assertLess(noise_level(result), noise_level(noisy(scene())) / 3)
        self.assertLess(error(result, scene()), error(noisy(scene()), scene()))

    def test_dark_image_and_size(self):
        dark = scene().point(lambda v: v // 4)
        result, steps = tidy_image(dark, 800)
        self.assertEqual(steps, ["contrast", "enlarged"])
        self.assertEqual(max(result.size), 800)
        self.assertGreater(np.ptp(np.asarray(result)), np.ptp(np.asarray(dark)) * 1.5)

    def test_clean_image_is_unchanged(self):
        result, steps = tidy_image(scene(), 400)
        self.assertEqual(steps, [])
        self.assertTrue(np.array_equal(np.asarray(result), np.asarray(scene())))

    def test_chat_sends_the_tidied_copy_and_sheet_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.png"
            scene().rotate(20, expand=True).save(path)
            before = path.read_bytes()
            plain = chat_vision.encode_image(str(path), 512)[0]
            self.assertNotEqual(chat_vision.encode_image(str(path), 512, _tidy)[0], plain)
            self.assertEqual(path.read_bytes(), before)
            sheet = Path(tmp) / "out" / "sheet.jpg"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--images", tmp, "--output", str(sheet)]), 0)
            self.assertTrue(sheet.is_file())
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                main(["--images", tmp, "--output", str(sheet)])


if __name__ == "__main__":
    unittest.main()
