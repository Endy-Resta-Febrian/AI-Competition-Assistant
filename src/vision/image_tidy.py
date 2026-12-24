"""Undo augmentation artefacts before a person or a vision model looks at an image.

``tidy_image`` turns a rotated picture straight and greys out its empty border,
reduces speckle noise, stretches a very dark or very pale image and enlarges a
small one. Every step runs only when the image shows that artefact, and the
names of the steps that ran are returned. Files are never changed.

Not possible from the pixels alone: whether a picture is upside down or
mirrored, and detail that the augmentation destroyed.

    python -m src.vision.image_tidy --images FOLDER --output compare.jpg
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

NEUTRAL = 127
WORK_SIDE = 256            # the border is searched on a small copy
MIN_BORDER = 0.02          # share of the image
MIN_FIT = 0.80             # overlap of the border found and the border expected
MIN_ANGLE = 2
NOISE_LEVEL = 9.0          # standard deviation, 0-255
NOISE_SIDE = 640           # noisy images hold no finer detail than this
MAX_GAIN = 2.0


# ----------------------------------------------------------------- rotation

def _empty_border(small):
    """Mask of the even areas in the corners, or None when it is no plain fill."""
    pixels = np.asarray(small.filter(ImageFilter.MedianFilter(5)), np.int16)
    corners = np.array([np.median(pixels[y, x].reshape(-1, 3), 0)
                        for y in (slice(0, 3), slice(-3, None))
                        for x in (slice(0, 3), slice(-3, None))])
    color = np.median(corners, 0)
    if np.ptp(color) > 24 or (np.abs(corners - color).max(1) < 28).sum() < 3:
        return None                                  # the fill is black, grey or white
    areas, _ = ndimage.label(np.abs(pixels - color).max(2) < 30)
    touching = {areas[y, x] for y in (1, -2) for x in (1, -2)} - {0}
    return np.isin(areas, list(touching))


def _outside(corners, shape):
    canvas = Image.new("1", (shape[1], shape[0]), 1)
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in corners], fill=0)
    return np.asarray(canvas)


def _fit(border, corners):
    expected = _outside(corners, border.shape)
    return (border & expected).sum() / max(1, (border | expected).sum())


def _turned_frame(width, height, angle, scale):
    """Corners of the full frame, turned about its centre."""
    a = np.deg2rad(angle)
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    half = np.array([[-width, -height], [width, -height], [width, height], [-width, height]]) / 2
    return scale * half @ turn.T + np.array([width, height]) / 2


def _diamond(border):
    """Corners of a picture that touches every side of a grown canvas, or None."""
    height, width = border.shape
    y, x = np.nonzero(~border)
    near = 0.03 * max(width, height)
    if (y.min() > near or x.min() > near
            or y.max() < height - 1 - near or x.max() < width - 1 - near):
        return None

    def middle(values, at):
        return float(np.median(values[at]))

    corners = np.array([
        [middle(x, y <= y.min() + 1), y.min()], [x.max(), middle(y, x >= x.max() - 1)],
        [middle(x, y >= y.max() - 1), y.max()], [x.min(), middle(y, x <= x.min() + 1)]], float)
    rise = corners[1] - corners[0]
    if np.degrees(np.arctan2(rise[1], rise[0])) > 45:      # take the smaller turn
        corners = np.roll(corners, 1, axis=0)
    return corners


def find_frame(image):
    """Corners (from top left, clockwise) of a rotated picture, or None.

    Two layouts are recognised: the canvas kept its size, so the corners of the
    picture were cut off, or it grew, so every corner touches one side. An
    object on an even background fits neither and is left alone.
    """
    scale = WORK_SIDE / max(image.size)
    small = image.resize([max(16, round(v * scale)) for v in image.size], Image.Resampling.BOX)
    border = _empty_border(small)
    if border is None or not MIN_BORDER < border.mean() < 0.75:
        return None
    height, width = border.shape
    candidates = [_turned_frame(width, height, angle, zoom)
                  for angle in range(-45, 46) if abs(angle) >= MIN_ANGLE
                  for zoom in (0.8, 0.9, 1.0, 1.1, 1.2)]
    diamond = _diamond(border)
    if diamond is not None:
        candidates.append(diamond)
    best = max(candidates, key=lambda c: _fit(border, c))
    if _fit(border, best) < MIN_FIT:
        return None
    return best * np.array([image.width / width, image.height / height])


def straighten(image):
    """(picture turned straight, mask of its real pixels), or None."""
    corners = find_frame(image)
    if corners is None:
        return None
    a, b, _, d = corners
    size = (max(1, round(np.linalg.norm(b - a))), max(1, round(np.linalg.norm(d - a))))
    across, down = (b - a) / size[0], (d - a) / size[1]
    matrix = (across[0], down[0], a[0], across[1], down[1], a[1])
    real = Image.new("L", image.size, 255)
    turned = image.transform(size, Image.Transform.AFFINE, matrix, Image.Resampling.BICUBIC)
    mask = real.transform(size, Image.Transform.AFFINE, matrix, Image.Resampling.NEAREST)
    return turned, np.asarray(mask) > 0


# --------------------------------------------------------- noise and contrast

def noise_level(image):
    """Standard deviation of pixel noise; plain texture stays low."""
    gray = np.asarray(image.convert("L"), np.float32)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    return float(np.median(np.abs(ndimage.convolve(gray, kernel))) / 0.6745 / 6)


def denoise(image, level):
    """Non-local means: average the nearby pixels whose surroundings look alike."""
    pixels = np.asarray(image, np.float32)
    guide = ndimage.gaussian_filter(pixels, (0.8, 0.8, 0)).mean(2)
    spread = 2 * (0.35 * level) ** 2
    total, weights = pixels.copy(), np.ones(guide.shape, np.float32)
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            if (dy, dx) == (0, 0):
                continue
            shift = (dy, dx)
            difference = ndimage.uniform_filter((guide - np.roll(guide, shift, (0, 1))) ** 2, 5)
            weight = np.exp(-difference / spread)
            total += np.roll(pixels, shift, (0, 1)) * weight[..., None]
            weights += weight
    return Image.fromarray((total / weights[..., None]).clip(0, 255).astype(np.uint8))


def stretch(image, mask):
    """Use more of the brightness range, or None when the image is fine."""
    gray = np.asarray(image.convert("L"))[mask]
    low, high = np.percentile(gray, (1, 99))
    if high - low < 8 or not (high < 130 or low > 130):
        return None
    gain = min(MAX_GAIN, 235 / (high - low))
    pixels = (np.asarray(image, np.float32) - (low + high) / 2) * gain + 127
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))


# ---------------------------------------------------------------------- all

def tidy_image(image, side=1024, max_enlarge=3.0):
    """(RGB copy with its longest side at most ``side``, names of the steps that ran)."""
    image = image.convert("RGB")
    level, steps = noise_level(image), []
    limit = min(side, NOISE_SIDE) if level >= NOISE_LEVEL else side
    if max(image.size) > limit:
        image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
        level = noise_level(image)
    mask = np.ones((image.height, image.width), bool)
    turned = straighten(image)
    if turned:
        image, mask = turned
        steps.append("straightened")
    if level >= NOISE_LEVEL:
        image = denoise(image, level)
        steps.append("denoised")
    stretched = stretch(image, mask)
    if stretched:
        image = stretched
        steps.append("contrast")
    if not mask.all():
        pixels = np.array(image)
        pixels[~mask] = NEUTRAL
        image = Image.fromarray(pixels)
    factor = min(max_enlarge, side / max(image.size))
    if factor > 1.05:
        image = image.resize([max(1, round(v * factor)) for v in image.size], Image.Resampling.LANCZOS)
        steps.append("enlarged")
    elif factor < 1:
        image.thumbnail((side, side), Image.Resampling.LANCZOS)
    return image, steps


def compare_sheet(paths, side=1024, tile=300):
    """One picture with every image before (left) and after (right) tidying."""
    sheet = Image.new("RGB", (2 * tile + 10, len(paths) * (tile + 20)), "white")
    draw = ImageDraw.Draw(sheet)
    for number, path in enumerate(paths):
        with Image.open(path) as source:
            before = source.convert("RGB")
        after, steps = tidy_image(before, side)
        top = number * (tile + 20)
        draw.text((2, top + 3), f"{path.name}: {', '.join(steps) or 'unchanged'}", fill="black")
        for column, image in enumerate((before, after)):
            image.thumbnail((tile, tile))
            sheet.paste(image, (column * (tile + 10), top + 18))
    return sheet


def main(argv=None):
    parser = argparse.ArgumentParser(description="Show images before and after tidying.")
    parser.add_argument("--images", required=True, type=Path, help="folder of images")
    parser.add_argument("--output", required=True, type=Path, help="new .jpg file")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output} exists; choose a new name")
    if args.images.is_dir():
        paths = sorted(p for p in args.images.iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"))
    else:
        paths = []
    if not paths or args.limit < 1:
        parser.error("no image to show")
    chosen = sorted(random.Random(args.seed).sample(paths, min(args.limit, len(paths))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    compare_sheet(chosen).save(args.output, quality=90)
    print(f"{len(chosen)} images: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
