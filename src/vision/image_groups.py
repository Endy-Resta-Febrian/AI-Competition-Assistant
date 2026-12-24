"""Group copies of one photo, so that they never sit on both sides of a split.

Competition images are often the same photo saved several times with another
rotation, brightness or noise. Every image becomes a small picture with
brightness and contrast removed, and every pair is compared at several
rotations, as it is and mirrored. Pairs that correlate at least ``threshold``
belong together.

Only the largest centred circle is compared. It holds the same content after a
rotation, and it leaves out the black corners that a rotation adds.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

SIDE = 24           # compared picture
SOURCE = 48         # stored picture, finer so that rotating it stays accurate
STEP = 6            # degrees between two compared rotations
THRESHOLD = 0.93


def thumbnail(path):
    """Centred square of the image, or black for an unreadable one."""
    from PIL import Image, ImageOps
    try:
        with Image.open(path) as source:
            source.draft("RGB", (SOURCE * 4, SOURCE * 4))
            image = ImageOps.exif_transpose(source).convert("RGB")
        return np.asarray(ImageOps.fit(image, (SOURCE, SOURCE), Image.Resampling.BOX))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return np.zeros((SOURCE, SOURCE, 3), np.uint8)


def _rotation(angle, mirror):
    """Sparse matrix from the pixels of a thumbnail to the rotated circle."""
    from scipy.sparse import csr_matrix
    fine = (np.arange(SOURCE) + 0.5) / SOURCE * 2 - 1
    y, x = np.meshgrid(fine, fine, indexing="ij")
    inside = np.nonzero((x ** 2 + y ** 2 <= 1).ravel())[0]
    x, y = x.ravel()[inside], y.ravel()[inside]
    if mirror:
        x = -x
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    column = np.clip(((c * x - s * y + 1) / 2 * SIDE).astype(int), 0, SIDE - 1)
    row = np.clip(((s * x + c * y + 1) / 2 * SIDE).astype(int), 0, SIDE - 1)
    axis = (np.arange(SIDE) + 0.5) / SIDE * 2 - 1
    circle = (axis[:, None] ** 2 + axis[None, :] ** 2 <= 0.9).ravel()
    target = row * SIDE + column
    count = np.bincount(target, minlength=SIDE * SIDE)
    matrix = csr_matrix((1.0 / count[target], (target, inside)),
                        shape=(SIDE * SIDE, SOURCE * SOURCE), dtype=np.float32)
    return matrix[np.nonzero(circle)[0]]


def _signatures(thumbnails, angle=0, mirror=False):
    """Zero-mean unit vector per thumbnail, zeros where the picture is flat."""
    n = len(thumbnails)
    matrix = _rotation(angle, mirror)
    parts = [(matrix @ thumbnails[..., c].reshape(n, -1).T.astype(np.float32)).T
             for c in range(3)]
    vectors = np.concatenate(parts, axis=1)
    vectors -= vectors.mean(1, keepdims=True)
    spread = vectors.std(1, keepdims=True)
    vectors /= np.maximum(spread, 1e-6) * np.sqrt(vectors.shape[1])
    vectors[spread[:, 0] < 2] = 0       # below 2 of 255 there is nothing to compare
    return vectors


def group_thumbnails(thumbnails, threshold=THRESHOLD, max_angle=90, block=2048):
    """Group number of every thumbnail; linked pairs are joined transitively."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(thumbnails)
    base = _signatures(thumbnails)
    left, right = [], []
    for mirror in (False, True):
        # Turning one image left equals turning the other right, so unmirrored
        # pairs need only one direction. A mirrored pair needs both.
        first = -max_angle if mirror else 0
        for angle in range(first, max_angle + 1, STEP):
            turned = _signatures(thumbnails, angle, mirror)
            for start in range(0, n, block):
                a, b = np.nonzero(turned[start:start + block] @ base.T >= threshold)
                left.append(a + start)
                right.append(b)
    left, right = np.concatenate(left), np.concatenate(right)
    links = coo_matrix((np.ones(len(left), np.int32), (left, right)), shape=(n, n))
    return connected_components(links, directed=False)[1]


def group_images(paths, threshold=THRESHOLD, threads=8):
    with ThreadPoolExecutor(threads) as pool:
        pictures = np.stack(list(pool.map(thumbnail, paths)))
    return group_thumbnails(pictures, threshold)
