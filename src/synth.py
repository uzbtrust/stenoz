"""Sintetik stenoz generatori — nazoratli sinov uchun.

Toza tomir maskasini uning o'z medial o'qi (skeleton + radius) bo'yicha
disklardan qayta quramiz. Bir tomirning ma'lum joyida radiusni silliq
"o'yiq" (Hann notch) bilan kamaytirib, aniq ma'lum joyi va foizi bo'lgan
sun'iy stenoz hosil qilamiz. Toza va toraygan maskalar bir xil
rekonstruksiyadan chiqqani uchun yagona farq — kiritilgan torayish.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skan import Skeleton


@dataclass
class Injection:
    row: float
    col: float
    pct: float          # kiritilgan torayish foizi


def _draw_disks(shape, coords, radii) -> np.ndarray:
    """(row,col) nuqtalarda mos radiusli disklar birlashmasi."""
    out = np.zeros(shape, dtype=bool)
    H, W = shape
    for (rr, cc), rad in zip(coords, radii):
        rad = max(rad, 0.0)
        R = int(np.ceil(rad))
        if R < 1:
            continue
        r0, r1 = max(0, int(rr) - R), min(H, int(rr) + R + 1)
        c0, c1 = max(0, int(cc) - R), min(W, int(cc) + R + 1)
        ys, xs = np.ogrid[r0:r1, c0:c1]
        out[r0:r1, c0:c1] |= (ys - rr) ** 2 + (xs - cc) ** 2 <= rad ** 2
    return out


def reconstruct_and_maybe_inject(
    mask: np.ndarray,
    rng: np.random.Generator,
    *,
    inject: bool,
    pct_range=(55.0, 85.0),
    half_len=6,             # o'yiq yarim uzunligi (skeleton nuqtalarida)
    min_median_r=2.5,       # faqat yetarlicha yo'g'on tomirga stenoz qo'yamiz
):
    """Qaytaradi: (yangi_mask, injection|None).

    inject=False -> toza rekonstruksiya (negativ namuna).
    inject=True  -> bitta tomirda sun'iy stenoz (pozitiv namuna).
    """
    mask = np.asarray(mask, dtype=bool)
    distance = ndi.distance_transform_edt(mask)
    skel = skeletonize(mask)
    if skel.sum() < 5:
        return mask.copy(), None

    sk = Skeleton(skel, source_image=distance)
    all_coords, all_radii = [], []
    paths = []
    for pid in range(sk.n_paths):
        coords = sk.path_coordinates(pid)
        rc = np.round(coords).astype(int)
        rc[:, 0] = np.clip(rc[:, 0], 0, distance.shape[0] - 1)
        rc[:, 1] = np.clip(rc[:, 1], 0, distance.shape[1] - 1)
        r = distance[rc[:, 0], rc[:, 1]].astype(float)
        paths.append((coords, r))
        all_coords.append(coords)
        all_radii.append(r.copy())

    injection = None
    if inject:
        # yetarlicha uzun va yo'g'on yo'llarni tanlaymiz
        cand = [i for i, (c, r) in enumerate(paths)
                if len(r) >= 2 * half_len + 20 and np.median(r) >= min_median_r]
        if cand:
            pid = int(rng.choice(cand))
            coords, r = paths[pid]
            lo, hi = half_len + 6, len(r) - half_len - 6
            c = int(rng.integers(lo, hi))
            pct = float(rng.uniform(*pct_range))
            depth = pct / 100.0
            idx = np.arange(c - half_len, c + half_len + 1)
            notch = 1.0 - depth * 0.5 * (1 + np.cos(np.pi * (idx - c) / half_len))
            all_radii[pid][idx] = all_radii[pid][idx] * notch
            injection = Injection(row=float(coords[c, 0]),
                                  col=float(coords[c, 1]), pct=pct)

    coords_flat = np.vstack(all_coords)
    radii_flat = np.concatenate(all_radii)
    new_mask = _draw_disks(mask.shape, coords_flat, radii_flat)
    return new_mask, injection
