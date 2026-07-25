"""Avtomatik tomir segmentatsiyasi (Frangi "vesselness" filtri).

GT maskasi yo'q rasmlar uchun (real rentgen yoki yuklangan MRT).
  - MRT (MRA): tomir FONdan YORUG' -> vessel_dark=False
  - Rentgen angiografiya: tomir QORONG'I -> vessel_dark=True

Bosqichlar: normalizatsiya -> (ixtiyoriy CLAHE kontrast) -> Frangi
ko'p masshtabda -> threshold -> morfologik tozalash.
"""
from __future__ import annotations
import numpy as np
from skimage.filters import frangi, apply_hysteresis_threshold
from skimage.exposure import equalize_adapthist
from skimage.morphology import closing, disk
from scipy import ndimage as ndi


def segment_vessels(
    img: np.ndarray,
    *,
    vessel_dark: bool = True,
    sigmas=(1, 2, 3, 4, 5, 6, 7),
    use_clahe: bool = True,
    thresh_scale: float = 1.0,
    min_object: int = 60,
    close_radius: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Qaytaradi: (binary_mask, vesselness_response[0..1])."""
    g = img.astype(np.float32)
    g = (g - g.min()) / (np.ptp(g) + 1e-6)

    if use_clahe:
        g = equalize_adapthist(g, clip_limit=0.01)

    # frangi(black_ridges=True) qorong'i tomirlarni topadi
    vness = frangi(g, sigmas=sigmas, black_ridges=vessel_dark)
    vn = vness.astype(np.float32)
    vn = (vn - vn.min()) / (np.ptp(vn) + 1e-9)

    # chekka / ramka artefaktlarini bostirish
    m = 8
    vn[:m, :] = vn[-m:, :] = vn[:, :m] = vn[:, -m:] = 0.0

    # Gisterezis chegarasi: kuchli "urug'"lardan (yuqori chegara) tomirni
    # past chegara bilan o'stiramiz. Bu bog'langan tomirlarni ajratib,
    # yakka shovqin nuqtalarini rad etadi. thresh_scale kattaroq -> qattiqroq.
    pos = vn[vn > 0]
    if pos.size == 0:
        return np.zeros_like(vn, bool), vn
    lo_p = float(np.clip(75.0 + 8.0 * (thresh_scale - 1.0), 50, 97))
    hi_p = float(np.clip(92.0 + 4.0 * (thresh_scale - 1.0), 80, 99.5))
    t_lo = np.percentile(pos, lo_p)
    t_hi = np.percentile(pos, hi_p)
    mask = apply_hysteresis_threshold(vn, t_lo, t_hi)

    if close_radius > 0:
        mask = closing(mask, disk(close_radius))
    if min_object > 0:
        lbl, n = ndi.label(mask)
        if n:
            sizes = np.bincount(lbl.ravel())
            keep = sizes >= min_object
            keep[0] = False
            mask = keep[lbl]
    return mask, vn
