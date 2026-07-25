"""
Geometrik stenoz detektori — yadro moduli.

Mantiq (izohlanadigan / explainable):
  1. Tomir binary maskasi (GT poligon yoki Frangi segmentatsiyadan).
  2. Skeletonization -> tomir markaziy chizig'i (centerline).
  3. Distance transform -> har markaziy nuqtada lokal radius.
  4. Skeletonni yo'llarga (branch) ajratish (skan), har yo'l bo'ylab radius profili.
  5. Har profil bo'yicha "yelka" mos yozuvi bilan torayishni topish:
        ref(s) = min( chap_oynadagi_max_radius, o'ng_oynadagi_max_radius )
        %stenoz(s) = (1 - r(s)/ref(s)) * 100
     Ikkala tomonda ham normal tomir talab qilingani uchun tabiiy
     torayish (tomir uchi) xato "stenoz" deb belgilanmaydi.

Rasm darajasidagi javob: agar biror tomirda chegaradan oshiq torayish
bo'lsa -> "stenoz bor", aks holda "stenoz yo'q".
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skan import Skeleton


def _remove_small(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Kichik ajralgan bo'laklarni (shovqin) olib tashlash (versiyaga bog'liq emas)."""
    if min_size <= 0:
        return mask
    lbl, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(lbl.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[lbl]


# --------------------------------------------------------------------------
# Ma'lumot tuzilmalari
# --------------------------------------------------------------------------
@dataclass
class Lesion:
    """Bitta topilgan stenoz (torayish)."""
    row: float                 # eng tor nuqta koordinatasi (y)
    col: float                 # eng tor nuqta koordinatasi (x)
    pct: float                 # torayish foizi, %
    r_min: float               # eng tor radius (px)
    r_ref: float               # mos yozuv (normal) radius (px)
    path_id: int               # qaysi tomir yo'li


@dataclass
class Result:
    """Bitta rasm uchun yakuniy natija."""
    has_stenosis: bool
    lesions: list[Lesion] = field(default_factory=list)
    # oraliq natijalar (vizualizatsiya / debug uchun)
    mask: np.ndarray | None = None
    skeleton: np.ndarray | None = None
    distance: np.ndarray | None = None

    @property
    def max_pct(self) -> float:
        return max((l.pct for l in self.lesions), default=0.0)

    def label(self) -> str:
        return "stenoz bor" if self.has_stenosis else "stenoz yo'q"


# --------------------------------------------------------------------------
# Yadro: bitta tomir profili bo'yicha stenoz qidirish
# --------------------------------------------------------------------------
def _rolling_side_reference(r: np.ndarray, win: int, gap: int) -> np.ndarray:
    """Har nuqta uchun ikkala tomonning ("yelka") minimal maksimumi.

    ref[i] = min( max(r[i-gap-win : i-gap]),  max(r[i+gap+1 : i+gap+win+1]) )
    Bu fokal stenozni ajratadi: torayish uchun ikkala yonida ham
    kengroq (normal) tomir bo'lishi shart.
    """
    n = len(r)
    ref = np.zeros(n)
    for i in range(n):
        l0, l1 = max(0, i - gap - win), max(0, i - gap)
        r0, r1 = min(n, i + gap + 1), min(n, i + gap + 1 + win)
        left = r[l0:l1].max() if l1 > l0 else 0.0
        right = r[r0:r1].max() if r1 > r0 else 0.0
        # ikkala tomon ham mavjud bo'lishi kerak, aks holda 0 (chetlarni rad etamiz)
        ref[i] = min(left, right) if (left > 0 and right > 0) else 0.0
    return ref


def _detect_on_profile(
    r: np.ndarray,
    coords: np.ndarray,
    path_id: int,
    *,
    threshold: float,
    win: int,
    gap: int,
    r_ref_floor: float,
    min_run: int,
) -> list[Lesion]:
    """Bitta tomir yo'li bo'yicha stenoz(lar)ni topadi."""
    n = len(r)
    if n < 2 * (win + gap) + 1:      # baholash uchun juda kalta yo'l
        return []
    r_s = ndi.median_filter(r, size=3)          # 1px skeleton shovqinini kamaytirish
    ref = _rolling_side_reference(r_s, win, gap)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = np.where(ref >= r_ref_floor, (1.0 - r_s / ref) * 100.0, 0.0)
    pct = np.nan_to_num(pct, nan=0.0, posinf=0.0, neginf=0.0)

    flagged = pct > threshold
    lesions: list[Lesion] = []
    i = 0
    while i < n:
        if flagged[i]:
            j = i
            while j < n and flagged[j]:
                j += 1
            run = slice(i, j)
            if (j - i) >= min_run:
                k = i + int(np.argmax(pct[run]))     # eng tor nuqta
                lesions.append(Lesion(
                    row=float(coords[k, 0]), col=float(coords[k, 1]),
                    pct=float(pct[k]), r_min=float(r_s[k]),
                    r_ref=float(ref[k]), path_id=path_id,
                ))
            i = j
        else:
            i += 1
    return lesions


def compute_profiles(mask: np.ndarray, *, win: int = 10, gap: int = 3,
                     r_ref_floor: float = 2.0, min_object: int = 40):
    """Vizualizatsiya uchun har tomir yo'li bo'yicha profil ma'lumoti.

    Qaytaradi: list of dict(coords, r, ref, pct, length).
    """
    mask = _remove_small(np.asarray(mask, bool), min_object)
    if mask.sum() == 0:
        return []
    distance = ndi.distance_transform_edt(mask)
    skel = skeletonize(mask)
    if skel.sum() < 5:
        return []
    out = []
    try:
        sk = Skeleton(skel, source_image=distance)
    except Exception:
        return []
    for pid in range(sk.n_paths):
        coords = sk.path_coordinates(pid)
        rc = np.round(coords).astype(int)
        rc[:, 0] = np.clip(rc[:, 0], 0, distance.shape[0] - 1)
        rc[:, 1] = np.clip(rc[:, 1], 0, distance.shape[1] - 1)
        r = distance[rc[:, 0], rc[:, 1]]
        r_s = ndi.median_filter(r, size=3)
        ref = _rolling_side_reference(r_s, win, gap)
        with np.errstate(divide="ignore", invalid="ignore"):
            pct = np.where(ref >= r_ref_floor, (1.0 - r_s / ref) * 100.0, 0.0)
        pct = np.nan_to_num(pct, nan=0.0, posinf=0.0, neginf=0.0)
        out.append(dict(path_id=pid, coords=coords, r=r_s, ref=ref,
                        pct=pct, length=len(r_s)))
    return out


# --------------------------------------------------------------------------
# To'liq pipeline: maska -> natija
# --------------------------------------------------------------------------
def analyze_mask(
    mask: np.ndarray,
    *,
    threshold: float = 50.0,     # stenoz chegarasi, %
    win: int = 10,               # "yelka" oynasi (px)
    gap: int = 3,                # torayish zonasidan chetlanish (px)
    r_ref_floor: float = 2.0,    # juda ingichka shoxlarni e'tiborsiz qoldirish
    min_run: int = 1,            # minimal ketma-ket flagged nuqtalar
    min_object: int = 40,        # kichik shovqin bo'laklarini olib tashlash
    keep_intermediate: bool = True,
) -> Result:
    """Tomir binary maskasidan stenoz bor/yo'qligini aniqlaydi."""
    mask = np.asarray(mask, dtype=bool)
    if min_object > 0:
        mask = _remove_small(mask, min_object)

    if mask.sum() == 0:
        return Result(has_stenosis=False)

    distance = ndi.distance_transform_edt(mask)
    skel = skeletonize(mask)
    if skel.sum() < 5:
        return Result(has_stenosis=False,
                      mask=mask if keep_intermediate else None)

    lesions: list[Lesion] = []
    try:
        sk = Skeleton(skel, source_image=distance)
        for pid in range(sk.n_paths):
            coords = sk.path_coordinates(pid)        # (m,2) ordered (row,col)
            rc = np.round(coords).astype(int)
            rc[:, 0] = np.clip(rc[:, 0], 0, distance.shape[0] - 1)
            rc[:, 1] = np.clip(rc[:, 1], 0, distance.shape[1] - 1)
            r = distance[rc[:, 0], rc[:, 1]]
            lesions += _detect_on_profile(
                r, coords, pid, threshold=threshold, win=win, gap=gap,
                r_ref_floor=r_ref_floor, min_run=min_run)
    except Exception:
        # skan ba'zi degenerativ skeletlar bilan qoqilishi mumkin
        return Result(has_stenosis=False,
                      mask=mask if keep_intermediate else None,
                      skeleton=skel if keep_intermediate else None,
                      distance=distance if keep_intermediate else None)

    return Result(
        has_stenosis=len(lesions) > 0,
        lesions=lesions,
        mask=mask if keep_intermediate else None,
        skeleton=skel if keep_intermediate else None,
        distance=distance if keep_intermediate else None,
    )
