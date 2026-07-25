"""Nazoratli (sintetik) baholash.

Har bir syntax rasmidan:
  - 1 ta NEGATIV namuna (toza rekonstruksiya)
  - 1 ta POZITIV namuna (ma'lum joyda sun'iy stenoz)
yasab, geometrik detektorni sinaymiz.

Metrikalar:
  - Specificity  = negativlarni to'g'ri "stenoz yo'q" deb topish
  - Sensitivity  = pozitivlarni to'g'ri "stenoz bor" deb topish
  - Lokalizatsiya xatosi (px) — topilgan lezyon GT nuqtaga qanchalik yaqin
  - Foizlar bo'yicha sezuvchanlik (55-65 / 65-75 / 75-85%)
"""
from __future__ import annotations
import sys, argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dataio, synth, pipeline


def nearest_lesion_dist(res, gt):
    if not res.lesions:
        return None
    d = [np.hypot(l.row - gt.row, l.col - gt.col) for l in res.lesions]
    return float(min(d))


def run(root="dataset", task="syntax", split="train", n=None, seed=0,
        loc_tol=25.0, params=None):
    params = params or {}
    images, by_img, cats, img_dir = dataio.load_split(root, task, split)
    rng = np.random.default_rng(seed)
    ids = [i for i in images if len(by_img[i]) >= 3]
    if n:
        ids = ids[:n]

    tn = fp = tp = fn = 0
    loc_errors = []
    by_band = {"55-65": [0, 0], "65-75": [0, 0], "75-85": [0, 0]}  # [hit,total]
    skipped = 0

    for iid in ids:
        im = images[iid]
        mask = dataio.rasterize_mask(by_img[iid], im["width"], im["height"])
        if mask.sum() < 200:
            continue

        # NEGATIV
        clean, _ = synth.reconstruct_and_maybe_inject(mask, rng, inject=False)
        rn = pipeline.analyze_mask(clean, **params)
        if rn.has_stenosis:
            fp += 1
        else:
            tn += 1

        # POZITIV
        inj, gt = synth.reconstruct_and_maybe_inject(mask, rng, inject=True)
        if gt is None:
            skipped += 1
            continue
        rp = pipeline.analyze_mask(inj, **params)
        band = ("55-65" if gt.pct < 65 else "65-75" if gt.pct < 75 else "75-85")
        by_band[band][1] += 1
        if rp.has_stenosis:
            tp += 1
            by_band[band][0] += 1
            d = nearest_lesion_dist(rp, gt)
            if d is not None:
                loc_errors.append(d)
        else:
            fn += 1

    n_neg, n_pos = tn + fp, tp + fn
    spec = tn / n_neg if n_neg else float("nan")
    sens = tp / n_pos if n_pos else float("nan")
    loc = np.array(loc_errors)
    within = float((loc <= loc_tol).mean()) if len(loc) else float("nan")

    print(f"\n=== NAZORATLI (SINTETIK) BAHOLASH — {task}/{split} ===")
    print(f"namunalar: {n_neg} negativ, {n_pos} pozitiv "
          f"(inject qilinmagan/skip: {skipped})")
    print(f"\nSpecificity (negativ->to'g'ri): {spec*100:5.1f}%   "
          f"(TN={tn}, FP={fp})")
    print(f"Sensitivity (pozitiv->to'g'ri): {sens*100:5.1f}%   "
          f"(TP={tp}, FN={fn})")
    print(f"Balansli aniqlik: {0.5*(spec+sens)*100:5.1f}%")
    print(f"\nSezuvchanlik torayish foizi bo'yicha:")
    for b, (h, t) in by_band.items():
        if t:
            print(f"  {b}%: {h}/{t} = {h/t*100:4.0f}%")
    if len(loc):
        print(f"\nLokalizatsiya (topilgan pozitivlar uchun):")
        print(f"  median xato: {np.median(loc):4.1f} px   "
              f"o'rtacha: {loc.mean():4.1f} px")
        print(f"  {loc_tol:.0f}px ichida to'g'ri joylashgan: {within*100:.0f}%")
    return dict(spec=spec, sens=sens, tp=tp, fp=fp, tn=tn, fn=fn,
                loc_median=float(np.median(loc)) if len(loc) else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(split=a.split, n=a.n, seed=a.seed)
