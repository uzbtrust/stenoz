"""Detektor parametrlarini grid-search bilan optimallashtirish.

Sintetik (nazoratli) sinov ustida balansli aniqlikni maksimallashtiradi.
Har parametr to'plami uchun train split'da baholab, eng yaxshisini tanlaydi.
"""
from __future__ import annotations
import sys, itertools
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dataio, synth, pipeline


def build_samples(root, split, n, seed):
    """Bir marta yasab, barcha parametrlar uchun qayta ishlatamiz."""
    images, by_img, cats, img_dir = dataio.load_split(root, "syntax", split)
    rng = np.random.default_rng(seed)
    ids = [i for i in images if len(by_img[i]) >= 3][:n]
    samples = []  # (mask, gt|None)
    for iid in ids:
        im = images[iid]
        m = dataio.rasterize_mask(by_img[iid], im["width"], im["height"])
        if m.sum() < 200:
            continue
        clean, _ = synth.reconstruct_and_maybe_inject(m, rng, inject=False)
        inj, gt = synth.reconstruct_and_maybe_inject(m, rng, inject=True)
        samples.append((clean, None))
        if gt is not None:
            samples.append((inj, gt))
    return samples


def score(samples, params, loc_tol=25.0):
    tn = fp = tp = fn = 0
    loc_ok = 0
    for mask, gt in samples:
        res = pipeline.analyze_mask(mask, **params)
        if gt is None:
            fp += res.has_stenosis
            tn += not res.has_stenosis
        else:
            if res.has_stenosis:
                tp += 1
                d = min(np.hypot(l.row - gt.row, l.col - gt.col)
                        for l in res.lesions)
                loc_ok += d <= loc_tol
            else:
                fn += 1
    spec = tn / (tn + fp) if (tn + fp) else 0
    sens = tp / (tp + fn) if (tp + fn) else 0
    bal = 0.5 * (spec + sens)
    loc = loc_ok / tp if tp else 0
    return dict(bal=bal, spec=spec, sens=sens, loc=loc, tp=tp, fp=fp)


def main():
    root, split, n, seed = "dataset", "train", 250, 0
    print("namunalar tayyorlanmoqda...")
    samples = build_samples(root, split, n, seed)
    print(f"{len(samples)} namuna\n")

    grid = dict(
        threshold=[45, 50, 55],
        win=[8, 10, 13, 16],
        gap=[2, 3, 4],
        r_ref_floor=[1.5, 2.0, 2.5],
        min_run=[1, 2],
    )
    keys = list(grid)
    best = None
    results = []
    combos = list(itertools.product(*grid.values()))
    print(f"{len(combos)} kombinatsiya sinaladi...")
    for i, vals in enumerate(combos):
        p = dict(zip(keys, vals))
        s = score(samples, p)
        results.append((s["bal"], p, s))
        if best is None or s["bal"] > best[0]:
            best = (s["bal"], p, s)
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/{len(combos)}  hozirgi eng yaxshi bal={best[0]:.3f}")

    results.sort(key=lambda t: -t[0])
    print("\n=== TOP 8 ===")
    for bal, p, s in results[:8]:
        print(f"bal={bal:.3f} spec={s['spec']:.2f} sens={s['sens']:.2f} "
              f"loc={s['loc']:.2f} | {p}")
    print(f"\nENG YAXSHI: {best[1]}")
    print(f"  balansli={best[2]['bal']:.3f} spec={best[2]['spec']:.3f} "
          f"sens={best[2]['sens']:.3f} loc={best[2]['loc']:.3f}")


if __name__ == "__main__":
    main()
