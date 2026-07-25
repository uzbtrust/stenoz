"""Real rentgen bo'yicha baholash (stenosis to'plami).

Bu to'plamdagi HAR bir rasmda kardiolog belgilagan stenoz bor (barchasi
pozitiv). Shuning uchun o'lchaymiz:
  - Sensitivity (recall): pipeline "stenoz bor" degan rasmlar ulushi
  - Lokalizatsiya hit: topilgan lezyon(lar)dan biri biror GT quti ichiga
    tushgan rasmlar ulushi
  - O'rtacha lezyon/rasm (yolg'on-pozitiv ko'rsatkichi sifatida)

Eslatma: raw rentgenda avto-segmentatsiya shovqinli — bu real-dunyo
qiyinligini ko'rsatadi; detektor mantig'ining o'zi sintetik sinovda
alohida baholanadi (eval_synthetic.py).
"""
from __future__ import annotations
import sys, argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dataio, segment, pipeline


def in_any_box(pt, boxes, pad=6.0):
    y, x = pt
    for (bx, by, bw, bh) in boxes:
        if bx - pad <= x <= bx + bw + pad and by - pad <= y <= by + bh + pad:
            return True
    return False


def run(root="dataset", split="val", n=None, seg=None, params=None,
        use_dl=False):
    seg = seg or dict(vessel_dark=True)
    params = params or {}
    if use_dl:
        import dlseg
        assert dlseg.available(), "U-Net modeli topilmadi (models/unet_vessel.pt)"
    images, by_img, cats, img_dir = dataio.load_split(root, "stenosis", split)
    ids = [i for i in images if by_img[i]]
    if n:
        ids = ids[:n]

    detected = hit = 0
    n_les = []
    for k, iid in enumerate(ids):
        im = images[iid]
        photo = dataio.load_gray(img_dir / im["file_name"])
        if use_dl:
            import dlseg
            mask, _ = dlseg.segment_vessels_dl(photo)
        else:
            mask, _ = segment.segment_vessels(photo, **seg)
        res = pipeline.analyze_mask(mask, **params)
        boxes = [a["bbox"] for a in by_img[iid]]
        n_les.append(len(res.lesions))
        if res.has_stenosis:
            detected += 1
            if any(in_any_box((l.row, l.col), boxes) for l in res.lesions):
                hit += 1
        if (k + 1) % 25 == 0:
            print(f"  ...{k+1}/{len(ids)}")

    N = len(ids)
    print(f"\n=== REAL RENTGEN BAHOLASH — stenosis/{split} ({N} rasm) ===")
    print(f"Sensitivity (stenoz bor deb topildi): {detected/N*100:5.1f}%  "
          f"({detected}/{N})")
    print(f"Lokalizatsiya hit (GT quti ichida):   {hit/N*100:5.1f}%  "
          f"({hit}/{N})")
    if detected:
        print(f"Topilganlar ichida GT'ga tushgani:    {hit/detected*100:5.1f}%")
    print(f"O'rtacha lezyon/rasm:                 {np.mean(n_les):.1f}")
    return dict(sensitivity=detected/N, hit=hit/N, mean_lesions=float(np.mean(n_les)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--dl", action="store_true", help="U-Net segmentatsiya")
    a = ap.parse_args()
    run(split=a.split, n=a.n, use_dl=a.dl)
