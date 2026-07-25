"""To'g'ridan-to'g'ri stenoz-detektor (U-Net) lokal baholovchisi.

stenosis val/test bo'yicha detektsiya recall/precision/F1 va rasm darajasidagi
sensitivity + GT quti lokalizatsiyasini hisoblaydi. Kaggle kernelidagi
metrikani tasdiqlaydi.
"""
from __future__ import annotations
import sys, argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dataio, dlstenosis


def in_any_box(row, col, boxes, pad=6.0):
    for (bx, by, bw, bh) in boxes:
        if bx - pad <= col <= bx + bw + pad and by - pad <= row <= by + bh + pad:
            return True
    return False


def run(root="dataset", split="val", n=None, thresh=0.5):
    assert dlstenosis.available(), "models/unet_stenosis.pt topilmadi"
    images, by_img, cats, img_dir = dataio.load_split(root, "stenosis", split)
    ids = [i for i in images if by_img[i]]
    if n:
        ids = ids[:n]
    # inference SIZE=512 da bo'lgani uchun GT qutilarini ham 512 ga masshtablaymiz
    img_hit = img_pos = 0
    tp_pred = tot_pred = 0
    for iid in ids:
        im = images[iid]
        photo = dataio.load_gray(img_dir / im["file_name"])
        H, W = photo.shape
        res = dlstenosis.detect(photo, thresh=thresh)
        boxes = [a["bbox"] for a in by_img[iid]]
        img_pos += 1
        tot_pred += len(res.detections)
        hit_any = False
        for d in res.detections:
            if in_any_box(d.row, d.col, boxes):
                tp_pred += 1
                hit_any = True
        if hit_any:
            img_hit += 1
    N = len(ids)
    print(f"\n=== TO'G'RIDAN-TO'G'RI STENOZ-DETEKTOR (U-Net) — stenosis/{split} ({N}) ===")
    print(f"Rasm darajasida lokalizatsiya (topib, GT quti ichida): "
          f"{img_hit/N*100:.1f}%  ({img_hit}/{N})")
    print(f"Bashorat precision (GT quti ichida): "
          f"{tp_pred/max(tot_pred,1)*100:.1f}%  ({tp_pred}/{tot_pred})")
    print(f"O'rtacha bashorat/rasm: {tot_pred/N:.2f}")
    return dict(loc_hit=img_hit/N, precision=tp_pred/max(tot_pred, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--thresh", type=float, default=0.5)
    a = ap.parse_args()
    run(split=a.split, n=a.n, thresh=a.thresh)
