"""U-Net tomir segmentatsiyasini syntax (ekspert maska) to'plamida o'qitish.

Rasm -> tomir maskasi (stenosis kategoriyasi chiqarilgan). 256x256.
Loss = BCE + soft Dice. Eng yaxshi val Dice bo'yicha saqlanadi.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import dataio
from unet import UNet

ROOT = Path(__file__).parent.parent
SIZE = 256
torch.set_num_threads(10)


def load_pair(img_dir, im, by_img, cats):
    photo = Image.open(img_dir / im["file_name"]).convert("L").resize(
        (SIZE, SIZE), Image.BILINEAR)
    names = {n for n in cats.values() if n != "stenosis"}
    m = dataio.rasterize_mask(by_img[im["id"]], im["width"], im["height"],
                              cat_names=names, cats=cats)
    m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(
        (SIZE, SIZE), Image.NEAREST)) > 127
    x = np.asarray(photo, np.float32) / 255.0
    return x, m.astype(np.float32)


class VesselDS(Dataset):
    def __init__(self, split, augment=False):
        images, by_img, cats, img_dir = dataio.load_split(ROOT / "dataset",
                                                          "syntax", split)
        self.items = []
        for iid in [i for i in images if by_img[i]]:
            self.items.append(load_pair(img_dir, images[iid], by_img, cats))
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, y = self.items[i]
        if self.augment:
            if np.random.rand() < 0.5:
                x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
            if np.random.rand() < 0.5:
                x, y = x[::-1, :].copy(), y[::-1, :].copy()
            k = np.random.randint(4)
            if k:
                x, y = np.rot90(x, k).copy(), np.rot90(y, k).copy()
        return torch.from_numpy(x[None]), torch.from_numpy(y[None])


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum((2, 3)) + eps
    den = p.sum((2, 3)) + target.sum((2, 3)) + eps
    return (1 - num / den).mean()


@torch.no_grad()
def val_dice(model, loader):
    model.eval()
    tot, n = 0.0, 0
    for x, y in loader:
        p = (torch.sigmoid(model(x)) > 0.5).float()
        num = 2 * (p * y).sum((2, 3))
        den = p.sum((2, 3)) + y.sum((2, 3)) + 1e-6
        tot += (num / den).sum().item()
        n += x.size(0)
    return tot / n


def main(epochs=16, bs=8, lr=1e-3):
    print("ma'lumot yuklanmoqda...")
    tr = VesselDS("train", augment=True)
    va = VesselDS("val", augment=False)
    print(f"train={len(tr)} val={len(va)}")
    trl = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=0)
    val = DataLoader(va, batch_size=bs, shuffle=False, num_workers=0)

    model = UNet(base=24)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    bce = nn.BCEWithLogitsLoss()

    (ROOT / "models").mkdir(exist_ok=True)
    best = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        run = 0.0
        for x, y in trl:
            opt.zero_grad()
            out = model(x)
            loss = bce(out, y) + dice_loss(out, y)
            loss.backward()
            opt.step()
            run += loss.item() * x.size(0)
        sched.step()
        d = val_dice(model, val)
        print(f"epoch {ep:2d}/{epochs}  loss={run/len(tr):.4f}  "
              f"val_dice={d:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        if d > best:
            best = d
            torch.save({"state": model.state_dict(), "base": 24, "size": SIZE,
                        "val_dice": d}, ROOT / "models" / "unet_vessel.pt")
            print(f"  -> saqlandi (eng yaxshi val_dice={d:.4f})", flush=True)
    print(f"\nYAKUN: eng yaxshi val Dice = {best:.4f}")


if __name__ == "__main__":
    main()
