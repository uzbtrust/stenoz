"""
Kaggle GPU kerneli — tomir segmentatsiyasi U-Net (ARCADE syntax).

To'liq mustaqil: model + ma'lumot + o'qitish + baholash bir faylda.
Dataset: nikitamanaenkov/annotated-x-ray-angiography-dataset (ARCADE).
Chiqish: /kaggle/working/unet_vessel.pt + metrics.json

Mac'dagi kichik CPU o'qitishga nisbatan: 512 to'liq o'lcham, base=32,
kuchli augmentatsiya, ~60 epoch, GPU.
"""
import os, json, time, glob
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("DEVICE:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "", flush=True)


def find_split(split):
    """syntax/{split} annotatsiya + rasm papkasini glob bilan topadi
    (prefiks 'data/' yoki 'arcade/' — farqi yo'q)."""
    cands = sorted(glob.glob(f"/kaggle/input/**/syntax/{split}/annotations/*.json",
                             recursive=True))
    if not cands:
        avail = glob.glob("/kaggle/input/**/syntax", recursive=True)
        raise FileNotFoundError(f"syntax/{split} topilmadi. Mavjud syntax: {avail}")
    ann = cands[0]
    img_dir = os.path.join(os.path.dirname(os.path.dirname(ann)), "images")
    return ann, img_dir


# ----------------------------- model -----------------------------
def cblock(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        b = base
        self.e1, self.e2, self.e3, self.e4 = cblock(1, b), cblock(b, b*2), cblock(b*2, b*4), cblock(b*4, b*8)
        self.pool = nn.MaxPool2d(2)
        self.bott = cblock(b*8, b*16)
        self.u4, self.d4 = nn.ConvTranspose2d(b*16, b*8, 2, 2), cblock(b*16, b*8)
        self.u3, self.d3 = nn.ConvTranspose2d(b*8, b*4, 2, 2), cblock(b*8, b*4)
        self.u2, self.d2 = nn.ConvTranspose2d(b*4, b*2, 2, 2), cblock(b*4, b*2)
        self.u1, self.d1 = nn.ConvTranspose2d(b*2, b, 2, 2), cblock(b*2, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        bo = self.bott(self.pool(e4))
        d = self.d4(torch.cat([self.u4(bo), e4], 1))
        d = self.d3(torch.cat([self.u3(d), e3], 1))
        d = self.d2(torch.cat([self.u2(d), e2], 1))
        d = self.d1(torch.cat([self.u1(d), e1], 1))
        return self.out(d)


# ----------------------------- data ------------------------------
def rasterize(anns, W, H, cats):
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for a in anns:
        if cats[a["category_id"]] == "stenosis":
            continue
        for seg in a["segmentation"]:
            if len(seg) >= 6:
                d.polygon([(seg[i], seg[i+1]) for i in range(0, len(seg), 2)], fill=1)
    return np.array(m, bool)


class Vessels(Dataset):
    def __init__(self, split, augment=False):
        ann_path, img_dir = find_split(split)
        ann = json.load(open(ann_path))
        cats = {c["id"]: c["name"] for c in ann["categories"]}
        by = {}
        for a in ann["annotations"]:
            by.setdefault(a["image_id"], []).append(a)
        self.items = []
        for im in ann["images"]:
            if im["id"] not in by:
                continue
            p = os.path.join(img_dir, im["file_name"])
            x = np.asarray(Image.open(p).convert("L").resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255.0
            m = rasterize(by[im["id"]], im["width"], im["height"], cats)
            m = np.array(Image.fromarray(m.astype(np.uint8)*255).resize((SIZE, SIZE), Image.NEAREST)) > 127
            self.items.append((x, m.astype(np.float32)))
        self.augment = augment
        print(f"{split}: {len(self.items)} namuna", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, y = self.items[i]
        if self.augment:
            if np.random.rand() < 0.5: x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
            if np.random.rand() < 0.5: x, y = x[::-1].copy(), y[::-1].copy()
            k = np.random.randint(4)
            if k: x, y = np.rot90(x, k).copy(), np.rot90(y, k).copy()
            if np.random.rand() < 0.5:
                g = np.random.uniform(0.8, 1.2); x = np.clip(x*g, 0, 1)
        return torch.from_numpy(x[None]), torch.from_numpy(y[None])


def dice_loss(logits, t, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2*(p*t).sum((2, 3)) + eps
    den = p.sum((2, 3)) + t.sum((2, 3)) + eps
    return (1 - num/den).mean()


@torch.no_grad()
def eval_dice(model, loader):
    model.eval(); tot = n = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        p = (torch.sigmoid(model(x)) > 0.5).float()
        num = 2*(p*y).sum((2, 3)); den = p.sum((2, 3)) + y.sum((2, 3)) + 1e-6
        tot += (num/den).sum().item(); n += x.size(0)
    return tot/n


def main(epochs=60, bs=8, lr=1.5e-3, base=32):
    tr = DataLoader(Vessels("train", True), batch_size=bs, shuffle=True, num_workers=2, pin_memory=True)
    va = DataLoader(Vessels("val", False), batch_size=bs, num_workers=2, pin_memory=True)
    te = DataLoader(Vessels("test", False), batch_size=bs, num_workers=2, pin_memory=True)

    model = UNet(base).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    bce = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")

    best = 0.0
    for ep in range(1, epochs+1):
        model.train(); t0 = time.time(); run = 0.0
        for x, y in tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=DEVICE == "cuda"):
                out = model(x); loss = bce(out, y) + dice_loss(out, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item()*x.size(0)
        sched.step()
        d = eval_dice(model, va)
        print(f"epoch {ep:02d}/{epochs} loss={run/len(tr.dataset):.4f} val_dice={d:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if d > best:
            best = d
            torch.save({"state": model.state_dict(), "base": base, "size": SIZE, "val_dice": d},
                       "/kaggle/working/unet_vessel.pt")
    test_d = eval_dice(model, te)
    json.dump({"best_val_dice": best, "test_dice": test_d, "size": SIZE, "base": base, "epochs": epochs},
              open("/kaggle/working/metrics.json", "w"), indent=2)
    print(f"\nTAYYOR: best_val_dice={best:.4f} test_dice={test_d:.4f}", flush=True)


if __name__ == "__main__":
    main()
