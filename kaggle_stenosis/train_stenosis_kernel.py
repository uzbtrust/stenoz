"""
Kaggle GPU kerneli — STENOZNI TO'G'RIDAN-TO'G'RI aniqlash (ARCADE stenosis).

Tomir segmentatsiyasidan farqli: model to'g'ridan-to'g'ri stenoz o'chog'ini
(heatmap sifatida) bashorat qiladi. Bu client maqsadiga ("stenoz bor/yo'q
va qayerda") to'g'ridan mos keladi.

Target = stenoz poligonlari maskasi (biroz kengaytirilgan).
Baholash = detektsiya recall/precision/F1 (bog'langan komponentlar mos kelishi).
Chiqish: /kaggle/working/unet_stenosis.pt + metrics_stenosis.json
"""
import os, json, time, glob
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy import ndimage as ndi

SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("DEVICE:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "", flush=True)


def find_split(split):
    cands = sorted(glob.glob(f"/kaggle/input/**/stenosis/{split}/annotations/*.json", recursive=True))
    if not cands:
        raise FileNotFoundError(f"stenosis/{split} topilmadi: {glob.glob('/kaggle/input/**/stenosis', recursive=True)}")
    ann = cands[0]
    return ann, os.path.join(os.path.dirname(os.path.dirname(ann)), "images")


def cblock(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base=32):
        super().__init__(); b = base
        self.e1, self.e2, self.e3, self.e4 = cblock(1, b), cblock(b, b*2), cblock(b*2, b*4), cblock(b*4, b*8)
        self.pool = nn.MaxPool2d(2); self.bott = cblock(b*8, b*16)
        self.u4, self.d4 = nn.ConvTranspose2d(b*16, b*8, 2, 2), cblock(b*16, b*8)
        self.u3, self.d3 = nn.ConvTranspose2d(b*8, b*4, 2, 2), cblock(b*8, b*4)
        self.u2, self.d2 = nn.ConvTranspose2d(b*4, b*2, 2, 2), cblock(b*4, b*2)
        self.u1, self.d1 = nn.ConvTranspose2d(b*2, b, 2, 2), cblock(b*2, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        bo = self.bott(self.pool(e4))
        d = self.d4(torch.cat([self.u4(bo), e4], 1)); d = self.d3(torch.cat([self.u3(d), e3], 1))
        d = self.d2(torch.cat([self.u2(d), e2], 1)); d = self.d1(torch.cat([self.u1(d), e1], 1))
        return self.out(d)


def stenosis_mask(anns, W, H, cats):
    m = Image.new("L", (W, H), 0); d = ImageDraw.Draw(m)
    for a in anns:
        if cats[a["category_id"]] != "stenosis":
            continue
        for seg in a["segmentation"]:
            if len(seg) >= 6:
                d.polygon([(seg[i], seg[i+1]) for i in range(0, len(seg), 2)], fill=1)
    return np.array(m, bool)


class Stenosis(Dataset):
    def __init__(self, split, augment=False):
        ann_path, img_dir = find_split(split)
        ann = json.load(open(ann_path)); cats = {c["id"]: c["name"] for c in ann["categories"]}
        by = {}
        for a in ann["annotations"]:
            by.setdefault(a["image_id"], []).append(a)
        self.items = []
        for im in ann["images"]:
            p = os.path.join(img_dir, im["file_name"])
            x = np.asarray(Image.open(p).convert("L").resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255.0
            m = stenosis_mask(by.get(im["id"], []), im["width"], im["height"], cats)
            m = np.array(Image.fromarray(m.astype(np.uint8)*255).resize((SIZE, SIZE), Image.NEAREST)) > 127
            m = ndi.binary_dilation(m, iterations=3)   # o'rganishni osonlashtirish uchun kengaytirish
            self.items.append((x, m.astype(np.float32)))
        self.augment = augment
        print(f"{split}: {len(self.items)} namuna", flush=True)

    def __len__(self): return len(self.items)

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
    return (1 - (2*(p*t).sum((2, 3))+eps)/(p.sum((2, 3))+t.sum((2, 3))+eps)).mean()


@torch.no_grad()
def detection_metrics(model, loader, thr=0.5, min_area=40):
    """Komponent darajasida recall/precision/F1 + rasm darajasida sensitivity."""
    model.eval()
    tp_gt = tot_gt = tp_pred = tot_pred = 0
    img_ok = img_pos = 0
    for x, y in loader:
        logits = model(x.to(DEVICE)); prob = torch.sigmoid(logits)[:, 0].cpu().numpy()
        gt = y[:, 0].numpy() > 0.5
        for pr, g in zip(prob, gt):
            pm = pr > thr
            pl, pn = ndi.label(pm); gl, gn = ndi.label(g)
            # kichik bashoratlarni tashlash
            comps = [i for i in range(1, pn+1) if (pl == i).sum() >= min_area]
            tot_pred += len(comps); tot_gt += gn
            has_gt = gn > 0
            img_pos += has_gt
            hit_any = False
            for i in comps:
                if (g[pl == i]).any():
                    tp_pred += 1; hit_any = True
            for j in range(1, gn+1):
                if pm[gl == j].any():
                    tp_gt += 1
            if has_gt and hit_any:
                img_ok += 1
    rec = tp_gt / max(tot_gt, 1); prec = tp_pred / max(tot_pred, 1)
    f1 = 2*rec*prec/max(rec+prec, 1e-6)
    img_sens = img_ok / max(img_pos, 1)
    return dict(recall=rec, precision=prec, f1=f1, image_sensitivity=img_sens,
                tot_gt=tot_gt, tot_pred=tot_pred)


def main(epochs=60, bs=8, lr=1.5e-3, base=32):
    tr = DataLoader(Stenosis("train", True), batch_size=bs, shuffle=True, num_workers=2, pin_memory=True)
    va = DataLoader(Stenosis("val", False), batch_size=bs, num_workers=2, pin_memory=True)
    te = DataLoader(Stenosis("test", False), batch_size=bs, num_workers=2, pin_memory=True)

    model = UNet(base).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=DEVICE))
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
        m = detection_metrics(model, va)
        print(f"epoch {ep:02d}/{epochs} loss={run/len(tr.dataset):.4f} "
              f"val_F1={m['f1']:.3f} rec={m['recall']:.3f} prec={m['precision']:.3f} "
              f"img_sens={m['image_sensitivity']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if m["f1"] > best:
            best = m["f1"]
            torch.save({"state": model.state_dict(), "base": base, "size": SIZE, "val_f1": m["f1"]},
                       "/kaggle/working/unet_stenosis.pt")
    tm = detection_metrics(model, te)
    json.dump({"best_val_f1": best, "test": tm, "size": SIZE, "base": base, "epochs": epochs},
              open("/kaggle/working/metrics_stenosis.json", "w"), indent=2, default=float)
    print(f"\nTAYYOR: best_val_F1={best:.3f} | TEST F1={tm['f1']:.3f} "
          f"recall={tm['recall']:.3f} precision={tm['precision']:.3f} "
          f"img_sens={tm['image_sensitivity']:.3f}", flush=True)


if __name__ == "__main__":
    main()
