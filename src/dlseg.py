"""O'qitilgan U-Net bilan tomir segmentatsiyasi (Frangi'ga muqobil).

torch ixtiyoriy import qilinadi — model yoki torch bo'lmasa, app Frangi'ga
qaytadi. Model to'liq-konvolyutsion, shuning uchun rasmni 16 ga karrali
o'lchamga to'ldirib, native aniqlikda ishlaydi.
"""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import numpy as np

ROOT = Path(__file__).parent.parent
MODEL_PATH = ROOT / "models" / "unet_vessel.pt"


def available() -> bool:
    if not MODEL_PATH.exists():
        return False
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _load():
    import torch
    from unet import UNet
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    model = UNet(base=ckpt.get("base", 24))
    model.load_state_dict(ckpt["state"])
    model.eval()
    torch.set_num_threads(10)
    return model, ckpt.get("val_dice", None)


def val_dice() -> float | None:
    return _load()[1] if available() else None


def segment_vessels_dl(img: np.ndarray, prob_thresh: float = 0.5):
    """Qaytaradi: (binary_mask, prob_map[0..1]). Frangi bilan bir xil interfeys."""
    import torch
    model, _ = _load()
    g = img.astype(np.float32)
    g = (g - g.min()) / (np.ptp(g) + 1e-6)
    H, W = g.shape
    # 16 ga karrali qilib to'ldirish
    ph, pw = (-H) % 16, (-W) % 16
    gp = np.pad(g, ((0, ph), (0, pw)), mode="reflect")
    with torch.no_grad():
        x = torch.from_numpy(gp[None, None])
        prob = torch.sigmoid(model(x))[0, 0].numpy()
    prob = prob[:H, :W]
    mask = prob > prob_thresh
    # eng katta bog'langan komponentlarni saqlab, mayda shovqinni olib tashlash
    from scipy import ndimage as ndi
    lbl, n = ndi.label(mask)
    if n:
        sizes = np.bincount(lbl.ravel())
        keep = sizes >= 60
        keep[0] = False
        mask = keep[lbl]
    return mask, prob
