"""To'g'ridan-to'g'ri stenoz aniqlash (o'qitilgan U-Net heatmap).

Tomir segmentatsiyasidan farqli: model bevosita stenoz o'chog'ini
bashorat qiladi. Chiqish: topilgan o'choqlar (markaz + ishonch) + bor/yo'q.
torch/model bo'lmasa available()=False.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).parent.parent
MODEL_PATH = ROOT / "models" / "unet_stenosis.pt"


@dataclass
class Detection:
    row: float
    col: float
    confidence: float
    area: int


@dataclass
class StenosisResult:
    has_stenosis: bool
    detections: list[Detection] = field(default_factory=list)
    prob: np.ndarray | None = None

    @property
    def max_conf(self) -> float:
        return max((d.confidence for d in self.detections), default=0.0)

    def label(self) -> str:
        return "stenoz bor" if self.has_stenosis else "stenoz yo'q"


def available() -> bool:
    if not MODEL_PATH.exists():
        return False
    try:
        import torch  # noqa
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _load():
    import torch
    from unet import UNet
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    model = UNet(base=ckpt.get("base", 32))
    model.load_state_dict(ckpt["state"])
    model.eval()
    torch.set_num_threads(10)
    return model, ckpt.get("val_f1")


def val_f1():
    return _load()[1] if available() else None


def detect(img: np.ndarray, thresh: float = 0.5, min_area: int = 40) -> StenosisResult:
    import torch
    model, _ = _load()
    g = img.astype(np.float32)
    g = (g - g.min()) / (np.ptp(g) + 1e-6)
    H, W = g.shape
    ph, pw = (-H) % 16, (-W) % 16
    gp = np.pad(g, ((0, ph), (0, pw)), mode="reflect")
    with torch.no_grad():
        prob = torch.sigmoid(model(torch.from_numpy(gp[None, None])))[0, 0].numpy()
    prob = prob[:H, :W]

    mask = prob > thresh
    lbl, n = ndi.label(mask)
    dets = []
    for i in range(1, n + 1):
        ys, xs = np.where(lbl == i)
        if len(ys) < min_area:
            continue
        conf = float(prob[ys, xs].max())
        dets.append(Detection(row=float(ys.mean()), col=float(xs.mean()),
                              confidence=conf, area=int(len(ys))))
    dets.sort(key=lambda d: -d.confidence)
    return StenosisResult(has_stenosis=len(dets) > 0, detections=dets, prob=prob)
