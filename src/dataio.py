"""ARCADE (COCO formatidagi) ma'lumotni yuklash yordamchilari."""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def load_split(root: str | Path, task: str, split: str):
    """task: 'syntax' | 'stenosis'; split: 'train'|'val'|'test'.

    Qaytaradi: (images_by_id, anns_by_image, categories_by_id, img_dir)
    """
    root = Path(root)
    base = root / "data" / task / split
    ann = json.load(open(base / "annotations" / f"{split}.json"))
    images = {im["id"]: im for im in ann["images"]}
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    by_img = defaultdict(list)
    for a in ann["annotations"]:
        by_img[a["image_id"]].append(a)
    return images, by_img, cats, base / "images"


def rasterize_mask(anns, W: int, H: int, cat_names=None, cats=None) -> np.ndarray:
    """Poligon annotatsiyalarni bitta binary maskaga aylantiradi.

    cat_names berilsa, faqat shu kategoriyalar chizadi (masalan 'stenosis'ni
    chiqarib tashlash uchun).
    """
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for a in anns:
        if cat_names is not None and cats is not None:
            if cats[a["category_id"]] not in cat_names:
                continue
        for seg in a["segmentation"]:
            if len(seg) < 6:
                continue
            pts = [(seg[i], seg[i + 1]) for i in range(0, len(seg), 2)]
            d.polygon(pts, fill=1)
    return np.array(m, dtype=bool)


def load_gray(path) -> np.ndarray:
    return np.array(Image.open(path).convert("L"))
