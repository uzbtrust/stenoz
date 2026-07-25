"""O'qitilgan model vaznlarini Hugging Face Hub'dan models/ papkasiga yuklaydi.

Foydalanish:
    python scripts/download_models.py
"""
from __future__ import annotations
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "uzbtrust/stenoz-coronary-stenosis-unet"
FILES = ["unet_vessel.pt", "unet_stenosis.pt"]
ROOT = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models"


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    for name in FILES:
        dest = MODELS_DIR / name
        if dest.exists():
            print(f"allaqachon mavjud, o'tkazib yuborildi: {dest}")
            continue
        print(f"yuklanmoqda: {REPO_ID}/{name} ...")
        cached = hf_hub_download(repo_id=REPO_ID, filename=name)
        shutil.copyfile(cached, dest)
        print(f"saqlandi: {dest}")


if __name__ == "__main__":
    main()
