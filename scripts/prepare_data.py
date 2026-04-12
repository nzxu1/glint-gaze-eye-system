"""
prepare_data.py
===============
Downloads the kondwani/eye-disease-dataset from Kaggle via kagglehub,
processes all images into 64×64 eye ROIs, and saves them with float labels
into data/glint/ ready for train.py.

Usage
-----
    python prepare_data.py
"""

from __future__ import annotations
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

# ── Label mapping ────────────────────────────────────────────────────────────
# Maps each dataset class folder name to (cataract_score, uveitis_score).
# Scores are [0.0 – 1.0] floats.
LABEL_MAP: dict[str, tuple[float, float]] = {
    "Cataracts":    (1.0, 0.0),
    "Uveitis":      (0.0, 1.0),
    "Glaucoma":     (0.3, 0.5),
    "Bulging_Eyes": (0.1, 0.6),
    "Crossed_Eyes": (0.0, 0.0),   # strabismus — handled by GazeBranch
}

OUT_DIR    = Path("data/glint")
IMG_SIZE   = 64


def download_dataset() -> Path:
    try:
        import kagglehub
    except ImportError:
        raise RuntimeError("kagglehub not installed. Run: pip install kagglehub")

    print("[prepare] Downloading kondwani/eye-disease-dataset …")
    path = kagglehub.dataset_download("kondwani/eye-disease-dataset")
    print(f"[prepare] Downloaded to: {path}")
    return Path(path)


def find_class_folders(dataset_root: Path) -> dict[str, Path]:
    """
    Recursively find folders whose name matches our LABEL_MAP keys.
    The dataset may be nested inside subdirectories.
    """
    found: dict[str, Path] = {}
    for folder in dataset_root.rglob("*"):
        if folder.is_dir() and folder.name in LABEL_MAP:
            if folder.name not in found:
                found[folder.name] = folder
    return found


def process_images(class_folders: dict[str, Path]) -> None:
    out_img_dir = OUT_DIR / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    total = 0

    for class_name, folder in class_folders.items():
        cat_score, uv_score = LABEL_MAP[class_name]
        image_files = list(folder.glob("*.jpg")) + \
                      list(folder.glob("*.jpeg")) + \
                      list(folder.glob("*.png"))

        print(f"[prepare]  {class_name:15s} → {len(image_files)} images  "
              f"(cat={cat_score:.1f}, uv={uv_score:.1f})")

        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            # Resize to 64×64
            img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            # Save with a unique name
            out_name = f"{class_name}_{img_path.stem}.jpg"
            cv2.imwrite(str(out_img_dir / out_name), img_resized)

            rows.append({
                "filename":       out_name,
                "cataract":       cat_score,
                "uveitis":        uv_score,
                "source_class":   class_name,
            })
            total += 1

    # Write labels CSV
    csv_path = OUT_DIR / "labels.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "cataract",
                                               "uveitis", "source_class"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[prepare] Done! {total} images saved to {OUT_DIR}/images/")
    print(f"[prepare] Labels written → {csv_path}")
    print(f"\n[prepare] Class breakdown:")
    from collections import Counter
    counts = Counter(r["source_class"] for r in rows)
    for cls, cnt in counts.items():
        print(f"  {cls:15s}: {cnt} images")


if __name__ == "__main__":
    dataset_root = download_dataset()
    class_folders = find_class_folders(dataset_root)

    if not class_folders:
        print("[prepare] ERROR: Could not find class folders in downloaded dataset.")
        print(f"[prepare] Dataset root contents: {list(dataset_root.iterdir())}")
        raise SystemExit(1)

    print(f"\n[prepare] Found {len(class_folders)} class folders: {list(class_folders.keys())}")
    process_images(class_folders)
    print("\n[prepare] Now run:")
    print("  .\\venv\\Scripts\\python.exe train.py --branch glint --data data/glint --epochs 60 --out models")
