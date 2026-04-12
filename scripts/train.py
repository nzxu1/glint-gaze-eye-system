"""
Model Training Script
=====================
Trains both the GlintCNN and GazeLSTM models.

Usage
-----
    python train.py --branch glint --data data/glint/
    python train.py --branch gaze  --data data/gaze/
    python train.py --branch both  --data data/

Expected dataset layout
------------------------
data/
├── glint/
│   ├── images/               # eye-ROI PNGs (64×64 or larger)
│   └── labels.csv            # columns: filename, cataract, uveitis  (0–1 floats)
└── gaze/
    ├── sequences/            # .npy files of shape (150, 6) per sample
    └── labels.csv            # columns: filename, strabismus  (0–1 float)

For rapid prototyping you can also pass --synth to generate synthetic data.
"""

from __future__ import annotations
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import cv2

try:
    import tensorflow as tf
    from tensorflow import keras
    _TF = True
except ImportError:
    _TF = False
    print("[train.py] TensorFlow not found — cannot train.")


# ─── Synthetic data generators ─────────────────────────────────────────────

def _synth_glint_dataset(n: int = 2000):
    """
    Generates synthetic eye-ROI images and binary labels.
    Returns (X, y) where X.shape = (n, 64, 64, 3), y.shape = (n, 2).
    """
    rng = np.random.default_rng(1337)
    X, y = [], []
    for _ in range(n):
        img = np.zeros((64, 64, 3), np.uint8)

        # ── Iris ──────────────────────────────────────────────────────
        iris_col = (
            int(rng.integers(40, 120)),
            int(rng.integers(40, 100)),
            int(rng.integers(30,  80)),
        )
        cv2.circle(img, (32, 32), 24, iris_col, -1)

        # ── Pupil ─────────────────────────────────────────────────────
        cataract_level = float(rng.uniform(0, 1))
        pupil_grey     = int(cataract_level * 120)           # darker = healthier
        pupil_noise    = int(rng.uniform(0, cataract_level * 60))
        cv2.circle(img, (32, 32), 12,
                   (pupil_grey+pupil_noise,)*3, -1)

        # ── Glint (specular spot) ──────────────────────────────────────
        if cataract_level < 0.5:
            # Tight glint
            gx, gy = 32 + int(rng.normal(0,2)), 26 + int(rng.normal(0,2))
            cv2.circle(img, (gx, gy), 3, (255,255,255), -1)
        else:
            # Diffuse scatter
            for _ in range(int(cataract_level * 10)):
                gx = rng.integers(18, 46)
                gy = rng.integers(18, 46)
                cv2.circle(img, (int(gx), int(gy)), 1, (200,200,200), -1)

        # ── Limbal flush (uveitis) ────────────────────────────────────
        uveitis_level = float(rng.uniform(0, 1))
        flush_alpha   = int(uveitis_level * 160)
        overlay = img.copy()
        cv2.circle(overlay, (32, 32), 26, (0, 0, flush_alpha), 3)
        img = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)

        noise = rng.integers(0, 20, img.shape, dtype=np.uint8)
        img   = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)

        X.append(img.astype("float32") / 255.0)
        y.append([cataract_level, uveitis_level])

    return np.array(X), np.array(y, dtype="float32")


def _synth_gaze_dataset(n: int = 1500, seq_len: int = 150):
    """
    Generates synthetic gaze sequences and strabismus labels.
    Returns (X, y) where X.shape = (n, seq_len, 6), y.shape = (n, 1).
    """
    rng = np.random.default_rng(42)
    X, y = [], []
    for _ in range(n):
        strab = float(rng.uniform(0, 1))
        lx    = np.cumsum(rng.normal(0, 0.002, seq_len)) + 0.35
        ly    = np.cumsum(rng.normal(0, 0.001, seq_len)) + 0.50
        # Misalignment grows with strab score
        offset = strab * 0.04
        rx     = lx + offset + rng.normal(0, 0.001 + strab*0.003, seq_len)
        ry     = ly + rng.normal(0, 0.001 + strab*0.002, seq_len)
        dx     = rx - lx
        dy     = ry - ly
        seq    = np.stack([lx, ly, rx, ry, dx, dy], axis=1).astype("float32")
        X.append(seq)
        y.append([strab])
    return np.array(X), np.array(y, dtype="float32")


# ─── Training routines ─────────────────────────────────────────────────────

def _load_glint_real(data_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Load images and labels from data/glint/ created by prepare_data.py."""
    data_path  = Path(data_dir)
    csv_path   = data_path / "labels.csv"
    img_dir    = data_path / "images"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"labels.csv not found at {csv_path}. "
            "Run prepare_data.py first to build the dataset."
        )

    X, y = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = img_dir / row["filename"]
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.resize(img, (64, 64))
            X.append(img.astype("float32") / 255.0)
            y.append([float(row["cataract"]), float(row["uveitis"])])

    print(f"[GlintCNN] Loaded {len(X)} real images from {data_dir}")
    return np.array(X, dtype="float32"), np.array(y, dtype="float32")


def _augment_glint(X: np.ndarray, y: np.ndarray,
                   factor: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """
    Augment small dataset by factor × with:
    horizontal/vertical flips, brightness jitter, small rotations.
    """
    rng = np.random.default_rng(0)
    X_aug, y_aug = [X], [y]

    for _ in range(factor - 1):
        batch_imgs = []
        for img in X:
            aug = img.copy()
            # Random horizontal flip
            if rng.random() > 0.5:
                aug = aug[:, ::-1, :]
            # Random brightness jitter ±20 %
            brightness = rng.uniform(0.80, 1.20)
            aug = np.clip(aug * brightness, 0.0, 1.0).astype("float32")
            # Random small rotation (±15°)
            angle = rng.uniform(-15, 15)
            M = cv2.getRotationMatrix2D((32, 32), angle, 1.0)
            aug_u8 = (aug * 255).astype(np.uint8)
            aug_u8 = cv2.warpAffine(aug_u8, M, (64, 64),
                                    borderMode=cv2.BORDER_REFLECT)
            aug = aug_u8.astype("float32") / 255.0
            batch_imgs.append(aug)
        X_aug.append(np.array(batch_imgs, dtype="float32"))
        y_aug.append(y)

    X_out = np.concatenate(X_aug, axis=0)
    y_out = np.concatenate(y_aug, axis=0)

    # Shuffle
    idx = rng.permutation(len(X_out))
    return X_out[idx], y_out[idx]


def train_glint(data_dir: str | None, out_dir: str, epochs: int, synth: bool):
    from glint_branch import build_glint_cnn

    if synth or data_dir is None:
        print("[GlintCNN] Generating synthetic dataset …")
        X, y = _synth_glint_dataset(2000)
    else:
        X, y = _load_glint_real(data_dir)
        print(f"[GlintCNN] Augmenting {len(X)} → ", end="", flush=True)
        X, y = _augment_glint(X, y, factor=6)
        print(f"{len(X)} samples (6× augmentation)")

    model = build_glint_cnn()
    model.compile(
        optimizer = keras.optimizers.Adam(1e-3),
        loss      = "mse",
        metrics   = ["mae"],
    )
    model.summary()

    split = int(0.85 * len(X))
    callbacks = [
        keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4),
    ]
    model.fit(
        X[:split], y[:split],
        validation_data = (X[split:], y[split:]),
        epochs    = epochs,
        batch_size= 32,
        callbacks = callbacks,
        verbose   = 1,
    )

    out_path = Path(out_dir) / "glint_cnn.keras"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))
    print(f"[GlintCNN] Saved → {out_path}")



def train_gaze(data_dir: str | None, out_dir: str, epochs: int,
               synth: bool, seq_len: int = 150):
    from gaze_branch import build_gaze_lstm

    if synth or data_dir is None:
        print("[GazeLSTM] Generating synthetic dataset …")
        X, y = _synth_gaze_dataset(1500, seq_len)
    else:
        raise NotImplementedError("Real data loading: add your own CSV reader here.")

    model = build_gaze_lstm(seq_len=seq_len)
    model.compile(
        optimizer = keras.optimizers.Adam(1e-3),
        loss      = "mse",
        metrics   = ["mae"],
    )
    model.summary()

    split = int(0.85 * len(X))
    callbacks = [
        keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4),
    ]
    model.fit(
        X[:split], y[:split],
        validation_data = (X[split:], y[split:]),
        epochs    = epochs,
        batch_size= 16,
        callbacks = callbacks,
        verbose   = 1,
    )

    out_path = Path(out_dir) / "gaze_lstm.keras"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))
    print(f"[GazeLSTM] Saved → {out_path}")


# ─── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not _TF:
        print("TensorFlow is required for training. Install it first.")
        import sys; sys.exit(1)

    ap = argparse.ArgumentParser()
    ap.add_argument("--branch",  choices=["glint","gaze","both"], default="both")
    ap.add_argument("--data",    default=None, help="Path to labelled dataset root")
    ap.add_argument("--out",     default="models",  help="Output directory for .keras files")
    ap.add_argument("--epochs",  type=int, default=40)
    ap.add_argument("--synth",   action="store_true",
                    help="Use synthetic data (no --data dir required)")
    args = ap.parse_args()

    if args.branch in ("glint", "both"):
        train_glint(args.data, args.out, args.epochs, args.synth)
    if args.branch in ("gaze",  "both"):
        train_gaze (args.data, args.out, args.epochs, args.synth)
