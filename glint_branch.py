"""
Glint Branch — Spatial (Appearance) Analysis
=============================================
Analyses a single eye-region frame for:
  • Cataracts  — reduced pupil darkness, diffuse glint scatter
  • Uveitis    — irregular iris texture, limbal flush patterns

Pipeline
--------
1. Extract & normalise the eye ROI
2. Detect the pupil and primary glint via thresholding
3. Compute feature vector (brightness, scatter, clarity, asymmetry)
4. Score via CNN (or heuristic fallback when no weights are present)
"""

from __future__ import annotations
import cv2
import numpy as np
from pathlib import Path

try:
    import tensorflow as tf  # noqa: F401
    from tensorflow import keras
    _TF_AVAILABLE = True
except ImportError:
    _TF_AVAILABLE = False


# ─── CNN architecture ──────────────────────────────────────────────────────

def build_glint_cnn(input_shape: tuple = (64, 64, 3)) -> "keras.Model":
    """
    Lightweight MobileNet-style CNN trained to output two logits:
        [cataract_score, uveitis_score]

    Replace this with a pre-trained .keras file at GLINT_MODEL_PATH
    to use real weights.
    """
    if not _TF_AVAILABLE:
        raise RuntimeError("TensorFlow is required for the CNN branch.")

    from tensorflow.keras import layers, models

    inp = layers.Input(shape=input_shape)

    x = layers.Conv2D(16, 3, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.DepthwiseConv2D(3, padding="same", activation="relu")(x)
    x = layers.Conv2D(32, 1, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.DepthwiseConv2D(3, padding="same", activation="relu")(x)
    x = layers.Conv2D(64, 1, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(2, activation="sigmoid", name="glint_scores")(x)

    return models.Model(inp, out, name="GlintCNN")


# ─── Heuristic feature extractor (runs without CNN weights) ────────────────

def _extract_glint_features(eye_bgr: np.ndarray) -> dict:
    """
    Returns a dict of interpretable metrics from the eye ROI.

    Cataract indicators
    -------------------
    pupil_darkness   : healthy pupils are very dark; cataracts raise this
    glint_scatter    : cataracts diffuse the corneal light reflex
    pupil_contrast   : contrast between pupil and iris

    Uveitis indicators
    ------------------
    limbal_flush     : redness at corneal-scleral junction
    iris_irregularity: irregular iris texture / keratic precipitates
    """
    h, w = eye_bgr.shape[:2]
    gray  = cv2.cvtColor(eye_bgr, cv2.COLOR_BGR2GRAY)
    hsv   = cv2.cvtColor(eye_bgr, cv2.COLOR_BGR2HSV)

    # ── Pupil region (darkest central area) ────────────────────────────────
    _, pupil_mask = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    pupil_mask = cv2.erode(pupil_mask, None, iterations=2)
    pupil_pixels = gray[pupil_mask > 0]
    pupil_darkness = float(np.mean(pupil_pixels)) / 255.0 if len(pupil_pixels) else 0.5

    # ── Glint (specular highlight) analysis ────────────────────────────────
    _, glint_mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    glint_area   = float(np.sum(glint_mask > 0)) / (h * w)
    # Too many bright pixels → scattered glint → cataract signal
    glint_scatter = min(glint_area * 20.0, 1.0)

    # Glint shape regularity (single tight spot = healthy)
    contours, _ = cv2.findContours(glint_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area    = cv2.contourArea(largest)
        perim   = cv2.arcLength(largest, True) + 1e-6
        glint_circularity = 4 * np.pi * area / (perim ** 2)
        glint_irregularity = 1.0 - min(glint_circularity, 1.0)
    else:
        # No glint detected at all — this is ambiguous, not a strong cataract signal
        glint_irregularity = 0.0

    # ── Pupil–iris contrast ────────────────────────────────────────────────
    iris_mask  = cv2.inRange(gray, 50, 180)
    iris_mean  = float(np.mean(gray[iris_mask > 0])) / 255.0 if np.sum(iris_mask) else 0.5
    pupil_contrast = max(0.0, iris_mean - pupil_darkness)

    # ── Limbal flush (uveitis) — redness at edge ───────────────────────────
    # Sample a ring at ~85 % of the min-radius from centre
    cy, cx = h // 2, w // 2
    ring_r_outer = int(min(h, w) * 0.42)
    ring_r_inner = int(ring_r_outer * 0.82)
    ring_mask = np.zeros_like(gray)
    cv2.circle(ring_mask, (cx, cy), ring_r_outer, 255, -1)
    cv2.circle(ring_mask, (cx, cy), ring_r_inner,   0, -1)
    ring_pixels_r = eye_bgr[:, :, 2][ring_mask > 0].astype(float)
    ring_pixels_b = eye_bgr[:, :, 0][ring_mask > 0].astype(float)
    if len(ring_pixels_r):
        limbal_flush = float(np.mean(ring_pixels_r) - np.mean(ring_pixels_b)) / 255.0
        limbal_flush = max(0.0, limbal_flush)
    else:
        limbal_flush = 0.0

    # ── Iris texture irregularity ──────────────────────────────────────────
    iris_region = cv2.bitwise_and(gray, gray, mask=iris_mask)
    laplacian   = cv2.Laplacian(iris_region, cv2.CV_64F)
    iris_irregularity = float(np.var(laplacian)) / 1000.0
    iris_irregularity = min(iris_irregularity, 1.0)

    return dict(
        pupil_darkness    = pupil_darkness,
        glint_scatter     = glint_scatter,
        glint_irregularity= glint_irregularity,
        pupil_contrast    = pupil_contrast,
        limbal_flush      = limbal_flush,
        iris_irregularity = iris_irregularity,
    )


def _heuristic_score(feats: dict) -> tuple[float, float]:
    """
    Map features → (cataract_score, uveitis_score) ∈ [0, 1].
    Used when CNN weights are unavailable.

    Key changes vs original:
    - pupil_darkness is offset-corrected: even healthy pupils aren't pitch black
      in webcam light, so we subtract a 0.35 baseline before weighting.
    - glint_irregularity weight reduced; no-glint case no longer defaults to 0.5.
    - A final 0.5× correction keeps healthy eyes near LOW risk (< 0.30).
    """
    # Pupil darkness: subtract baseline ambient reflectance (healthy eye ~0.3–0.5
    # in webcam light). Only strong opacity above that counts.
    darkness_signal = max(0.0, feats["pupil_darkness"] - 0.35)

    cataract = (
        darkness_signal                  * 0.45 +
        feats["glint_scatter"]           * 0.35 +
        feats["glint_irregularity"]      * 0.10 +
        (1.0 - feats["pupil_contrast"])  * 0.10
    )
    # Apply a correction factor so heuristic doesn't over-report
    cataract = cataract * 0.65

    uveitis = (
        feats["limbal_flush"]       * 0.55 +
        feats["iris_irregularity"]  * 0.45
    )
    return float(np.clip(cataract, 0, 1)), float(np.clip(uveitis, 0, 1))


# ─── Public API ────────────────────────────────────────────────────────────

class GlintBranch:
    """
    Stateful wrapper for the spatial analysis branch.

    Parameters
    ----------
    model_path : str | Path | None
        Path to a saved .keras model. If None or the file is missing,
        falls back to the heuristic scorer.
    """

    def __init__(self, model_path: str | Path | None = None):
        self._model = None
        self._using_cnn = False

        if model_path and Path(model_path).exists() and _TF_AVAILABLE:
            try:
                from tensorflow import keras
                self._model = keras.models.load_model(str(model_path))
                self._using_cnn = True
                print(f"[GlintBranch] CNN loaded from {model_path}")
            except Exception as exc:
                print(f"[GlintBranch] CNN load failed ({exc}), using heuristics.")
        else:
            print("[GlintBranch] No CNN weights found — using heuristic analyser.")

    # ------------------------------------------------------------------
    def analyse(self, eye_bgr: np.ndarray) -> dict:
        """
        Analyse a single eye-ROI frame.

        Returns
        -------
        dict with keys:
            cataract_score  float  0–1
            uveitis_score   float  0–1
            features        dict   raw feature values
            method          str    'cnn' | 'heuristic'
        """
        if eye_bgr is None or eye_bgr.size == 0:
            return dict(cataract_score=0.0, uveitis_score=0.0,
                        features={}, method="none")

        # Resize to canonical 64×64
        roi = cv2.resize(eye_bgr, (64, 64))
        feats = _extract_glint_features(roi)

        if self._using_cnn:
            inp   = roi[None].astype("float32") / 255.0
            preds = self._model.predict(inp, verbose=0)[0]
            cat_score, uv_score = float(preds[0]), float(preds[1])
            method = "cnn"
        else:
            cat_score, uv_score = _heuristic_score(feats)
            method = "heuristic"

        return dict(
            cataract_score = cat_score,
            uveitis_score  = uv_score,
            features       = feats,
            method         = method,
        )

    @property
    def mode(self) -> str:
        return "CNN" if self._using_cnn else "Heuristic"
