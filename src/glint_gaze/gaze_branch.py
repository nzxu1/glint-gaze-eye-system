"""
Gaze Branch — Temporal (Motion) Analysis
=========================================
Uses MediaPipe Face Mesh to stream iris landmark coordinates, then feeds
a 150-frame sequence into an LSTM to detect strabismus.

Strabismus signals analysed
---------------------------
• Inter-ocular misalignment (horizontal/vertical tropia)
• Asynchronous saccades (one eye lags behind the other)
• Gaze conjugacy breakdown over time
• Fixation drift asymmetry
"""

from __future__ import annotations
import collections
import numpy as np
from pathlib import Path

try:
    import mediapipe as mp
    _MP_AVAILABLE = True
except ImportError:
    _MP_AVAILABLE = False
    print("[GazeBranch] mediapipe not found — install it for full functionality.")

try:
    import tensorflow as tf                # noqa: F401
    from tensorflow import keras
    _TF_AVAILABLE = True
except ImportError:
    _TF_AVAILABLE = False

from . import config

# ─── LSTM Model ────────────────────────────────────────────────────────────

def build_gaze_lstm(
    seq_len  : int = config.GAZE_BUFFER_SIZE,
    n_features: int = 6,   # see GazeFrame below
) -> "keras.Model":
    """
    Bidirectional LSTM that classifies a sequence of gaze features into:
        [strabismus_score]  ∈ [0, 1]

    Input feature vector per frame (n_features = 6)
    ------------------------------------------------
    0  lx   left  iris x  (normalised 0–1)
    1  ly   left  iris y
    2  rx   right iris x
    3  ry   right iris y
    4  Δx   horizontal vergence   (rx − lx)
    5  Δy   vertical   vergence   (ry − ly)
    """
    if not _TF_AVAILABLE:
        raise RuntimeError("TensorFlow is required for the LSTM gaze branch.")

    from tensorflow.keras import layers, models

    inp = layers.Input(shape=(seq_len, n_features))

    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True)
    )(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(
        layers.LSTM(32)
    )(x)
    x = layers.Dense(16, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation="sigmoid", name="strabismus_score")(x)

    return models.Model(inp, out, name="GazeLSTM")


# ─── Heuristic strabismus scorer ───────────────────────────────────────────

class _HeuristicStrabismusScorer:
    """
    Stateless scorer that operates on the buffered gaze sequence when
    no trained LSTM weights are available.

    Key metrics
    -----------
    mean_vergence_h   : mean horizontal misalignment (≠ 0 → esotropia / exotropia)
    vergence_std      : variance in alignment (nystagmus / intermittent strabismus)
    conjugacy_corr    : Pearson r of left-x vs right-x movement (should be ~1)
    vertical_bias     : persistent vertical misalignment (hyper/hypotropia)
    """

    def score(self, seq: np.ndarray) -> dict:
        """
        Parameters
        ----------
        seq : np.ndarray, shape (T, 6)
            Sequence of gaze feature frames.

        Returns
        -------
        dict with strabismus_score and sub-metrics.
        """
        if len(seq) < config.GAZE_MIN_FRAMES:
            return dict(strabismus_score=0.0, method="heuristic", ready=False)

        lx, ly, rx, ry = seq[:, 0], seq[:, 1], seq[:, 2], seq[:, 3]
        dx, dy         = seq[:, 4], seq[:, 5]

        # 1. Mean horizontal vergence (ideally ≈ 0 for orthophoria)
        mean_verg_h = abs(float(np.mean(dx)))

        # 2. Vergence std (instability = intermittent strabismus)
        verg_std = float(np.std(dx))

        # 3. Conjugacy: left and right horizontal movements should be correlated
        if np.std(lx) > 1e-5 and np.std(rx) > 1e-5:
            conjugacy_corr = float(np.corrcoef(lx, rx)[0, 1])
        else:
            conjugacy_corr = 1.0
        conjugacy_loss = max(0.0, 1.0 - conjugacy_corr)

        # 4. Vertical bias
        mean_verg_v = abs(float(np.mean(dy)))

        # Weighted combination
        score = (
            mean_verg_h   * 0.35 +
            verg_std      * 0.25 +
            conjugacy_loss* 0.30 +
            mean_verg_v   * 0.10
        )
        score = float(np.clip(score * 3.0, 0.0, 1.0))   # scale into [0,1]

        return dict(
            strabismus_score   = score,
            mean_vergence_h    = mean_verg_h,
            vergence_stability = verg_std,
            conjugacy_loss     = conjugacy_loss,
            mean_vergence_v    = mean_verg_v,
            method             = "heuristic",
            ready              = True,
        )


# ─── MediaPipe iris extractor ──────────────────────────────────────────────

# Iris indices (only available when face model includes refined iris landmarks)
_LEFT_IRIS   = [468, 469, 470, 471, 472]
_RIGHT_IRIS  = [473, 474, 475, 476, 477]
# Reliable eye-corner fallbacks (always present in all 478-pt face mesh)
_LEFT_EYE_CORNERS  = [33, 133, 160, 144, 158, 153]   # inner/outer left eye
_RIGHT_EYE_CORNERS = [362, 263, 387, 373, 385, 380]  # inner/outer right eye

class _IrisTracker:
    """Wraps MediaPipe FaceLandmarker (Tasks API) to extract normalised iris centres."""

    def __init__(self):
        if not _MP_AVAILABLE:
            self._detector = None
            return

        import urllib.request
        from pathlib import Path
        model_path = Path("face_landmarker.task")
        if not model_path.exists():
            print("[GazeBranch] Downloading face_landmarker.task model...")
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            urllib.request.urlretrieve(url, str(model_path))
            print("[GazeBranch] Download complete.")

        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._detector = vision.FaceLandmarker.create_from_options(options)

    def extract(self, frame_rgb: np.ndarray) -> tuple:
        """
        Returns (left_iris_xy, right_iris_xy) each normalised to [0,1],
        or (None, None) if no face is found.
        Uses iris-specific landmarks when available, falls back to eye corners.
        """
        if self._detector is None:
            return None, None

        try:
            import mediapipe as mp
            # Ensure the array is uint8 contiguous (required by MediaPipe)
            frame_uint8 = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_uint8)
            results = self._detector.detect(mp_image)

            if not results.face_landmarks:
                return None, None

            lm = results.face_landmarks[0]
            total = len(lm)

            def _mean_xy(indices):
                valid = [i for i in indices if i < total]
                if not valid:
                    return None
                pts = np.array([[lm[i].x, lm[i].y] for i in valid])
                return tuple(pts.mean(axis=0))

            # Try iris-specific indices first, fall back to eye corners
            left_xy = _mean_xy(_LEFT_IRIS) or _mean_xy(_LEFT_EYE_CORNERS)
            right_xy = _mean_xy(_RIGHT_IRIS) or _mean_xy(_RIGHT_EYE_CORNERS)
            return left_xy, right_xy

        except Exception:
            return None, None

    def close(self):
        if self._detector:
            self._detector.close()
            self._detector = None



# ─── Public API ────────────────────────────────────────────────────────────

class GazeBranch:
    """
    Stateful gaze-branch processor.

    Call `process_frame(frame_rgb)` for every webcam frame.
    Call `score()` to get the current strabismus assessment.

    Parameters
    ----------
    model_path : str | Path | None
        Path to a saved .keras LSTM. Falls back to heuristics if absent.
    """

    def __init__(self, model_path: str | Path | None = None):
        self._tracker  = _IrisTracker()
        self._buffer   = collections.deque(maxlen=config.GAZE_BUFFER_SIZE)
        self._model    = None
        self._using_lstm = False

        if model_path and Path(model_path).exists() and _TF_AVAILABLE:
            try:
                from tensorflow import keras
                self._model = keras.models.load_model(str(model_path))
                self._using_lstm = True
                print(f"[GazeBranch] LSTM loaded from {model_path}")
            except Exception as exc:
                print(f"[GazeBranch] LSTM load failed ({exc}), using heuristics.")
        else:
            print("[GazeBranch] No LSTM weights found — using heuristic analyser.")

        self._heuristic = _HeuristicStrabismusScorer()
        self._last_left  = None
        self._last_right = None

    # ------------------------------------------------------------------
    def process_frame(self, frame_rgb: np.ndarray) -> bool:
        """
        Extract iris positions and append to the rolling buffer.

        Returns True if iris landmarks were detected.
        """
        left_xy, right_xy = self._tracker.extract(frame_rgb)
        if left_xy is None:
            return False

        self._last_left  = left_xy
        self._last_right = right_xy

        lx, ly = left_xy
        rx, ry = right_xy
        dx = rx - lx
        dy = ry - ly

        self._buffer.append([lx, ly, rx, ry, dx, dy])
        return True

    # ------------------------------------------------------------------
    def score(self) -> dict:
        """
        Compute strabismus risk from the current buffer.
        """
        seq = np.array(self._buffer, dtype="float32")

        if self._using_lstm and len(seq) == config.GAZE_BUFFER_SIZE:
            padded = seq[np.newaxis]   # (1, T, 6)
            pred   = self._model.predict(padded, verbose=0)[0, 0]
            return dict(
                strabismus_score = float(pred),
                method           = "lstm",
                ready            = True,
            )

        return self._heuristic.score(seq)

    # ------------------------------------------------------------------
    @property
    def buffer_fill(self) -> float:
        """Fraction of the rolling buffer that has been filled (0–1)."""
        return len(self._buffer) / config.GAZE_BUFFER_SIZE

    @property
    def last_iris_positions(self) -> tuple:
        return self._last_left, self._last_right

    @property
    def mode(self) -> str:
        return "LSTM" if self._using_lstm else "Heuristic"

    def close(self):
        self._tracker.close()
