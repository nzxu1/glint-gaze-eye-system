# Glint & Gaze System

Real-time dual-pathway AI pipeline for eye health screening via webcam.

```
Webcam ──▶ Pre-process
            ├─▶ Glint Branch  (CNN / heuristic)  → Cataract · Uveitis
            └─▶ Gaze  Branch  (LSTM / heuristic) → Strabismus
                        └──────────────┬──────────────────┘
                                 FusionEngine
                                       │
                               Live HUD Report
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run with your webcam
python main.py

# 3. No webcam? Try the synthetic demo
python main.py --demo
```

---

## File Structure

```
glint_gaze_system/
├── main.py          # Entry point — runs the full live pipeline
├── config.py        # Tunable constants (camera index, thresholds, weights)
├── glint_branch.py  # Spatial analysis: Cataract & Uveitis
├── gaze_branch.py   # Temporal analysis: Strabismus via MediaPipe + LSTM
├── fusion.py        # Score fusion + EMA smoothing + risk labels
├── report.py        # OpenCV HUD renderer
├── train.py         # Model training (synthetic or real data)
└── requirements.txt
```

---

## Branch Details

### Glint Branch (Appearance / Spatial)
- **Technique**: Convolutional Neural Network (CNN)
- **Input**: Single 64×64 eye-ROI frame
- **Detects**: Cataracts (pupil darkness, glint scatter, opacity) · Uveitis (limbal flush, iris texture)
- **Fallback**: Heuristic feature extractor (OpenCV) — runs without trained weights

### Gaze Branch (Motion / Temporal)
- **Technique**: MediaPipe Face Mesh → Bidirectional LSTM
- **Input**: 150-frame rolling buffer of iris coordinates (lx, ly, rx, ry, Δx, Δy)
- **Detects**: Strabismus (misalignment, conjugacy breakdown, vergence instability)
- **Fallback**: Heuristic statistical analyser — runs without trained weights

### Fusion
- Weighted combination: Glint 55% · Gaze 45%
- Exponential moving average smoothing (α = 0.15)
- Risk levels: LOW · MODERATE · HIGH · CRITICAL
- Clinical recommendation per condition

---

## Training Your Own Models

```bash
# Synthetic data (great for prototyping)
python train.py --branch both --synth --epochs 40 --out models/

# Real labelled data
python train.py --branch glint --data data/ --epochs 60 --out models/
python train.py --branch gaze  --data data/ --epochs 60 --out models/
```

### Real Data Format

**Glint dataset** (`data/glint/`):
- `images/` — eye-ROI PNG files (any resolution, resized to 64×64)
- `labels.csv` — columns: `filename`, `cataract` (0–1), `uveitis` (0–1)

**Gaze dataset** (`data/gaze/`):
- `sequences/` — `.npy` files of shape `(150, 6)` per recording
- `labels.csv` — columns: `filename`, `strabismus` (0–1)

Once trained, place the `.keras` files in `models/` and they will be
auto-loaded at startup.

---

## Runtime Controls

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `S` | Save snapshot PNG |

## CLI Options

```
python main.py --camera 0          # webcam device index
               --width 1280        # capture resolution
               --height 720
               --demo              # synthetic demo mode
               --glint-model path  # override CNN weights path
               --gaze-model path   # override LSTM weights path
```

---

## Configuration (`config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `GAZE_BUFFER_SIZE` | 150 | Frames fed to LSTM |
| `WEIGHT_GLINT` | 0.55 | Glint branch fusion weight |
| `WEIGHT_GAZE` | 0.45 | Gaze branch fusion weight |
| `RISK_LOW` | 0.30 | Score threshold for LOW risk |
| `RISK_MODERATE` | 0.55 | Score threshold for MODERATE |
| `RISK_HIGH` | 0.75 | Score threshold for HIGH |
| `SMOOTHING_ALPHA` | 0.15 | EMA smoothing factor |
| `REPORT_UPDATE_EVERY` | 45 | Frames between glint updates |

---

## Disclaimer

This system is a **screening aid only** and does not constitute medical advice.
All results should be interpreted by a qualified ophthalmologist or optometrist.
