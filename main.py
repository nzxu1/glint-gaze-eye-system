"""
Glint & Gaze System — Main Entry Point
========================================
Runs the full dual-pathway eye-health screening pipeline on a live webcam.

Usage
-----
    python main.py [--camera 0] [--width 1280] [--height 720]
    python main.py --demo          # synthetic data demo (no webcam needed)

Pipeline
--------
  Webcam → pre-process
         ├─▶ GlintBranch  (CNN / heuristic)  ─────┐
         │                                         ├─▶ FusionEngine ──▶ Report
         └─▶ GazeBranch   (LSTM / heuristic)  ────┘

Press  Q  or  ESC  to quit.
Press  S  to save a snapshot of the current report.
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import config
from glint_branch import GlintBranch
from gaze_branch  import GazeBranch
from fusion       import FusionEngine
from report       import ReportRenderer


# ─── Eye-ROI extractor ─────────────────────────────────────────────────────

def _eye_roi(frame_bgr: np.ndarray, iris_xy: tuple | None) -> np.ndarray | None:
    """
    Crop a square region centred on the iris centre (normalised coords).
    Returns None if iris_xy is None.
    """
    if iris_xy is None:
        return None
    h, w = frame_bgr.shape[:2]
    cx = int(iris_xy[0] * w)
    cy = int(iris_xy[1] * h)
    r  = int(min(h, w) * 0.07)   # ~7 % of frame short-side
    x1 = max(cx - r, 0)
    y1 = max(cy - r, 0)
    x2 = min(cx + r, w)
    y2 = min(cy + r, h)
    roi = frame_bgr[y1:y2, x1:x2]
    return roi if roi.size > 0 else None


# ─── Demo mode (synthetic) ─────────────────────────────────────────────────

def _run_demo(renderer: ReportRenderer, fusion: FusionEngine):
    """Runs a synthetic demo that cycles through risk levels."""
    print("\n[DEMO] Running synthetic demo — press Q/ESC to quit.\n")
    rng = np.random.default_rng(42)
    t   = 0.0

    while True:
        t += 0.03
        frame = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), np.uint8)
        frame[:] = (25, 20, 30)

        # Synthetic scores (slow sine waves)
        cat_raw  = float(np.clip(0.35 + 0.30 * np.sin(t * 0.7), 0, 1))
        uv_raw   = float(np.clip(0.20 + 0.25 * np.sin(t * 0.4 + 1), 0, 1))
        str_raw  = float(np.clip(0.45 + 0.35 * np.sin(t * 0.5 + 2), 0, 1))

        glint_result = dict(cataract_score=cat_raw, uveitis_score=uv_raw,
                            method="demo")
        gaze_result  = dict(strabismus_score=str_raw, method="demo",
                            ready=True, vergence_stability=0.05,
                            buffer_fill=1.0)

        report = fusion.update(glint_result, gaze_result)
        report["gaze_buffer_pct"] = 100

        # Synthetic iris positions
        lx = 0.35 + 0.02 * np.sin(t * 3.0)
        ly = 0.50 + 0.01 * np.cos(t * 2.0)
        rx = 0.65 + 0.02 * np.sin(t * 3.0 + 0.1)
        ry = 0.50 + 0.01 * np.cos(t * 2.0)

        renderer.render(frame, report, (lx, ly), (rx, ry))

        # Label
        cv2.putText(frame, "DEMO MODE — No webcam",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (60, 160, 255), 2, cv2.LINE_AA)

        cv2.imshow("Glint & Gaze System", frame)
        key = cv2.waitKey(33) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break

    cv2.destroyAllWindows()


# ─── Live webcam mode ──────────────────────────────────────────────────────

def _run_live(
    camera_idx : int,
    width      : int,
    height     : int,
    glint_path : str | None,
    gaze_path  : str | None,
):
    # ── Initialise pipeline ──────────────────────────────────────────────
    glint    = GlintBranch(glint_path)
    gaze     = GazeBranch (gaze_path)
    fusion   = FusionEngine()
    renderer = ReportRenderer()

    # ── Open webcam ─────────────────────────────────────────────────────
    cap = cv2.VideoCapture(camera_idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {camera_idx}. "
              f"Try --demo for synthetic mode.")
        sys.exit(1)

    print(f"[INFO] Camera {camera_idx} opened. Press Q/ESC to quit, S to save.")
    print(f"[INFO] Glint branch: {glint.mode}")
    print(f"[INFO] Gaze  branch: {gaze.mode}")

    last_glint_result: dict = {}
    report            : dict = {}
    frame_n           : int  = 0
    fps_timer         : float = time.time()
    fps               : float = 0.0

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            print("[WARN] Frame grab failed — retrying.")
            time.sleep(0.05)
            continue

        frame_n += 1

        # Mirror for natural interaction
        frame = cv2.flip(raw_frame, 1)

        # Convert to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ── Gaze branch (every frame) ────────────────────────────────
        face_found = gaze.process_frame(frame_rgb)
        left_iris, right_iris = gaze.last_iris_positions

        # ── Glint branch (every Nth frame for performance) ───────────
        if frame_n % config.REPORT_UPDATE_EVERY == 0 or not last_glint_result:
            # Use whichever eye is detected first
            eye_roi = _eye_roi(frame, left_iris)
            if eye_roi is None:
                eye_roi = _eye_roi(frame, right_iris)
            if eye_roi is not None:
                last_glint_result = glint.analyse(eye_roi)
            else:
                last_glint_result = dict(cataract_score=0.0, uveitis_score=0.0,
                                         method="no_eye")

        # ── Gaze score ────────────────────────────────────────────────
        gaze_result = gaze.score()
        gaze_result["buffer_fill"] = gaze.buffer_fill

        # ── Fusion ────────────────────────────────────────────────────
        report = fusion.update(last_glint_result, gaze_result)

        # ── FPS ───────────────────────────────────────────────────────
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_timer, 1e-6))
        fps_timer = now

        # ── Render ────────────────────────────────────────────────────
        renderer.render(frame, report, left_iris, right_iris)

        # FPS counter
        cv2.putText(frame, f"FPS {fps:.0f}", (10, frame.shape[0]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100,100,100), 1)

        if not face_found:
            cv2.putText(frame, "No face detected — please look at the camera",
                        (frame.shape[1]//2 - 200, frame.shape[0]//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (50,130,255), 2)

        cv2.imshow("Glint & Gaze System", frame)

        # ── Key handling ──────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("s"), ord("S")):
            snap_path = f"snapshot_frame{frame_n}.png"
            cv2.imwrite(snap_path, frame)
            print(f"[INFO] Snapshot saved → {snap_path}")

    # Cleanup
    cap.release()
    gaze.close()
    cv2.destroyAllWindows()
    print("[INFO] Session ended.")

    # Print final report to console
    if report:
        _print_final_report(report)


# ─── Console summary ───────────────────────────────────────────────────────

def _print_final_report(report: dict):
    sep = "─" * 60
    print(f"\n{sep}")
    print("  GLINT & GAZE SYSTEM — FINAL SCREENING REPORT")
    print(sep)
    for cond in ("cataract", "uveitis", "strabismus"):
        c = report[cond]
        print(f"  {cond.upper():12s}  {c['score']*100:5.1f}%  [{c['label']}]")
        print(f"              → {c['recommendation']}")
    print(sep)
    ov = report["overall"]
    print(f"  OVERALL RISK  {ov['score']*100:5.1f}%  [{ov['label']}]")
    print(sep + "\n")


# ─── Entry point ────────────────────────────────────────────────────────────

def _parse_args():
    ap = argparse.ArgumentParser(
        description="Glint & Gaze real-time eye-health screening system."
    )
    ap.add_argument("--camera",  type=int, default=config.CAMERA_INDEX,
                    help="Webcam device index (default: 0)")
    ap.add_argument("--width",   type=int, default=config.FRAME_WIDTH)
    ap.add_argument("--height",  type=int, default=config.FRAME_HEIGHT)
    ap.add_argument("--demo",    action="store_true",
                    help="Run synthetic demo without a webcam")
    ap.add_argument("--glint-model", default=config.GLINT_MODEL_PATH,
                    help="Path to trained GlintCNN .keras file")
    ap.add_argument("--gaze-model",  default=config.LSTM_MODEL_PATH,
                    help="Path to trained GazeLSTM .keras file")
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.demo:
        fusion   = FusionEngine()
        renderer = ReportRenderer()
        _run_demo(renderer, fusion)
    else:
        _run_live(
            camera_idx = args.camera,
            width      = args.width,
            height     = args.height,
            glint_path = args.glint_model,
            gaze_path  = args.gaze_model,
        )
