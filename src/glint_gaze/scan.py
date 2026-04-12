"""
Glint & Gaze System — 10-Second Auto-Scan
==========================================
Runs the full eye-health pipeline for 10 seconds using the live webcam,
then saves a detailed report to a timestamped .txt file and a snapshot PNG.

Usage
-----
    python scan.py
    python scan.py --duration 15   # custom duration in seconds
    python scan.py --camera 1      # alternate webcam index
"""

from __future__ import annotations
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import config
from .glint_branch import GlintBranch
from gaze_branch  import GazeBranch
from fusion       import FusionEngine
from report       import ReportRenderer


SCAN_DURATION = 15   # default seconds


def _eye_roi(frame_bgr: np.ndarray, iris_xy) -> np.ndarray | None:
    if iris_xy is None:
        return None
    h, w = frame_bgr.shape[:2]
    cx = int(iris_xy[0] * w)
    cy = int(iris_xy[1] * h)
    r  = int(min(h, w) * 0.07)
    x1, y1 = max(cx - r, 0), max(cy - r, 0)
    x2, y2 = min(cx + r, w), min(cy + r, h)
    roi = frame_bgr[y1:y2, x1:x2]
    return roi if roi.size > 0 else None


def _draw_countdown(frame: np.ndarray, elapsed: float, duration: float):
    remaining = max(0.0, duration - elapsed)
    h, w = frame.shape[:2]

    # Progress bar at the top
    bar_w = int(w * (elapsed / duration))
    cv2.rectangle(frame, (0, 0), (bar_w, 6), (0, 200, 120), -1)
    cv2.rectangle(frame, (0, 0), (w, 6), (80, 80, 80), 1)

    # Countdown text
    label = f"Scanning... {remaining:.1f}s remaining"
    cv2.putText(frame, label, (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, label, (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 140), 2, cv2.LINE_AA)


def _save_report(report: dict, scores_history: list[dict],
                 snapshot_path: str, duration: float) -> str:
    """Save a plain-text report and return the file path."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"eye_report_{ts}.txt"

    # Aggregate score histories
    def _mean_scores(key):
        vals = [s[key] for s in scores_history if key in s]
        return float(np.mean(vals)) if vals else 0.0

    cat_mean  = _mean_scores("cataract_score")
    uv_mean   = _mean_scores("uveitis_score")
    str_mean  = _mean_scores("strabismus_score")

    # Risk label helper
    def _label(score):
        if score < config.RISK_LOW:      return "LOW"
        if score < config.RISK_MODERATE: return "MODERATE"
        if score < config.RISK_HIGH:     return "HIGH"
        return "CRITICAL"

    sep = "=" * 64

    lines = [
        sep,
        "  GLINT & GAZE SYSTEM — EYE HEALTH SCREENING REPORT",
        sep,
        f"  Date & Time   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Scan Duration : {duration:.0f} seconds",
        f"  Snapshot      : {snapshot_path}",
        "",
        "  CONDITION SCORES (averaged over scan duration)",
        "  " + "-" * 52,
        f"  {'Cataract':12s}  Score: {cat_mean*100:5.1f}%   Risk: {_label(cat_mean)}",
        f"  {'Uveitis':12s}  Score: {uv_mean*100:5.1f}%   Risk: {_label(uv_mean)}",
        f"  {'Strabismus':12s}  Score: {str_mean*100:5.1f}%   Risk: {_label(str_mean)}",
        "",
    ]

    # Final fused report (last frame)
    if report:
        overall = report.get("overall", {})
        ov_score = overall.get("score", 0.0)
        ov_label = overall.get("label", "UNKNOWN")
        lines += [
            "  OVERALL RISK",
            "  " + "-" * 52,
            f"  Score: {ov_score*100:.1f}%   Level: {ov_label}",
            "",
            "  CLINICAL RECOMMENDATIONS",
            "  " + "-" * 52,
        ]
        for cond_key, cond_name in [
            ("cataract", "Cataract"),
            ("uveitis", "Uveitis"),
            ("strabismus", "Strabismus"),
        ]:
            cond = report.get(cond_key, {})
            rec  = cond.get("recommendation", "N/A")
            lbl  = cond.get("label", "N/A")
            lines.append(f"  {cond_name:12s} [{lbl}]")
            lines.append(f"    → {rec}")

    lines += [
        "",
        sep,
        "  DISCLAIMER: This is a screening aid only.",
        "  Results should be reviewed by a qualified ophthalmologist.",
        sep,
    ]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return report_path


def run_scan(camera_idx: int = 0, duration: float = SCAN_DURATION):
    print(f"\n[SCAN] Initialising pipeline...")

    glint    = GlintBranch(config.GLINT_MODEL_PATH)
    gaze     = GazeBranch(config.LSTM_MODEL_PATH)
    fusion   = FusionEngine()
    renderer = ReportRenderer()

    cap = cv2.VideoCapture(camera_idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {camera_idx}.")
        sys.exit(1)

    print(f"[SCAN] Camera open. Running {duration:.0f}-second scan — stay still and look at the camera.")

    scores_history: list[dict] = []
    last_glint_result: dict = {}
    report: dict = {}
    frame_n = 0
    snapshot_frame = None
    start_time = time.time()

    while True:
        elapsed = time.time() - start_time
        if elapsed >= duration:
            break

        ret, raw = cap.read()
        if not ret:
            time.sleep(0.03)
            continue

        frame_n += 1
        frame     = cv2.flip(raw, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # — Gaze branch —
        gaze.process_frame(frame_rgb)
        left_iris, right_iris = gaze.last_iris_positions

        # — Glint branch (every Nth frame) —
        if frame_n % config.REPORT_UPDATE_EVERY == 0 or not last_glint_result:
            eye_roi = _eye_roi(frame, left_iris)
            if eye_roi is None:
                eye_roi = _eye_roi(frame, right_iris)
            if eye_roi is not None:
                last_glint_result = glint.analyse(eye_roi)
            else:
                last_glint_result = dict(cataract_score=0.0,
                                         uveitis_score=0.0, method="no_eye")

        # — Scores —
        gaze_result = gaze.score()
        gaze_result["buffer_fill"] = gaze.buffer_fill
        report = fusion.update(last_glint_result, gaze_result)

        # Collect history
        scores_history.append({
            "cataract_score":   report.get("cataract",   {}).get("score", 0.0),
            "uveitis_score":    report.get("uveitis",    {}).get("score", 0.0),
            "strabismus_score": report.get("strabismus", {}).get("score", 0.0),
        })

        # — Render HUD —
        renderer.render(frame, report, left_iris, right_iris)
        _draw_countdown(frame, elapsed, duration)

        # Keep middle frame as snapshot
        if abs(elapsed - duration / 2) < 0.1:
            snapshot_frame = frame.copy()

        cv2.imshow("Glint & Gaze — Scanning...", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            print("[SCAN] Cancelled by user.")
            cap.release()
            gaze.close()
            cv2.destroyAllWindows()
            return

    # — Done — save snapshot —
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    snap_path = f"snapshot_{ts}.png"
    if snapshot_frame is not None:
        cv2.imwrite(snap_path, snapshot_frame)
    else:
        cv2.imwrite(snap_path, frame)
    print(f"[SCAN] Snapshot saved → {snap_path}")

    # — Save report —
    report_path = _save_report(report, scores_history, snap_path, duration)
    print(f"[SCAN] Report saved   → {report_path}")

    # — Show "Done" screen for 3 seconds —
    done_frame = frame.copy()
    cv2.rectangle(done_frame, (0, 0), (done_frame.shape[1], done_frame.shape[0]),
                  (0, 0, 0), -1)
    msgs = [
        "✓ Scan Complete!",
        f"Report : {report_path}",
        f"Snapshot: {snap_path}",
        "",
        "Window closing in 3 seconds...",
    ]
    for i, msg in enumerate(msgs):
        cv2.putText(done_frame, msg,
                    (30, 120 + i * 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (0, 220, 140), 2, cv2.LINE_AA)
    cv2.imshow("Glint & Gaze — Scanning...", done_frame)
    cv2.waitKey(3000)

    cap.release()
    gaze.close()
    cv2.destroyAllWindows()

    print("\n" + "=" * 64)
    print(f"  Scan complete. Open '{report_path}' for the full report.")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="10-second eye health auto-scan.")
    ap.add_argument("--camera",   type=int,   default=config.CAMERA_INDEX)
    ap.add_argument("--duration", type=float, default=SCAN_DURATION,
                    help="Scan duration in seconds (default: 10)")
    args = ap.parse_args()
    run_scan(camera_idx=args.camera, duration=args.duration)
