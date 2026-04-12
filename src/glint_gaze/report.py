"""
Report Renderer
===============
Draws a real-time heads-up display (HUD) onto the webcam frame, showing:
  • Live risk bars for each condition
  • Gaze trace overlay (iris positions)
  • Overall risk banner
  • Clinical recommendations
  • Branch method and buffer status
"""

from __future__ import annotations
import cv2
import numpy as np
from . import config


# ── Fonts & sizes ──────────────────────────────────────────────────────────
FONT       = cv2.FONT_HERSHEY_DUPLEX
FONT_SM    = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.55
FONT_BOLD  = 0.60
LINE_H     = 26          # line height in pixels
PANEL_W    = 360         # side panel width
PANEL_ALPHA= 0.78        # panel transparency


def _put_text(frame, text, pos, scale=FONT_SCALE, colour=config.COL_TEXT,
              thickness=1, font=FONT):
    cv2.putText(frame, text, pos, font, scale, (0,0,0), thickness+1, cv2.LINE_AA)
    cv2.putText(frame, text, pos, font, scale, colour,  thickness,   cv2.LINE_AA)


def _score_bar(frame, label: str, score: float, colour: tuple,
               x: int, y: int, bar_w: int = 220, bar_h: int = 14):
    """Draw a labelled horizontal progress bar."""
    _put_text(frame, label, (x, y - 4), scale=0.48)
    # Background
    cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (60,60,60), -1)
    # Fill
    fill = int(score * bar_w)
    if fill > 0:
        cv2.rectangle(frame, (x, y), (x + fill, y + bar_h), colour, -1)
    # Border
    cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (120,120,120), 1)
    # Percentage text
    pct = f"{score*100:.0f}%"
    _put_text(frame, pct, (x + bar_w + 6, y + bar_h - 2), scale=0.42,
              colour=(200,200,200))


def _overlay_panel(frame, x: int, y: int, w: int, h: int,
                   colour=config.COL_PANEL, alpha=PANEL_ALPHA):
    """Semi-transparent filled rectangle."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x+w, y+h), colour, -1)
    cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)


# ── Iris trace ──────────────────────────────────────────────────────────────

class IrisTracer:
    """Draws a short trail of past iris positions."""
    def __init__(self, maxlen: int = 25):
        self._left_hist : list = []
        self._right_hist: list = []
        self._maxlen = maxlen

    def update(self, left_norm, right_norm, frame_shape):
        h, w = frame_shape[:2]
        if left_norm:
            lx = int(left_norm[0] * w)
            ly = int(left_norm[1] * h)
            self._left_hist.append((lx, ly))
        if right_norm:
            rx = int(right_norm[0] * w)
            ry = int(right_norm[1] * h)
            self._right_hist.append((rx, ry))
        if len(self._left_hist)  > self._maxlen: self._left_hist.pop(0)
        if len(self._right_hist) > self._maxlen: self._right_hist.pop(0)

    def draw(self, frame):
        for hist, base_col in [
            (self._left_hist,  (255, 180,  60)),
            (self._right_hist, ( 60, 200, 255)),
        ]:
            for i, (px, py) in enumerate(hist):
                alpha = int(80 + 175 * (i / max(len(hist)-1, 1)))
                col   = tuple(int(c * alpha/255) for c in base_col)
                r     = 2 + (i == len(hist)-1) * 3
                cv2.circle(frame, (px, py), r, col, -1, cv2.LINE_AA)


# ── Main renderer ────────────────────────────────────────────────────────────

class ReportRenderer:
    """
    Renders the full HUD on the given frame (in-place).

    Usage
    -----
    renderer = ReportRenderer()
    ...
    renderer.render(frame, report, left_iris, right_iris)
    """

    def __init__(self):
        self._tracer = IrisTracer()

    # ------------------------------------------------------------------
    def render(
        self,
        frame     : np.ndarray,
        report    : dict,
        left_iris : tuple | None = None,
        right_iris: tuple | None = None,
    ) -> np.ndarray:
        """
        Draws the HUD onto `frame` in-place and returns it.
        `frame` must be BGR (as returned by OpenCV).
        """
        if not report:
            return frame

        h, w = frame.shape[:2]

        # ── 1. Iris trace ───────────────────────────────────────────────
        self._tracer.update(left_iris, right_iris, frame.shape)
        self._tracer.draw(frame)

        # ── 2. Side panel ───────────────────────────────────────────────
        px, py  = w - PANEL_W - 10, 10
        ph      = 400
        _overlay_panel(frame, px, py, PANEL_W, ph)

        # Title
        cv2.line(frame, (px+10, py+32), (px+PANEL_W-10, py+32), (80,80,90), 1)
        _put_text(frame, "GLINT & GAZE  REPORT",
                  (px + 14, py + 22), scale=0.58,
                  colour=(200, 230, 255), thickness=1)

        # ── Condition bars ──────────────────────────────────────────────
        cy = py + 52
        conditions = [
            ("Cataract",    report["cataract"]),
            ("Uveitis",     report["uveitis"]),
            ("Strabismus",  report["strabismus"]),
        ]
        for name, cond in conditions:
            sc    = cond["score"]
            label = cond["label"]
            col   = cond["colour"]
            ready = cond.get("ready", True)

            display = f"{name}  [{label}]"
            if name == "Strabismus" and not ready:
                display = f"{name}  [calibrating…]"

            _put_text(frame, display, (px+14, cy), colour=col, scale=0.50)
            cy += 18
            _score_bar(frame, "", sc, col, px+14, cy, bar_w=PANEL_W-70)
            cy += 30

        # ── Separator ──────────────────────────────────────────────────
        cv2.line(frame, (px+10, cy), (px+PANEL_W-10, cy), (80,80,90), 1)
        cy += 14

        # ── Overall risk ───────────────────────────────────────────────
        ov    = report["overall"]
        ov_sc = ov["score"]
        ov_lb = ov["label"]
        ov_cl = ov["colour"]
        _put_text(frame, f"OVERALL RISK:  {ov_lb}",
                  (px+14, cy), scale=0.56, colour=ov_cl, thickness=1)
        cy += 20
        _score_bar(frame, "", ov_sc, ov_cl, px+14, cy, bar_w=PANEL_W-70)
        cy += 30

        # ── Branch info ─────────────────────────────────────────────────
        buf = report.get("gaze_buffer_pct", 0)
        gm  = report.get("glint_method", "?")
        zm  = report.get("gaze_method",  "?")
        _put_text(frame, f"Glint: {gm.upper()}   Gaze: {zm.upper()}  buf:{buf}%",
                  (px+14, cy), scale=0.40, colour=(160,160,160))
        cy += 20
        _put_text(frame, f"Frame #{report.get('frame',0)}",
                  (px+14, cy), scale=0.38, colour=(120,120,120))

        # ── 3. Recommendation banner (bottom) ───────────────────────────
        worst_cond = max(
            [("cataract",report["cataract"]),
             ("uveitis", report["uveitis"]),
             ("strabismus",report["strabismus"])],
            key=lambda t: t[1]["score"]
        )
        rec_text  = worst_cond[1]["recommendation"]
        rec_col   = worst_cond[1]["colour"]
        bh        = 50
        _overlay_panel(frame, 0, h-bh, w-PANEL_W-20, bh)
        _put_text(frame, "Recommendation:", (14, h-bh+18),
                  scale=0.45, colour=(180,180,180))
        _put_text(frame, rec_text, (14, h-bh+38),
                  scale=0.45, colour=rec_col)

        # ── 4. Status indicator dot (top-left) ──────────────────────────
        cv2.circle(frame, (18, 18), 7, rec_col, -1, cv2.LINE_AA)
        cv2.circle(frame, (18, 18), 7, (0,0,0),  1, cv2.LINE_AA)

        return frame
