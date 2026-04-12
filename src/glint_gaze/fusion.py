"""
Fusion Module
=============
Combines spatial (Glint) and temporal (Gaze) branch outputs into a
unified risk assessment for each condition.

Conditions modelled
-------------------
  Cataract   — Glint branch primary, Gaze branch secondary (pupils may be
               sluggish due to reduced visual acuity causing fixation drift)
  Uveitis    — Glint branch primary
  Strabismus — Gaze branch primary
"""

from __future__ import annotations
import numpy as np
from . import config


class ExponentialSmoother:
    """Single-value EMA smoother."""
    def __init__(self, alpha: float = config.SMOOTHING_ALPHA, init: float = 0.0):
        self.alpha = alpha
        self.value = init

    def update(self, new_val: float) -> float:
        self.value = self.alpha * new_val + (1.0 - self.alpha) * self.value
        return self.value


def _risk_label(score: float) -> str:
    if score < config.RISK_LOW:
        return "LOW"
    if score < config.RISK_MODERATE:
        return "MODERATE"
    if score < config.RISK_HIGH:
        return "HIGH"
    return "CRITICAL"


def _risk_colour(score: float) -> tuple[int, int, int]:
    """BGR colour for UI overlay."""
    if score < config.RISK_LOW:
        return config.COL_OK
    if score < config.RISK_MODERATE:
        return config.COL_MODERATE
    return config.COL_HIGH


# ─── Clinical recommendations ──────────────────────────────────────────────

_RECS = {
    "cataract": {
        "LOW"      : "No signs detected. Continue routine annual eye exam.",
        "MODERATE" : "Early lens opacity signals noted. Ophthalmology referral advised within 3 months.",
        "HIGH"     : "Significant opacity detected. Prompt ophthalmology review recommended.",
        "CRITICAL" : "Severe opacity indicators. Urgent ophthalmology consultation required.",
    },
    "uveitis": {
        "LOW"      : "Iris texture within normal range. No action needed.",
        "MODERATE" : "Possible early inflammation markers. Optometry review within 4 weeks.",
        "HIGH"     : "Inflammation signs present. Ophthalmology referral within 1 week.",
        "CRITICAL" : "Acute uveitis indicators. Same-day ophthalmology assessment required.",
    },
    "strabismus": {
        "LOW"      : "Eye movements appear conjugate. Routine check-up sufficient.",
        "MODERATE" : "Mild misalignment detected. Orthoptic evaluation within 1 month.",
        "HIGH"     : "Significant misalignment. Orthoptist / ophthalmologist within 2 weeks.",
        "CRITICAL" : "Marked strabismus. Urgent referral for orthoptic and neuro assessment.",
    },
}


# ─── Main Fusion Class ─────────────────────────────────────────────────────

class FusionEngine:
    """
    Maintains smoothed running scores for all three conditions and
    exposes a unified report dict.
    """

    def __init__(self):
        self._smoothers = {
            "cataract"   : ExponentialSmoother(),
            "uveitis"    : ExponentialSmoother(),
            "strabismus" : ExponentialSmoother(),
        }
        self._frame_count = 0
        self._last_report: dict = {}

    # ------------------------------------------------------------------
    def update(
        self,
        glint_result: dict,
        gaze_result : dict,
    ) -> dict:
        """
        Ingest branch outputs and return a fused report dict.

        Parameters
        ----------
        glint_result : dict from GlintBranch.analyse()
        gaze_result  : dict from GazeBranch.score()
        """
        self._frame_count += 1

        # ── Raw scores ─────────────────────────────────────────────────
        cat_raw  = glint_result.get("cataract_score",   0.0)
        uv_raw   = glint_result.get("uveitis_score",    0.0)
        str_raw  = gaze_result.get ("strabismus_score", 0.0)

        # Secondary: gaze drift can indicate reduced visual acuity (cataract)
        gaze_drift = gaze_result.get("vergence_stability", 0.0) or 0.0
        cat_fused  = (
            cat_raw  * config.WEIGHT_GLINT +
            gaze_drift * config.WEIGHT_GAZE * 0.3   # small contribution
        )
        cat_fused  = float(np.clip(cat_fused, 0, 1))

        # ── Smooth ─────────────────────────────────────────────────────
        cat_s  = self._smoothers["cataract"  ].update(cat_fused)
        uv_s   = self._smoothers["uveitis"   ].update(uv_raw)
        str_s  = self._smoothers["strabismus"].update(str_raw)

        # ── Labels ─────────────────────────────────────────────────────
        cat_label  = _risk_label(cat_s)
        uv_label   = _risk_label(uv_s)
        str_label  = _risk_label(str_s)

        # ── Overall risk ───────────────────────────────────────────────
        overall = max(cat_s, uv_s, str_s)
        overall_label = _risk_label(overall)

        gaze_ready = gaze_result.get("ready", False)
        buffer_pct = int(gaze_result.get("buffer_fill", 0) * 100) if \
                     "buffer_fill" in gaze_result else 100

        report = dict(
            frame            = self._frame_count,
            # Per-condition
            cataract  = dict(score=cat_s,  label=cat_label,  colour=_risk_colour(cat_s),
                             recommendation=_RECS["cataract"][cat_label]),
            uveitis   = dict(score=uv_s,   label=uv_label,   colour=_risk_colour(uv_s),
                             recommendation=_RECS["uveitis"][uv_label]),
            strabismus= dict(score=str_s,  label=str_label,  colour=_risk_colour(str_s),
                             recommendation=_RECS["strabismus"][str_label],
                             ready=gaze_ready),
            # Overall
            overall   = dict(score=overall, label=overall_label, colour=_risk_colour(overall)),
            # Meta
            gaze_buffer_pct  = buffer_pct,
            glint_method     = glint_result.get("method", "?"),
            gaze_method      = gaze_result.get ("method", "?"),
            raw              = dict(cat=cat_raw, uv=uv_raw, strab=str_raw),
        )

        self._last_report = report
        return report

    @property
    def last_report(self) -> dict:
        return self._last_report
