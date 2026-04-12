"""
glint_gaze
==========

Real-time dual-pathway AI pipeline for eye health screening via webcam.

Detects: Cataract · Uveitis · Strabismus

Public surface
--------------
    from glint_gaze.glint_branch import GlintBranch
    from glint_gaze.gaze_branch  import GazeBranch
    from glint_gaze.fusion       import FusionEngine
    from glint_gaze.report       import ReportRenderer
    from glint_gaze              import config
"""

__version__ = "0.1.0"
__all__ = [
    "config",
    "GlintBranch",
    "GazeBranch",
    "FusionEngine",
    "ReportRenderer",
]
