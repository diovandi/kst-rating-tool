from __future__ import annotations

from pathlib import Path

import numpy as np

from kst_rating_tool.optimization.revision import RevisionConfig

CASE5B_MIXED_SCREW_MEMBERS = [
    np.array([6, 7, 14, 10, 11, 16], dtype=np.int_),
    np.array([8, 9, 15, 12, 13, 17], dtype=np.int_),
]
CASE5B_MIXED_SCREW_SRCH_SPC = [
    np.array([8.625, 9.0, 1.744, 0.0, 1.0, 0.0, 4.875], dtype=float),
    np.array([8.625, 9.0, 1.744, 0.0, 1.0, 0.0, 4.875], dtype=float),
]


def case5b_mixed_screw_config(cs, case_path: Path | None = None) -> RevisionConfig:
    """Default 2D mixed screw-feature groups for case5b."""
    if case_path is not None and case_path.stem != "case5b_printer_4screws_line":
        raise ValueError(
            "--revision-mode case5b-mixed-screw can only be used with "
            "case5b_printer_4screws_line.m."
        )
    if len(cs.points) < 13 or len(cs.pins) < 4:
        raise ValueError(
            "case5b mixed screw preset requires at least 13 point constraints and 4 pins."
        )

    return RevisionConfig(
        grp_members=[row.copy() for row in CASE5B_MIXED_SCREW_MEMBERS],
        grp_rev_type=np.array([2, 2], dtype=np.int_),
        grp_srch_spc=[row.copy() for row in CASE5B_MIXED_SCREW_SRCH_SPC],
    )
