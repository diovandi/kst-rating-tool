"""Geometry sanity checks for wizard JSON / ConstraintSet (Fusion and scripts)."""

from __future__ import annotations

from typing import List

from .constraints import ConstraintSet

# Meeting spec: very small contact features can destabilize optimization / rating.
MIN_RECOMMENDED_FEATURE_MM = 7.0

# Wizard / assembly analysis: fewer contacts can yield meaningless ratings (zeros / instability).
MIN_CONSTRAINTS_FOR_VALID_ANALYSIS = 7


def constraint_count_errors(cs: ConstraintSet, *, minimum: int = MIN_CONSTRAINTS_FOR_VALID_ANALYSIS) -> List[str]:
    """Return error messages if the constraint count is below *minimum* (wizard analysis threshold)."""
    n = cs.total_cp
    if n >= minimum:
        return []
    np_, n_pin, n_line, n_plane = len(cs.points), len(cs.pins), len(cs.lines), len(cs.planes)
    return [
        (
            f"Need at least {minimum} contact constraints for a valid KST analysis (have {n}: "
            f"{np_} point(s), {n_pin} pin(s), {n_line} line(s), {n_plane} plane(s))."
        )
    ]


def geometry_size_warnings(
    cs: ConstraintSet,
    *,
    min_mm: float = MIN_RECOMMENDED_FEATURE_MM,
    unit_label: str = "mm",
) -> List[str]:
    """Return human-readable warnings for line/plane sizes below *min_mm*."""
    msgs: List[str] = []
    for i, ln in enumerate(cs.lines, start=1):
        if ln.length < min_mm:
            msgs.append(
                f"Line constraint {i}: length {ln.length:.4g} {unit_label} is below recommended minimum {min_mm:.4g} {unit_label}."
            )
    for i, pl in enumerate(cs.planes, start=1):
        ptype = int(pl.type)
        prop = pl.prop
        if ptype == 1 and prop.size >= 8:
            try:
                xlen = float(prop[3])
                ylen = float(prop[7])
            except (TypeError, ValueError, IndexError):
                continue
            if min(xlen, ylen) < min_mm:
                msgs.append(
                    f"Plane constraint {i} (rectangular): in-plane sizes "
                    f"{xlen:.4g} x {ylen:.4g} {unit_label} — smallest side is below {min_mm:.4g} {unit_label}."
                )
        elif ptype == 2 and prop.size >= 1:
            try:
                r = float(prop[0])
            except (TypeError, ValueError):
                continue
            if 2.0 * r < min_mm:
                msgs.append(
                    f"Plane constraint {i} (circular): diameter {2.0 * r:.4g} {unit_label} is below recommended {min_mm:.4g} {unit_label}."
                )
    return msgs
