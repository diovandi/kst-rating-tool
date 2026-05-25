"""Unit conversion helpers for CAD wizard JSON payloads."""

from __future__ import annotations

from typing import Any

MM_TO_INCH = 1.0 / 25.4


def _scale_first(values: Any, count: int, factor: float) -> None:
    if isinstance(values, list):
        for i in range(min(count, len(values))):
            values[i] = float(values[i]) * factor


def _scale_index(values: Any, index: int, factor: float) -> None:
    if isinstance(values, list) and len(values) > index:
        values[index] = float(values[index]) * factor


def _scale_plane_row(row: Any, factor: float) -> None:
    if not isinstance(row, list):
        return
    _scale_first(row, 3, factor)
    try:
        ptype = int(row[6]) if len(row) > 6 else 0
    except (TypeError, ValueError):
        ptype = 0
    if ptype == 1 and len(row) >= 15:
        _scale_index(row, 10, factor)
        _scale_index(row, 14, factor)
    elif ptype == 2 and len(row) >= 8:
        _scale_index(row, 7, factor)


def scale_analysis_input(data: dict[str, Any], factor: float) -> None:
    """Scale positional coordinates and lengths in an analysis-input object."""
    for row in data.get("point_contacts") or []:
        _scale_first(row, 3, factor)
    for row in data.get("pins") or []:
        _scale_first(row, 3, factor)
    for row in data.get("lines") or []:
        _scale_first(row, 3, factor)
        _scale_index(row, 9, factor)
    for row in data.get("planes") or []:
        _scale_plane_row(row, factor)


def _scale_search_space(search_space: dict[str, Any], factor: float) -> None:
    origin = search_space.get("origin")
    if isinstance(origin, list):
        _scale_first(origin, 3, factor)
    for key in ("half_length", "length", "scale", "u_length", "v_length", "radius"):
        if key in search_space:
            search_space[key] = float(search_space[key]) * factor
    limits = search_space.get("limits")
    if isinstance(limits, list):
        for i, value in enumerate(limits):
            limits[i] = float(value) * factor


def _is_line_revision(group: dict[str, Any]) -> bool:
    rev_type = group.get("rev_type", (group.get("search_space") or {}).get("type", ""))
    if isinstance(rev_type, int):
        return rev_type == 2
    key = str(rev_type).strip().lower().replace("-", "_").replace(" ", "_")
    return key in {"line", "line_move", "move_line"}


def _scale_group(group: dict[str, Any], factor: float) -> None:
    search_space = group.get("search_space")
    if isinstance(search_space, dict):
        _scale_search_space(search_space, factor)

    # Legacy MATLAB-style line revision vector:
    # [origin_x, origin_y, origin_z, dir_x, dir_y, dir_z, half_length]
    srch_spc = group.get("srch_spc")
    if isinstance(srch_spc, list) and _is_line_revision(group):
        _scale_first(srch_spc, 3, factor)
        _scale_index(srch_spc, 6, factor)


def _candidate_kind(entry: dict[str, Any]) -> str:
    value = entry.get("type", entry.get("constraint_type", ""))
    key = str(value).strip().lower()
    if key in {"points", "cp"}:
        return "point"
    if key in {"pins", "cpin"}:
        return "pin"
    if key in {"lines", "clin"}:
        return "line"
    if key in {"planes", "cpln"}:
        return "plane"
    return key


def _scale_candidate_row(row: Any, kind: str, factor: float) -> None:
    if not isinstance(row, list):
        return
    if kind in {"point", "pin"}:
        _scale_first(row, 3, factor)
    elif kind == "line":
        _scale_first(row, 3, factor)
        if len(row) >= 10:
            _scale_index(row, 9, factor)
        elif len(row) == 7:
            _scale_index(row, 6, factor)
    elif kind == "plane":
        _scale_plane_row(row, factor)


def scale_optimization_plan(optimization: dict[str, Any], factor: float) -> None:
    """Scale positional values inside wizard optimization metadata."""
    for row in optimization.get("modified_constraints") or []:
        if isinstance(row, dict):
            search_space = row.get("search_space")
            if isinstance(search_space, dict):
                _scale_search_space(search_space, factor)

    for group in optimization.get("groups") or []:
        if isinstance(group, dict):
            _scale_group(group, factor)

    for entry in optimization.get("candidate_matrix") or []:
        if not isinstance(entry, dict):
            continue
        kind = _candidate_kind(entry)
        for row in entry.get("candidates") or []:
            _scale_candidate_row(row, kind, factor)


def scale_wizard_payload(payload: dict[str, Any], factor: float) -> None:
    """Scale a full wizard payload in place."""
    analysis_input = payload.get("analysis_input") or payload
    if isinstance(analysis_input, dict):
        scale_analysis_input(analysis_input, factor)
    optimization = payload.get("optimization")
    if isinstance(optimization, dict):
        scale_optimization_plan(optimization, factor)
