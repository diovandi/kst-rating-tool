#!/usr/bin/env python3
"""
Run KST parametric constraint revision optimization.

Reads a JSON file describing which constraints to vary and how (using the
``optimization.groups`` spec from GENERIC_INPUT_FORMAT.md), performs a fair
full-objective CIS grid or DE search, and writes a TSV with one row per
evaluated point.

Usage
-----
  python scripts/run_wizard_revision.py <revision.json> [output.tsv]
                                        [--method cis|de] [--metric WTR]
                                        [--units mm|inches]

Input JSON format
-----------------
{
  "analysis_input": {
    "point_contacts": [[x,y,z,nx,ny,nz], ...],
    "pins":           [[x,y,z,ax,ay,az], ...],
    "lines":          [[mx,my,mz,lx,ly,lz,nx,ny,nz,len], ...],
    "planes":         [[px,py,pz,nx,ny,nz,type,...prop], ...]
  },
  "optimization": {
    "no_step": 10,
    "groups": [
      {
        "name": "Group 1",
        "members": [
          {"type": "point", "index": 6},
          {"type": "pin", "index": 1}
        ],
        "search_space": {
          "type": "line",
          "origin": [ox, oy, oz],
          "direction": [dx, dy, dz],
          "half_length": 5.0,
          "steps": 10
        }
      }
    ]
  }
}

rev_type strings and their MATLAB integer codes
------------------------------------------------
  none              -> 1  (skip)
  line              -> 2  (move along a line)
  curve_line        -> 3  (move along a curved path)
  plane             -> 4  (move in a plane)      [2D: uses 2 x-dimensions]
  orient_1d         -> 5  (rotate normal 1D)
  orient_2d         -> 6  (rotate normal 2D)     [2D: uses 2 x-dimensions]
  line_orient       -> 7  (line constraint orientation)
  resize_line       -> 8  (vary line length)
  resize_rect_plane -> 9  (vary rect plane dims) [2D: uses 2 x-dimensions]
  resize_circ_plane -> 10 (vary circ plane radius)

Output TSV columns
------------------
  candidate | WTR | MRR | MTR | TOR | x1 [x2 ...]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

_REV_TYPE_MAP: dict[str, int] = {
    "none": 1,
    "line": 2,
    "curve_line": 3,
    "plane": 4,
    "orient_1d": 5,
    "orient_2d": 6,
    "line_orient": 7,
    "resize_line": 8,
    "resize_rect_plane": 9,
    "resize_circ_plane": 10,
}


def _setup_src() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def _load_constraints(analysis_input: dict):
    import numpy as np
    from kst_rating_tool import (
        ConstraintSet,
        LineConstraint,
        PinConstraint,
        PlaneConstraint,
        PointConstraint,
    )

    cs = ConstraintSet()
    for row in analysis_input.get("point_contacts", []) or []:
        if len(row) >= 6:
            cs.points.append(
                PointConstraint(np.array(row[0:3], dtype=float), np.array(row[3:6], dtype=float))
            )
    for row in analysis_input.get("pins", []) or []:
        if len(row) >= 6:
            cs.pins.append(
                PinConstraint(np.array(row[0:3], dtype=float), np.array(row[3:6], dtype=float))
            )
    for row in analysis_input.get("lines", []) or []:
        if len(row) >= 10:
            cs.lines.append(
                LineConstraint(
                    np.array(row[0:3], dtype=float),
                    np.array(row[3:6], dtype=float),
                    np.array(row[6:9], dtype=float),
                    float(row[9]),
                )
            )
    for row in analysis_input.get("planes", []) or []:
        if len(row) >= 7:
            cs.planes.append(
                PlaneConstraint(
                    np.array(row[0:3], dtype=float),
                    np.array(row[3:6], dtype=float),
                    int(row[6]),
                    np.array(row[7:], dtype=float),
                )
            )
    return cs


def _type_to_offset(cs, ctype: str) -> int:
    """Return the global 1-based offset for the first constraint of the given type."""
    n_pt = len(cs.points)
    n_pin = len(cs.pins)
    n_lin = len(cs.lines)
    if ctype == "point":
        return 0
    if ctype == "pin":
        return n_pt
    if ctype == "line":
        return n_pt + n_pin
    if ctype == "plane":
        return n_pt + n_pin + n_lin
    raise ValueError(f"Unknown constraint type: {ctype!r}. Expected point|pin|line|plane.")


def _norm3(values: Any) -> list[float]:
    import numpy as np

    vec = np.array(values, dtype=float).reshape(3)
    mag = float(np.linalg.norm(vec))
    if mag <= 1e-12:
        return [0.0, 0.0, 1.0]
    return (vec / mag).tolist()


def _global_index(cs, ctype: str, idx_1based: int) -> int:
    """Convert (type, 1-based-within-type) into global 1-based index."""
    offset = _type_to_offset(cs, ctype)
    global_idx = offset + idx_1based
    total = cs.total_cp
    if global_idx < 1 or global_idx > total:
        raise ValueError(
            f"computed global index {global_idx} out of range "
            f"(total_cp={total}, type={ctype!r}, index={idx_1based})"
        )
    return global_idx


def _parse_rev_type(value: Any) -> int:
    if isinstance(value, int):
        if value not in range(1, 11):
            raise ValueError(f"rev_type integer must be 1-10, got {value}")
        return value
    key = str(value).strip().lower().replace(" ", "_")
    if key not in _REV_TYPE_MAP:
        raise ValueError(
            f"Unknown rev_type {value!r}. Valid values: {', '.join(_REV_TYPE_MAP)}"
        )
    return _REV_TYPE_MAP[key]


def _group_rev_type(group: dict[str, Any]) -> int:
    search_space = group.get("search_space") or {}
    return _parse_rev_type(group.get("rev_type", search_space.get("type", "none")))


def _group_srch_spc(group: dict[str, Any]) -> list[float]:
    """Return MATLAB-style search-space vector for either old or grouped JSON."""
    if "srch_spc" in group:
        return [float(v) for v in group.get("srch_spc", [])]

    search_space = group.get("search_space") or {}
    rev_type = str(search_space.get("type", group.get("rev_type", "none"))).lower()
    if rev_type != "line":
        return [float(v) for v in search_space.get("srch_spc", [])]

    origin = [float(v) for v in search_space.get("origin", [0.0, 0.0, 0.0])[:3]]
    direction = _norm3(search_space.get("direction", [0.0, 0.0, 1.0]))
    half_length = float(
        search_space.get(
            "half_length",
            search_space.get("scale", search_space.get("length", 1.0)),
        )
    )
    return origin + direction + [half_length]


def _group_steps(group: dict[str, Any], default_no_step: int) -> int:
    search_space = group.get("search_space") or {}
    return max(1, int(search_space.get("steps", group.get("steps", default_no_step))))


def _build_revision_config(groups: list[dict], cs, np_mod):
    """Translate JSON groups into a RevisionConfig."""
    import numpy as np
    from kst_rating_tool.optimization import RevisionConfig

    grp_members = []
    grp_rev_type_list = []
    grp_srch_spc = []

    for i, grp in enumerate(groups):
        members_raw = grp.get("members")
        if members_raw:
            global_indices = []
            for member in members_raw:
                ctype = str(member.get("type", "point")).strip().lower()
                idx_1based = int(member.get("index", 1))
                try:
                    global_indices.append(_global_index(cs, ctype, idx_1based))
                except ValueError as exc:
                    raise ValueError(f"Group {i}: {exc}") from exc
        else:
            ctype = str(grp.get("type", "point")).strip().lower()
            idx_1based = int(grp.get("index", 1))
            try:
                global_indices = [_global_index(cs, ctype, idx_1based)]
            except ValueError as exc:
                raise ValueError(f"Group {i}: {exc}") from exc

        rev_type_int = _group_rev_type(grp)
        srch_spc_raw = _group_srch_spc(grp)

        grp_members.append(np.array(global_indices, dtype=np.int_))
        grp_rev_type_list.append(rev_type_int)
        grp_srch_spc.append(np.array(srch_spc_raw, dtype=float))

    grp_rev_type = np.array(grp_rev_type_list, dtype=np.int_)
    return RevisionConfig(
        grp_members=grp_members,
        grp_rev_type=grp_rev_type,
        grp_srch_spc=grp_srch_spc,
    )


def _compute_no_dim(x_map) -> int:
    return int(x_map.ravel().max()) if x_map.size else 0


def _dimension_steps(groups: list[dict], config, default_no_step: int) -> list[int]:
    steps: list[int] = []
    for group, rev_type in zip(groups, config.grp_rev_type):
        count = 2 if int(rev_type) in (4, 6, 9) else 1
        group_steps = _group_steps(group, default_no_step)
        steps.extend([group_steps] * count)
    return steps


def _iter_grid(steps: list[int]):
    """Yield (indices_tuple, x_vec) for every grid point."""
    import numpy as np

    axes = [np.linspace(-1.0, 1.0, step + 1) for step in steps]
    for indices in itertools.product(*(range(step + 1) for step in steps)):
        x_vec = np.array([axes[dim][idx] for dim, idx in enumerate(indices)], dtype=float)
        yield indices, x_vec


def _write_progress(progress_path: Path, i: int, total: int, rating) -> None:
    try:
        with progress_path.open("a", encoding="utf-8") as pf:
            pf.write(
                f"{i}\t{total}\t{float(rating.WTR):.10g}\t"
                f"{float(rating.MRR):.10g}\t{float(rating.MTR):.10g}\t"
                f"{float(rating.TOR):.10g}\n"
            )
    except Exception:
        pass


def _row(candidate: int, rating, x_vec) -> dict[str, Any]:
    return {
        "candidate": int(candidate),
        "WTR": float(rating.WTR),
        "MRR": float(rating.MRR),
        "MTR": float(rating.MTR),
        "TOR": float(rating.TOR),
        "x": [float(v) for v in x_vec],
    }


def _write_rows(output_path: Path, rows: list[dict[str, Any]], no_dim: int) -> None:
    x_headers = "\t".join(f"x{k + 1}" for k in range(no_dim))
    header = "candidate\tWTR\tMRR\tMTR\tTOR"
    if x_headers:
        header += "\t" + x_headers

    with output_path.open("w", encoding="utf-8", newline="") as f:
        f.write(header + "\n")
        for row in rows:
            x_cols = "\t".join(f"{v:.6f}" for v in row["x"])
            line = (
                f"{row['candidate']}\t{row['WTR']:.10g}\t{row['MRR']:.10g}\t"
                f"{row['MTR']:.10g}\t{row['TOR']:.10g}"
            )
            if x_cols:
                line += "\t" + x_cols
            f.write(line + "\n")


def _best_row(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    return max(rows, key=lambda row: float(row[metric]))


def main(argv: list[str]) -> int:
    _setup_src()

    parser = argparse.ArgumentParser(
        description="Parametric constraint revision optimization."
    )
    parser.add_argument("input_json", help="Path to revision JSON (analysis_input + optimization.groups)")
    parser.add_argument("output_tsv", nargs="?", default=None, help="Output TSV path (default: next to input)")
    parser.add_argument("--method", default=None, choices=["cis", "de"],
                        help="Search method. Defaults to optimization.method or cis.")
    parser.add_argument("--metric", default=None, choices=["WTR", "MRR", "MTR", "TOR"],
                        help="Metric to maximize. Defaults to optimization.objective or WTR.")
    parser.add_argument("--max-eval", type=int, default=None,
                        help="Maximum DE objective evaluations.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for DE.")
    parser.add_argument("--plot", action="store_true", help="Reserved for legacy revision plots.")
    parser.add_argument(
        "--units",
        choices=("mm", "inches"),
        default="mm",
        help=(
            "Input coordinate units. Use 'inches' to convert Fusion mm JSON "
            "coordinates, lengths, and line-search distances by 1/25.4 before "
            "revision optimization."
        ),
    )
    args = parser.parse_args(argv[1:])

    import numpy as np
    from kst_rating_tool import analyze_constraints
    from kst_rating_tool.optimization import (
        RevisionParameterization,
        build_x_map,
        optimize_modification,
    )
    from kst_rating_tool.wizard_units import MM_TO_INCH, scale_wizard_payload

    input_path = Path(args.input_json).resolve()
    if not input_path.is_file():
        print(f"ERROR: Input JSON not found: {input_path}", file=sys.stderr)
        return 1

    try:
        with input_path.open() as f:
            data = json.load(f)
    except Exception as exc:
        print(f"ERROR: Failed to load JSON: {exc}", file=sys.stderr)
        return 1

    if args.units == "inches":
        scale_wizard_payload(data, MM_TO_INCH)

    analysis_input = data.get("analysis_input") or data  # allow bare analysis JSON too
    optimization = data.get("optimization", {})
    groups = optimization.get("groups", [])
    no_step = int(optimization.get("no_step", 10))
    method = (args.method or optimization.get("method") or "cis").strip().lower()
    metric = (
        args.metric
        or optimization.get("objective")
        or optimization.get("metric")
        or "WTR"
    ).strip().upper()
    de_options = optimization.get("de", {}) or {}
    max_eval = int(args.max_eval or de_options.get("max_eval", optimization.get("max_eval", 50)))
    seed_raw = args.seed if args.seed is not None else de_options.get("seed", optimization.get("seed", 42))
    seed = int(seed_raw) if seed_raw is not None else None

    if not groups:
        print("ERROR: JSON must have optimization.groups with at least one entry.", file=sys.stderr)
        return 1
    if method not in {"cis", "de"}:
        print("ERROR: method must be 'cis' or 'de'", file=sys.stderr)
        return 1
    if metric not in {"WTR", "MRR", "MTR", "TOR"}:
        print("ERROR: metric must be WTR, MRR, MTR, or TOR", file=sys.stderr)
        return 1

    try:
        cs = _load_constraints(analysis_input)
    except Exception as exc:
        print(f"ERROR: Failed to build ConstraintSet: {exc}", file=sys.stderr)
        return 1

    if cs.total_cp == 0:
        print("ERROR: No constraints found in analysis_input.", file=sys.stderr)
        return 1

    try:
        config = _build_revision_config(groups, cs, np)
    except Exception as exc:
        print(f"ERROR: Failed to build RevisionConfig: {exc}", file=sys.stderr)
        return 1

    print(f"Running baseline analysis ({cs.total_cp} constraints)...")
    try:
        baseline_rating = analyze_constraints(cs)
    except Exception as exc:
        print(f"ERROR: Baseline analysis failed: {exc}", file=sys.stderr)
        return 1

    Rating_org = np.array([
        baseline_rating.WTR, baseline_rating.MRR,
        baseline_rating.MTR, baseline_rating.TOR,
    ])
    print(
        f"Baseline: WTR={Rating_org[0]:.4f}  MRR={Rating_org[1]:.4f}  "
        f"MTR={Rating_org[2]:.4f}  TOR={Rating_org[3]:.4f}"
    )

    x_map, no_dim = build_x_map(config)
    no_dim = _compute_no_dim(x_map)
    if no_dim == 0:
        print("WARNING: no_dim=0, no revision parameters detected. Check rev_type != 'none'.")
        no_dim = 0

    # Determine output path
    if args.output_tsv:
        output_path = Path(args.output_tsv).resolve()
    else:
        output_path = input_path.with_name(input_path.stem + "_revision.tsv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = output_path.with_suffix(output_path.suffix + ".progress")
    try:
        if progress_path.exists():
            progress_path.unlink()
    except Exception:
        pass

    param = RevisionParameterization(cs, config, x_map=x_map)
    rows: list[dict[str, Any]] = []

    if no_dim == 0:
        if method == "de":
            print(
                "ERROR: DE revision search requires at least one revision parameter. "
                "Check that at least one group search_space.type/rev_type is not 'none'.",
                file=sys.stderr,
            )
            return 1
        print("No revision parameters detected; evaluating baseline once.")
        rows.append(_row(1, baseline_rating, np.array([], dtype=float)))
        _write_progress(progress_path, 1, 1, baseline_rating)
    elif method == "cis":
        steps = _dimension_steps(groups, config, no_step)
        if len(steps) < no_dim:
            steps.extend([no_step] * (no_dim - len(steps)))
        elif len(steps) > no_dim:
            steps = steps[:no_dim]
        total = int(np.prod([step + 1 for step in steps])) if steps else 1
        print(
            f"Running full-objective CIS "
            f"({len(groups)} group(s), {no_dim} dimension(s), {total} evals)..."
        )
        for i, (_, x_vec) in enumerate(_iter_grid(steps), start=1):
            rating = analyze_constraints(param(x_vec))
            rows.append(_row(i, rating, x_vec))
            _write_progress(progress_path, i, total, rating)
            if i % max(1, total // 10) == 0 or i == total:
                pct = 100.0 * i / max(total, 1)
                print(f"  CIS progress: {i}/{total} ({pct:.0f}%)", flush=True)
    else:
        bounds = [(-1.0, 1.0)] * no_dim
        print(
            f"Running DE ({len(groups)} group(s), {no_dim} dimension(s), "
            f"max_eval={max_eval}, objective={metric})..."
        )

        def _de_progress(current: int, total: int, rating) -> None:
            _write_progress(progress_path, current, total, rating)
            if current % max(1, total // 10) == 0:
                pct = 100.0 * current / max(total, 1)
                print(f"  DE progress: {current}/{total} ({pct:.0f}%)", flush=True)

        try:
            result = optimize_modification(
                parameterization=param,
                bounds=bounds,
                objective=metric,
                max_eval=max_eval,
                seed=seed,
                polish=False,
                progress_callback=_de_progress,
            )
        except Exception as exc:
            print(f"ERROR: DE revision search failed: {exc}", file=sys.stderr)
            return 1

        rows = [_row(i, rating, x_vec) for i, (x_vec, rating) in enumerate(result.history, start=1)]

    _write_rows(output_path, rows, no_dim)
    print(f"\nWrote {len(rows)} evaluations to: {output_path}")

    if rows:
        best = _best_row(rows, metric)
        x_str = "  ".join(f"x{k + 1}={v:.4f}" for k, v in enumerate(best["x"]))
        print(f"\nBest {metric}: {x_str}")
        print(
            f"  WTR={best['WTR']:.4f}  MRR={best['MRR']:.4f}  "
            f"MTR={best['MTR']:.4f}  TOR={best['TOR']:.4f}"
        )
        metric_idx = {"WTR": 0, "MRR": 1, "MTR": 2, "TOR": 3}[metric]
        base = float(Rating_org[metric_idx])
        if base != 0:
            pct = (float(best[metric]) - base) / base * 100.0
            print(f"  {metric} vs baseline: {pct:+.1f}%")

    if args.plot:
        print("WARNING: --plot is not supported by the full-objective grouped runner.", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
