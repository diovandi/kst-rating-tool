#!/usr/bin/env python3
"""
Run KST optimization from a generic JSON candidate matrix.

Usage:
  python scripts/run_wizard_optimization.py <input_json> [output_txt] [--units mm|inches]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from typing import Any

# When running from inside a bundle, kst_rating_tool is a sibling directory.
_bundle_pkg = Path(__file__).resolve().parent.parent / "kst_rating_tool"
if _bundle_pkg.is_dir() and str(_bundle_pkg.parent) not in sys.path:
    sys.path.insert(0, str(_bundle_pkg.parent))


def _load_constraints_from_analysis_input(data: dict):
    import numpy as np
    from kst_rating_tool import ConstraintSet, PointConstraint, PinConstraint, LineConstraint, PlaneConstraint

    cs = ConstraintSet()
    for row in data.get("point_contacts", []) or []:
        if len(row) >= 6:
            cs.points.append(PointConstraint(np.array(row[0:3], dtype=float), np.array(row[3:6], dtype=float)))
    for row in data.get("pins", []) or []:
        if len(row) >= 6:
            cs.pins.append(PinConstraint(np.array(row[0:3], dtype=float), np.array(row[3:6], dtype=float)))
    for row in data.get("lines", []) or []:
        if len(row) >= 10:
            cs.lines.append(
                LineConstraint(
                    np.array(row[0:3], dtype=float),
                    np.array(row[3:6], dtype=float),
                    np.array(row[6:9], dtype=float),
                    float(row[9]),
                )
            )
    for row in data.get("planes", []) or []:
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


def _constraint_counts(cs) -> dict[str, int]:
    return {
        "point": len(cs.points),
        "pin": len(cs.pins),
        "line": len(cs.lines),
        "plane": len(cs.planes),
    }


def _global_to_typed_index(global_idx: int, counts: dict[str, int]) -> tuple[str, int]:
    if global_idx <= 0:
        raise ValueError(f"constraint_index must be >= 1, got {global_idx}")
    rem = global_idx
    for kind in ("point", "pin", "line", "plane"):
        n = counts[kind]
        if rem <= n:
            return kind, rem
        rem -= n
    total = sum(counts.values())
    raise ValueError(f"constraint_index {global_idx} is out of range (total constraints: {total})")


def _normalize_type_name(value: Any) -> str:
    t = str(value or "").strip().lower()
    if t in ("point", "points", "cp"):
        return "point"
    if t in ("pin", "pins", "cpin"):
        return "pin"
    if t in ("line", "lines", "clin"):
        return "line"
    if t in ("plane", "planes", "cpln"):
        return "plane"
    return ""


def _build_modified_index_map(modified: list[dict], counts: dict[str, int]) -> dict[int, tuple[str, int]]:
    mapping: dict[int, tuple[str, int]] = {}
    for row in modified:
        ctype = _normalize_type_name(row.get("type"))
        idx = row.get("index")
        if ctype and isinstance(idx, int) and idx >= 1:
            if idx <= counts.get(ctype, 0):
                offset = 0
                if ctype == "pin":
                    offset = counts["point"]
                elif ctype == "line":
                    offset = counts["point"] + counts["pin"]
                elif ctype == "plane":
                    offset = counts["point"] + counts["pin"] + counts["line"]
                mapping[offset + idx] = (ctype, idx)
    return mapping


def _resolve_candidate_target(
    entry: dict,
    counts: dict[str, int],
    modified_map: dict[int, tuple[str, int]],
    modified: list[dict],
) -> tuple[str, int]:
    ctype = _normalize_type_name(entry.get("type"))
    idx = entry.get("index")
    if ctype and isinstance(idx, int) and idx >= 1:
        if idx > counts.get(ctype, 0):
            raise ValueError(f"{ctype} index {idx} is out of range ({counts.get(ctype, 0)} available)")
        return ctype, idx

    global_idx = int(entry.get("constraint_index", 0) or 0)
    if global_idx > 0:
        if global_idx in modified_map:
            return modified_map[global_idx]
        return _global_to_typed_index(global_idx, counts)

    if len(modified) == 1:
        row = modified[0]
        t = _normalize_type_name(row.get("type"))
        i = int(row.get("index", 0) or 0)
        if t and i >= 1:
            return t, i
    raise ValueError("Unable to resolve candidate target; provide type+index or constraint_index")


def _normalize_candidate_row(raw: Any, cs_base, ctype: str, idx: int) -> list[float]:
    import numpy as np

    vals = [float(v) for v in (raw or [])]
    if ctype == "point":
        if len(vals) == 6:
            return vals
        if len(vals) == 3:
            base = cs_base.points[idx - 1]
            return vals + [float(base.normal[0]), float(base.normal[1]), float(base.normal[2])]
        raise ValueError(f"Point candidates must have 3 or 6 values, got {len(vals)}")
    if ctype == "pin":
        if len(vals) == 6:
            return vals
        if len(vals) == 3:
            base = cs_base.pins[idx - 1]
            return vals + [float(base.axis[0]), float(base.axis[1]), float(base.axis[2])]
        raise ValueError(f"Pin candidates must have 3 or 6 values, got {len(vals)}")
    if ctype == "line":
        if len(vals) == 10:
            return vals
        if len(vals) == 7:
            base = cs_base.lines[idx - 1]
            return vals + [float(base.constraint_dir[0]), float(base.constraint_dir[1]), float(base.constraint_dir[2])]
        raise ValueError(f"Line candidates must have 7 or 10 values, got {len(vals)}")
    if ctype == "plane":
        if len(vals) >= 7:
            return vals
        base = cs_base.planes[idx - 1]
        if len(vals) == 6:
            return vals + [float(base.type)] + [float(x) for x in np.asarray(base.prop, dtype=float).reshape(-1)]
        raise ValueError(f"Plane candidates must have at least 7 values, got {len(vals)}")
    raise ValueError(f"Unsupported constraint type: {ctype}")


def _apply_candidate_to_constraints(cs, ctype: str, idx: int, cand: list[float]) -> None:
    import numpy as np
    from kst_rating_tool.constraints import PointConstraint, PinConstraint, LineConstraint, PlaneConstraint

    if ctype == "point":
        cs.points[idx - 1] = PointConstraint(position=np.array(cand[0:3], dtype=float), normal=np.array(cand[3:6], dtype=float))
        return
    if ctype == "pin":
        cs.pins[idx - 1] = PinConstraint(center=np.array(cand[0:3], dtype=float), axis=np.array(cand[3:6], dtype=float))
        return
    if ctype == "line":
        cs.lines[idx - 1] = LineConstraint(
            midpoint=np.array(cand[0:3], dtype=float),
            line_dir=np.array(cand[3:6], dtype=float),
            constraint_dir=np.array(cand[6:9], dtype=float),
            length=float(cand[9]),
        )
        return
    if ctype == "plane":
        cs.planes[idx - 1] = PlaneConstraint(
            midpoint=np.array(cand[0:3], dtype=float),
            normal=np.array(cand[3:6], dtype=float),
            type=int(cand[6]),
            prop=np.array(cand[7:], dtype=float),
        )
        return
    raise ValueError(f"Unsupported constraint type: {ctype}")


def _wizard_eval_one_combo(
    args: tuple[Any, ...],
) -> tuple[int, float, float, float, float]:
    """Picklable worker: (analysis_input, candidate_sets, combo, accelerator, device, index)."""
    (
        analysis_input,
        candidate_sets,
        combo,
        accelerator,
        device,
        index,
    ) = args
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from kst_rating_tool import analyze_constraints

    cs = _load_constraints_from_analysis_input(analysis_input)
    for (target, _), cand in zip(candidate_sets, combo):
        _apply_candidate_to_constraints(cs, target[0], target[1], cand)
    rating = analyze_constraints(cs, accelerator=accelerator, device=device)
    return (
        index,
        float(rating.WTR),
        float(rating.MRR),
        float(rating.MTR),
        float(rating.TOR),
    )


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv
    parser = argparse.ArgumentParser(
        description="Run KST optimization from wizard JSON candidate matrix.",
    )
    parser.add_argument("input_json", type=Path, help="Wizard JSON with optimization.candidate_matrix")
    parser.add_argument(
        "output_txt",
        type=Path,
        nargs="?",
        help="Output TSV (default: next to input as results_wizard_optim.txt)",
    )
    parser.add_argument(
        "--accelerator",
        choices=("numpy", "torch", "auto"),
        default="numpy",
        help="NumPy CPU (default), PyTorch tensor path, or auto-detect device.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help=(
            "PyTorch device when using torch: cuda, cpu, mps, or dml/directml "
            "(Windows AMD/Intel via torch-directml; uses DirectML backend)."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel threads for candidate evaluation (1 = sequential).",
    )
    parser.add_argument(
        "--units",
        choices=("mm", "inches"),
        default="mm",
        help=(
            "Input coordinate units. Use 'inches' to convert Fusion mm JSON "
            "coordinates and lengths by 1/25.4 before optimization."
        ),
    )
    ns = parser.parse_args(argv[1:])
    in_path = ns.input_json.resolve()
    out_path = ns.output_txt.resolve() if ns.output_txt else in_path.with_name("results_wizard_optim.txt")
    if not in_path.is_file():
        print(f"Input JSON not found: {in_path}", file=sys.stderr)
        return 1

    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from kst_rating_tool import analyze_constraints
    from kst_rating_tool.wizard_units import MM_TO_INCH, scale_wizard_payload
    from kst_rating_tool.wizard_geometry import constraint_count_errors, geometry_size_warnings

    payload = json.loads(in_path.read_text(encoding="utf-8"))
    if ns.units == "inches":
        scale_wizard_payload(payload, MM_TO_INCH)
    analysis_input = payload.get("analysis_input", payload)
    opt = payload.get("optimization", {})
    modified = opt.get("modified_constraints", []) or []
    cmat = opt.get("candidate_matrix", [])
    if not cmat:
        print("Missing optimization.candidate_matrix", file=sys.stderr)
        return 1

    cs_base = _load_constraints_from_analysis_input(analysis_input)
    count_msgs = constraint_count_errors(cs_base)
    if count_msgs:
        print("Constraint count check failed:\n" + "\n".join(count_msgs), file=sys.stderr)
        return 1
    geom_min = 7.0 / 25.4 if ns.units == "inches" else 7.0
    geom_unit = "in" if ns.units == "inches" else "mm"
    geom_msgs = geometry_size_warnings(cs_base, min_mm=geom_min, unit_label=geom_unit)
    if geom_msgs:
        print(
            "Geometry size check failed (recommended minimum 7 mm):\n" + "\n".join(geom_msgs),
            file=sys.stderr,
        )
        return 1
    counts = _constraint_counts(cs_base)
    modified_map = _build_modified_index_map(modified, counts)

    candidate_sets: list[tuple[tuple[str, int], list[list[float]]]] = []
    for entry in cmat:
        if not isinstance(entry, dict):
            continue
        target = _resolve_candidate_target(entry, counts, modified_map, modified)
        raw_candidates = entry.get("candidates", [])
        if not raw_candidates:
            raise ValueError(f"No candidates provided for {target[0]} index {target[1]}")
        normalized = [_normalize_candidate_row(c, cs_base, target[0], target[1]) for c in raw_candidates]
        candidate_sets.append((target, normalized))
    if not candidate_sets:
        print("candidate_matrix must include at least one non-empty candidates list", file=sys.stderr)
        return 1

    all_candidates = [cand_list for _, cand_list in candidate_sets]
    combos = list(product(*all_candidates))
    acc = ns.accelerator
    dev = ns.device
    n_workers = max(1, int(ns.workers))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = out_path.with_suffix(out_path.suffix + ".progress")
    total = len(combos)

    def _write_progress(i: int, wtr: float, mrr: float, mtr: float, tor: float) -> None:
        # Append-only progress sidecar consumed by the Fusion add-in. One line
        # per completed candidate so the UI can poll without re-reading the
        # full TSV. Best-effort: errors are non-fatal.
        try:
            with progress_path.open("a", encoding="utf-8") as pf:
                pf.write(f"{i}\t{total}\t{wtr:.10g}\t{mrr:.10g}\t{mtr:.10g}\t{tor:.10g}\n")
        except Exception:
            pass

    # Reset the progress file at start so old runs don't bleed through.
    try:
        if progress_path.exists():
            progress_path.unlink()
    except Exception:
        pass

    rows: list[tuple[int, float, float, float, float]] = []
    if n_workers <= 1:
        for i, combo in enumerate(combos, start=1):
            cs = _load_constraints_from_analysis_input(analysis_input)
            for (target, _), cand in zip(candidate_sets, combo):
                _apply_candidate_to_constraints(cs, target[0], target[1], cand)
            rating = analyze_constraints(cs, accelerator=acc, device=dev)
            row = (i, float(rating.WTR), float(rating.MRR), float(rating.MTR), float(rating.TOR))
            rows.append(row)
            _write_progress(*row)
    else:
        work = [
            (analysis_input, candidate_sets, combo, acc, dev, i)
            for i, combo in enumerate(combos, start=1)
        ]
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_wizard_eval_one_combo, w) for w in work]
            for fut in as_completed(futs):
                row = fut.result()
                rows.append(row)
                _write_progress(*row)
        rows.sort(key=lambda r: r[0])

    with out_path.open("w", encoding="utf-8") as f:
        f.write("candidate\tWTR\tMRR\tMTR\tTOR\n")
        for idx, wtr, mrr, mtr, tor in rows:
            f.write(f"{idx}\t{wtr:.10g}\t{mrr:.10g}\t{mtr:.10g}\t{tor:.10g}\n")
    print(f"Wrote {out_path} ({len(rows)} candidates)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
