#!/usr/bin/env python3
"""
Run KST analysis for the Fusion 360 wizard input JSON.

Usage:
  python scripts/run_wizard_analysis.py <input_json> <output_txt> [flags]

  Optional:
    --skip-geometry-check  Run analysis even if line/plane sizes are below the
                          recommended Fusion minimum (7 mm). Use for fixtures
                          that use MATLAB/thesis length units (not mm).
    --no-cache             Skip the result cache (do not read or write).
                           Always re-runs analyze_constraints_detailed.
    --clear-cache          Remove all cache entries before this run.
    --accelerator VALUE    Linear-algebra backend: numpy (default), torch, or auto
                           (auto picks CUDA > MPS > DirectML > CPU). Use with
                           .venv-directml for AMD GPU acceleration via DirectML.
    --n-workers N          Parallel workers for the combo loop (default 1).
    --units UNIT           Coordinate unit system: mm (default) or inches.
                           When 'inches', all positional coordinates and lengths
                           are divided by 25.4 before analysis. Direction vectors
                           are left unchanged. Use this when comparing Fusion
                           output (mm) against thesis/MATLAB reference data
                           (inches).

This is used by the Fusion 360 add-in when Fusion's embedded Python does not
have numpy installed. It runs in your normal Python environment where the
`kst_rating_tool` package and its dependencies are available.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# When running from inside a bundle, kst_rating_tool is a sibling directory.
_bundle_pkg = Path(__file__).resolve().parent.parent / "kst_rating_tool"
if _bundle_pkg.is_dir() and str(_bundle_pkg.parent) not in sys.path:
    sys.path.insert(0, str(_bundle_pkg.parent))


def _setup_logger(output_path: Path) -> logging.Logger:
    """Configure a logger that writes to a sibling .log file next to the output txt."""
    log_path = output_path.with_suffix(".log")
    logger = logging.getLogger("kst_wizard")
    # Avoid duplicating handlers if main() is called multiple times in a process.
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)
        handler = logging.FileHandler(log_path, encoding="utf-8")
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def main(argv: list[str]) -> int:
    args = argv[1:]
    skip_geometry_check = False
    use_cache = True
    do_clear_cache = False
    accelerator = "numpy"
    n_workers = 1
    units = "mm"
    if "--skip-geometry-check" in args:
        skip_geometry_check = True
        args = [a for a in args if a != "--skip-geometry-check"]
    if "--no-cache" in args:
        use_cache = False
        args = [a for a in args if a != "--no-cache"]
    if "--clear-cache" in args:
        do_clear_cache = True
        args = [a for a in args if a != "--clear-cache"]
    for flag in ("--accelerator", "--n-workers", "--units"):
        if flag in args:
            idx = args.index(flag)
            if idx + 1 < len(args):
                val = args[idx + 1]
                if flag == "--accelerator":
                    accelerator = val
                elif flag == "--units":
                    units = val.lower()
                else:
                    try:
                        n_workers = int(val)
                    except ValueError:
                        pass
                args = args[:idx] + args[idx + 2:]
    if units not in ("mm", "inches"):
        print(f"Invalid --units value: {units!r}. Must be 'mm' or 'inches'.", file=sys.stderr)
        return 1
    if len(args) != 2:
        print(
            "Usage: python scripts/run_wizard_analysis.py <input_json> <output_txt> "
            "[--skip-geometry-check] [--no-cache] [--clear-cache] "
            "[--accelerator numpy|torch|auto] [--n-workers N] "
            "[--units mm|inches]",
            file=sys.stderr,
        )
        return 1

    input_path = Path(args[0]).resolve()
    output_path = Path(args[1]).resolve()
    detail_json_path = output_path.with_name(f"{output_path.stem}_detailed.json")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(output_path)
    logger.info("Starting wizard analysis")
    logger.info("Input JSON: %s", input_path)
    logger.info("Output txt: %s", output_path)

    def _write_error_output(msg: str) -> None:
        """Write output_path even on failure so Fusion can parse something."""
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8") as f:
                f.write("WTR\tMRR\tMTR\tTOR\n")
                f.write("0.0\t0.0\t0.0\t0.0\n")
                f.write(f"ERROR\t{msg}\n")
            with detail_json_path.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "success": False,
                        "error": msg,
                        "rating": {"WTR": 0.0, "MRR": 0.0, "MTR": 0.0, "TOR": 0.0},
                        "constraints": [],
                        "mot_all": [],
                        "Ri": [],
                    },
                    f,
                    indent=2,
                )
        except Exception:
            logger.exception("Failed to write error output to %s", output_path)

    if not input_path.is_file():
        msg = f"Input JSON not found: {input_path}"
        logger.error(msg)
        print(msg, file=sys.stderr)
        _write_error_output(msg)
        return 1

    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import numpy as np  # type: ignore
    from kst_rating_tool import (
        analyze_constraints_detailed,
        ConstraintSet,
        PointConstraint,
        PinConstraint,
        LineConstraint,
        PlaneConstraint,
    )
    from kst_rating_tool import cache as kst_cache
    from kst_rating_tool.reporting import result_close, result_open, write_report
    from kst_rating_tool.wizard_geometry import constraint_count_errors, geometry_size_warnings

    if do_clear_cache:
        try:
            n_cleared = kst_cache.clear_cache()
            logger.info("Cleared %d cache entries", n_cleared)
            print(f"[cache] cleared {n_cleared} entries", file=sys.stderr)
        except Exception:
            logger.exception("Failed to clear cache (continuing)")

    try:
        with input_path.open() as f:
            data = json.load(f)
    except Exception as exc:
        msg = f"Failed to load JSON: {exc}"
        logger.exception(msg)
        print(msg, file=sys.stderr)
        _write_error_output(msg)
        return 1

    logger.debug("Raw JSON keys: %s", list(data.keys()))

    if units == "inches":
        _MM_TO_INCH = 1.0 / 25.4
        logger.info("Converting coordinates from mm to inches (factor=1/25.4)")
        for row in data.get("point_contacts") or []:
            if len(row) >= 3:
                for i in range(3):
                    row[i] *= _MM_TO_INCH
        for row in data.get("pins") or []:
            if len(row) >= 3:
                for i in range(3):
                    row[i] *= _MM_TO_INCH
        for row in data.get("lines") or []:
            if len(row) >= 3:
                for i in range(3):
                    row[i] *= _MM_TO_INCH
            if len(row) > 9:
                row[9] *= _MM_TO_INCH
        for row in data.get("planes") or []:
            if len(row) >= 3:
                for i in range(3):
                    row[i] *= _MM_TO_INCH
            try:
                ptype = int(row[6]) if len(row) > 6 else 0
            except (TypeError, ValueError):
                ptype = 0
            if ptype == 1 and len(row) >= 15:
                row[10] *= _MM_TO_INCH  # xlen
                row[14] *= _MM_TO_INCH  # ylen
            elif ptype == 2 and len(row) >= 8:
                row[7] *= _MM_TO_INCH   # radius

    # Cache lookup happens before any constraint validation: a stable input
    # hashes to the same key regardless of the run's geometry-check policy.
    cache_hit_hash: str | None = None
    canonical_input: str | None = None
    if use_cache:
        try:
            canonical_input = kst_cache.canonicalize_input(data)
            cache_hit_hash = kst_cache.compute_hash(canonical_input)
            html_target = output_path.parent / f"Result - {input_path.stem}.html"
            if kst_cache.load_cached_outputs(
                cache_hit_hash,
                output_tsv=output_path,
                detail_json=detail_json_path,
                html_path=html_target,
            ):
                logger.info("Cache hit: %s", cache_hit_hash[:12])
                print(f"[cache] hit {cache_hit_hash[:12]}", file=sys.stderr)
                return 0
            logger.debug("Cache miss: %s", cache_hit_hash[:12])
        except Exception:
            logger.exception("Cache lookup failed (continuing without cache)")
            cache_hit_hash = None
            canonical_input = None

    try:
        cs = ConstraintSet()
        constraints_manifest: list[dict] = []
        pc = data.get("point_contacts", []) or []
        logger.info("point_contacts: %d", len(pc))
        for idx, row in enumerate(pc, start=1):
            if len(row) >= 6:
                pos = np.array(row[0:3], dtype=float)
                nrm = np.array(row[3:6], dtype=float)
                cs.points.append(PointConstraint(pos, nrm))
                constraints_manifest.append(
                    {"type": "Point", "location": pos.tolist(), "orientation": nrm.tolist()}
                )
                logger.debug("CP%d pos=%s nrm=%s", idx, pos, nrm)

        pins = data.get("pins", []) or []
        logger.info("pins: %d", len(pins))
        for idx, row in enumerate(pins, start=1):
            if len(row) >= 6:
                center = np.array(row[0:3], dtype=float)
                axis = np.array(row[3:6], dtype=float)
                cs.pins.append(PinConstraint(center, axis))
                constraints_manifest.append(
                    {"type": "Pin", "location": center.tolist(), "orientation": axis.tolist()}
                )
                logger.debug("PIN%d center=%s axis=%s", idx, center, axis)

        lines = data.get("lines", []) or []
        logger.info("lines: %d", len(lines))
        for idx, row in enumerate(lines, start=1):
            if len(row) >= 10:
                midpoint = np.array(row[0:3], dtype=float)
                line_dir = np.array(row[3:6], dtype=float)
                constraint_dir = np.array(row[6:9], dtype=float)
                length = float(row[9])
                cs.lines.append(LineConstraint(midpoint, line_dir, constraint_dir, length))
                constraints_manifest.append(
                    {"type": "Line", "location": midpoint.tolist(), "orientation": line_dir.tolist()}
                )
                logger.debug(
                    "LINE%d midpoint=%s line_dir=%s constraint_dir=%s length=%s",
                    idx,
                    midpoint,
                    line_dir,
                    constraint_dir,
                    length,
                )

        planes = data.get("planes", []) or []
        logger.info("planes: %d", len(planes))
        for idx, row in enumerate(planes, start=1):
            if len(row) >= 7:
                midpoint = np.array(row[0:3], dtype=float)
                normal = np.array(row[3:6], dtype=float)
                ptype = int(row[6])
                prop = np.array(row[7:], dtype=float) if len(row) > 7 else np.array([], dtype=float)

                # Pre-validate plane properties to avoid cryptic IndexErrors later.
                if ptype == 1 and prop.size < 8:
                    msg = (
                        f"Rectangular plane PLANE{idx} has prop size {prop.size}, "
                        "expected at least 8 values: "
                        "[xdir_x, xdir_y, xdir_z, xlen, ydir_x, ydir_y, ydir_z, ylen]"
                    )
                    logger.error(msg)
                    print(msg, file=sys.stderr)
                    _write_error_output(msg)
                    return 1
                if ptype == 2 and prop.size < 1:
                    msg = (
                        f"Circular plane PLANE{idx} has prop size {prop.size}, "
                        "expected at least 1 value: [radius]"
                    )
                    logger.error(msg)
                    print(msg, file=sys.stderr)
                    _write_error_output(msg)
                    return 1

                cs.planes.append(PlaneConstraint(midpoint, normal, ptype, prop))
                constraints_manifest.append(
                    {"type": "Plane", "location": midpoint.tolist(), "orientation": normal.tolist()}
                )
                logger.debug(
                    "PLANE%d midpoint=%s normal=%s type=%d prop_size=%d prop=%s",
                    idx,
                    midpoint,
                    normal,
                    ptype,
                    int(prop.size),
                    prop,
                )

        if cs.total_cp == 0:
            msg = "Input JSON has no constraints (points, pins, lines, or planes)."
            logger.error(msg)
            print(msg, file=sys.stderr)
            _write_error_output(msg)
            return 1

        count_msgs = constraint_count_errors(cs)
        if count_msgs:
            msg = "Constraint count check failed:\n" + "\n".join(count_msgs)
            logger.error(msg)
            print(msg, file=sys.stderr)
            _write_error_output(msg)
            return 1

        _geom_min = 7.0 / 25.4 if units == "inches" else 7.0
        _geom_unit = "in" if units == "inches" else "mm"
        geom_msgs = geometry_size_warnings(cs, min_mm=_geom_min, unit_label=_geom_unit)
        if geom_msgs:
            msg = f"Geometry size check failed (recommended minimum {_geom_min:.4g} {_geom_unit} for line length / plane in-plane sizes):\n" + "\n".join(
                geom_msgs
            )
            if skip_geometry_check:
                logger.warning("%s (continuing because --skip-geometry-check was set)", msg.replace("\n", " | "))
            else:
                logger.error(msg)
                print(msg, file=sys.stderr)
                _write_error_output(msg)
                return 1

        try:
            detailed = analyze_constraints_detailed(cs, n_workers=n_workers, accelerator=accelerator)
        except Exception as exc:
            logger.exception("analyze_constraints_detailed failed: %s", exc)
            print(f"KST analysis failed (see log for details): {exc}", file=sys.stderr)
            _write_error_output(f"analyze_constraints_detailed failed: {exc}")
            return 1
        rating = detailed.rating

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            f.write("WTR\tMRR\tMTR\tTOR\n")
            f.write(
                "{}\t{}\t{}\t{}\n".format(rating.WTR, rating.MRR, rating.MTR, rating.TOR)
            )

        # MATLAB-style HTML report alongside the TSV/JSON outputs.
        mot_all = detailed.mot_all
        if mot_all.size:
            uniq_idx = np.unique(mot_all, axis=0, return_index=True)[1]
            mot_all_uniq = mot_all[uniq_idx, :]
        else:
            mot_all_uniq = np.empty((0, 10), dtype=float)
        html_f = result_open(input_path.stem, output_dir=output_path.parent)
        try:
            write_report(
                html_f,
                inputfile=input_path.stem,
                rating=detailed.rating,
                mot_all_uniq=mot_all_uniq,
                R_uniq=detailed.Ri,
                total_cp=int(detailed.Ri.shape[1]) if detailed.Ri.size else 0,
                no_mot=int(detailed.Ri.shape[0]) if detailed.Ri.size else 0,
                combo=detailed.combo,
                combo_proc=detailed.combo_proc,
            )
        finally:
            result_close(html_f)

        with detail_json_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "success": True,
                    "rating": {"WTR": rating.WTR, "MRR": rating.MRR, "MTR": rating.MTR, "TOR": rating.TOR},
                    # Constraint order matches ConstraintSet.to_matlab_style_arrays:
                    # points -> pins -> lines -> planes.
                    "constraints": constraints_manifest,
                    # mot_all columns are:
                    # [omu(3), mu(3), rho(3), h(1)] as returned by ScrewMotion.as_array().
                    "mot_all": detailed.mot_all.tolist(),
                    # Ri shape is (n_motions, n_constraints).
                    "Ri": detailed.Ri.tolist(),
                },
                f,
                indent=2,
            )

        logger.info(
            "Analysis complete: WTR=%.4f, MRR=%.4f, MTR=%.4f, TOR=%.4f",
            rating.WTR,
            rating.MRR,
            rating.MTR,
            rating.TOR,
        )
        print(
            f"Wrote {output_path} (WTR={rating.WTR:.4f}, MRR={rating.MRR:.4f}, MTR={rating.MTR:.4f}, TOR={rating.TOR:.4f})"
        )

        if use_cache and cache_hit_hash is not None and canonical_input is not None:
            try:
                html_path = output_path.parent / f"Result - {input_path.stem}.html"
                kst_cache.save_cached_outputs(
                    cache_hit_hash,
                    canonical_str=canonical_input,
                    output_tsv=output_path,
                    detail_json=detail_json_path,
                    html_path=html_path if html_path.is_file() else None,
                )
                logger.info("Cached result under %s", cache_hit_hash[:12])
            except Exception:
                logger.exception("Failed to write cache entry (non-fatal)")

        return 0
    except Exception as exc:
        msg = f"KST wizard analysis failed unexpectedly: {exc}"
        logger.exception(msg)
        print(msg, file=sys.stderr)
        _write_error_output(msg)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
