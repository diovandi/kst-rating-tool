#!/usr/bin/env python3
"""Generate Fusion grouped-optimization result plots.

The Fusion add-in runs this script in system Python because Fusion's embedded
Python does not ship with NumPy/Matplotlib. Input is the TSV produced by
``run_wizard_revision.py``:

    candidate | WTR | MRR | MTR | TOR | x1 [x2 ...]
"""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations, product
from pathlib import Path
import sys


METRICS = ("WTR", "MRR", "MTR", "TOR")


def _read_tsv(path: Path) -> tuple[list[dict[str, float]], list[str]]:
    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not reader.fieldnames:
            return [], []
        x_cols = sorted(
            [name for name in reader.fieldnames if name.startswith("x")],
            key=lambda name: int(name[1:]) if name[1:].isdigit() else 0,
        )
        for raw in reader:
            try:
                row = {
                    "candidate": float(raw.get("candidate") or len(rows) + 1),
                    "WTR": float(raw["WTR"]),
                    "MRR": float(raw["MRR"]),
                    "MTR": float(raw["MTR"]),
                    "TOR": float(raw["TOR"]),
                }
                for col in x_cols:
                    row[col] = float(raw[col])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append(row)
    return rows, x_cols


def _is_regular_grid(rows: list[dict[str, float]], x_cols: list[str]) -> bool:
    if not rows or not x_cols:
        return False
    axes = [{round(row[col], 8) for row in rows} for col in x_cols]
    expected_count = 1
    for values in axes:
        expected_count *= len(values)
    coords = {tuple(round(row[col], 8) for col in x_cols) for row in rows}
    if len(coords) != len(rows) or expected_count != len(rows):
        return False
    return all(tuple(values) in coords for values in product(*axes))


def _best_so_far(values):
    best = []
    current = None
    for value in values:
        current = value if current is None else max(current, value)
        best.append(current)
    return best


def _save_convergence(rows, out_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    evals = list(range(1, len(rows) + 1))
    for ax, metric in zip(axes.ravel(), METRICS):
        values = [row[metric] for row in rows]
        ax.plot(evals, values, color="#6d6d6d", linewidth=0.8, alpha=0.65, label="sample")
        ax.plot(evals, _best_so_far(values), color="#0b7fab", linewidth=1.8, label="best so far")
        ax.set_title(metric)
        ax.set_xlabel("Evaluation")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)
    path = out_dir / "metrics_convergence.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _save_1d_metrics(rows, x_col: str, out_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sorted_rows = sorted(rows, key=lambda row: row[x_col])
    x = [row[x_col] for row in sorted_rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, metric in zip(axes.ravel(), METRICS):
        y = [row[metric] for row in sorted_rows]
        ax.plot(x, y, marker="o", linewidth=1.4, markersize=3)
        ax.set_title(metric)
        ax.set_xlabel(x_col)
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.25)
    path = out_dir / "metrics_vs_x1.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _save_2d_surfaces(rows, x_cols: list[str], out_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    x_col, y_col = x_cols[:2]
    x_vals = sorted({row[x_col] for row in rows})
    y_vals = sorted({row[y_col] for row in rows})
    index = {(row[x_col], row[y_col]): row for row in rows}
    if any((x, y) not in index for y in y_vals for x in x_vals):
        raise ValueError("Cannot draw a 2D surface because the grid has missing points.")
    X, Y = np.meshgrid(x_vals, y_vals)

    fig = plt.figure(figsize=(12, 9), constrained_layout=True)
    for idx, metric in enumerate(METRICS, start=1):
        ax = fig.add_subplot(2, 2, idx, projection="3d")
        Z = np.array([[index[(x, y)][metric] for x in x_vals] for y in y_vals])
        ax.plot_surface(X, Y, Z, cmap="cool", linewidth=0, antialiased=True, alpha=0.92)
        ax.set_title(metric)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_zlabel(metric)
    path = out_dir / "metrics_2d_surfaces.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _save_pair_scatter(rows, x_cols: list[str], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = list(combinations(x_cols, 2))
    if not pairs:
        return []
    paths: list[Path] = []
    ncols = 3 if len(pairs) >= 3 else len(pairs)
    nrows = (len(pairs) + ncols - 1) // ncols
    for metric in METRICS:
        fig = plt.figure(figsize=(5.0 * ncols, 4.2 * nrows), constrained_layout=True)
        values = [row[metric] for row in rows]
        for idx, (x_col, y_col) in enumerate(pairs, start=1):
            ax = fig.add_subplot(nrows, ncols, idx, projection="3d")
            xs = [row[x_col] for row in rows]
            ys = [row[y_col] for row in rows]
            sc = ax.scatter(xs, ys, values, c=values, cmap="cool", s=16, alpha=0.78)
            ax.set_title(f"{metric}: {x_col} vs {y_col}")
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_zlabel(metric)
            fig.colorbar(sc, ax=ax, shrink=0.65, pad=0.08)
        path = out_dir / f"pair_scatter_{metric}.png"
        fig.savefig(path, dpi=170)
        plt.close(fig)
        paths.append(path)
    return paths


def _write_manifest(out_dir: Path, source_tsv: Path, plan_json: Path | None, plots: list[Path], rows, x_cols):
    best = max(rows, key=lambda row: row["WTR"]) if rows else None
    manifest = {
        "source_tsv": str(source_tsv),
        "plan_json": str(plan_json) if plan_json else None,
        "evaluations": len(rows),
        "dimensions": len(x_cols),
        "x_columns": x_cols,
        "best_WTR": best,
        "plots": [str(path) for path in plots],
    }
    with (out_dir / "plot_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Plot Fusion grouped optimization results.")
    parser.add_argument("results_tsv", help="TSV produced by run_wizard_revision.py")
    parser.add_argument("--output-dir", default=None, help="Directory for generated plots")
    parser.add_argument("--plan-json", default=None, help="Optional optimization plan JSON")
    args = parser.parse_args(argv[1:])

    tsv_path = Path(args.results_tsv).resolve()
    if not tsv_path.is_file():
        print(f"ERROR: results TSV not found: {tsv_path}", file=sys.stderr)
        return 1
    out_dir = Path(args.output_dir).resolve() if args.output_dir else tsv_path.with_suffix("")
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_json = Path(args.plan_json).resolve() if args.plan_json else None

    rows, x_cols = _read_tsv(tsv_path)
    if not rows:
        print(f"ERROR: no result rows found in {tsv_path}", file=sys.stderr)
        return 1

    plots = [_save_convergence(rows, out_dir)]
    if len(x_cols) == 1:
        plots.append(_save_1d_metrics(rows, x_cols[0], out_dir))
    elif len(x_cols) == 2 and _is_regular_grid(rows, x_cols):
        plots.append(_save_2d_surfaces(rows, x_cols, out_dir))
        plots.extend(_save_pair_scatter(rows, x_cols, out_dir))
    elif len(x_cols) >= 2:
        plots.extend(_save_pair_scatter(rows, x_cols, out_dir))

    _write_manifest(out_dir, tsv_path, plan_json, plots, rows, x_cols)
    print(f"Wrote {len(plots)} plot file(s) to {out_dir}")
    for path in plots:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
