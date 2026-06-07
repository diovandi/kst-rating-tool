from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import json

import numpy as np
import pytest

from kst_rating_tool import ConstraintSet, PointConstraint, analyze_constraints_detailed
from kst_rating_tool.optimization import optim_main_red, sens_analysis_orient, sens_analysis_pos
from kst_rating_tool.rating import rate_motset


def _small_constraints() -> ConstraintSet:
    pts = [
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.0, 0.0, 1.0),
    ]
    return ConstraintSet(
        points=[
            PointConstraint(position=np.array(p, dtype=float), normal=np.array([0.0, 0.0, 1.0], dtype=float))
            for p in pts
        ]
    )


def test_optim_main_red_smoke_runs():
    baseline = analyze_constraints_detailed(_small_constraints())
    wtr_all, cp_del_comb, wtr_chg, mrr_chg, mtr_chg, tor_chg = optim_main_red(baseline, no_red=1)
    assert wtr_all.size >= 1
    assert cp_del_comb.ndim == 2
    assert wtr_chg.shape[0] == wtr_all.shape[0]
    assert mrr_chg.shape[0] == wtr_all.shape[0]
    assert mtr_chg.shape[0] == wtr_all.shape[0]
    assert tor_chg.shape[0] == wtr_all.shape[0]


def test_sensitivity_smoke_runs():
    baseline = analyze_constraints_detailed(_small_constraints())
    sap = sens_analysis_pos(baseline, baseline.constraints, pert_dist=0.1, no_step=1)
    sao = sens_analysis_orient(baseline, baseline.constraints, pert_angle=5.0, no_step=1)
    assert len(sap) == 4
    assert len(sao) == 4
    assert sap[0].ndim == 3
    assert sao[0].ndim == 3


def test_rate_motset_supports_hoc_case_if_available():
    repo_root = Path(__file__).resolve().parent.parent
    case_path = repo_root / "matlab_script" / "Input_files" / "case3a_cover_leverage.m"
    if not case_path.is_file():
        return
    from kst_rating_tool.io_legacy import load_case_m_file

    cs = load_case_m_file(case_path)
    detailed = analyze_constraints_detailed(cs)
    if detailed.mot_half.shape[0] == 0:
        return
    combo_set = detailed.combo_proc[: min(3, detailed.combo_proc.shape[0]), 1:6].astype(int)
    mot_half = detailed.mot_half[: combo_set.shape[0], :]
    # case3a: CP indices 1..4, line 5..8, plane 9
    cp_set = np.array([5, 9], dtype=int)
    R = rate_motset(combo_set, mot_half, cp_set, cs, detailed.pts, detailed.max_d)
    assert R.shape == (2 * combo_set.shape[0], cp_set.size)
    assert np.isfinite(R).any() or np.isinf(R).any()


def test_run_wizard_optimization_script_smoke(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "run_wizard_optimization.py"
    in_json = repo_root / "matlab_script" / "Input_files" / "generic_example_optimization.json"
    if not script.is_file() or not in_json.is_file():
        return
    out_txt = tmp_path / "results_wizard_optim.txt"
    proc = subprocess.run(
        [sys.executable, str(script), str(in_json), str(out_txt)],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    text = out_txt.read_text(encoding="utf-8")
    assert "candidate\tWTR\tMRR\tMTR\tTOR" in text


def test_run_wizard_optimization_supports_pin_candidate(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "run_wizard_optimization.py"
    if not script.is_file():
        return
    payload = {
        "version": 1,
        "analysis_input": {
            "version": 2,
            "point_contacts": [
                [0, 0, 0, 0, 0, 1],
                [20, 0, 0, 0, 0, 1],
                [0, 20, 0, 0, 0, 1],
                [0, 0, 20, 0, 0, 1],
                [10, 10, 0, 0, 0, 1],
                [10, 0, 10, 0, 0, 1],
                [0, 10, 10, 0, 0, 1],
            ],
            "pins": [[5, 5, 0, 0, 1, 0]],
            "lines": [],
            "planes": [],
        },
        "optimization": {
            "modified_constraints": [{"type": "pin", "index": 1, "search_space": {"type": "line", "num_steps": 1}}],
            "candidate_matrix": [
                {
                    "type": "pin",
                    "index": 1,
                    "constraint_index": 8,
                    "candidates": [
                        [5, 5, 0, 0, 1, 0],
                        [6, 5, 0, 0, 1, 0],
                    ],
                }
            ],
        },
    }
    in_json = tmp_path / "optim_pin.json"
    out_txt = tmp_path / "results_wizard_optim_pin.txt"
    in_json.write_text(json.dumps(payload), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), str(in_json), str(out_txt)],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    lines = out_txt.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 3  # header + 2 candidates


def test_run_wizard_optimization_supports_mixed_candidate_product(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "run_wizard_optimization.py"
    if not script.is_file():
        return
    payload = {
        "version": 1,
        "analysis_input": {
            "version": 2,
            "point_contacts": [
                [0, 0, 0, 0, 0, 1],
                [20, 0, 0, 0, 0, 1],
                [0, 20, 0, 0, 0, 1],
                [0, 0, 20, 0, 0, 1],
                [10, 10, 0, 0, 0, 1],
                [10, 0, 10, 0, 0, 1],
                [0, 10, 10, 0, 0, 1],
            ],
            "pins": [[5, 5, 0, 0, 1, 0]],
            "lines": [],
            "planes": [],
        },
        "optimization": {
            "modified_constraints": [
                {"type": "point", "index": 1, "search_space": {"type": "discrete", "num_steps": 1}},
                {"type": "pin", "index": 1, "search_space": {"type": "discrete", "num_steps": 1}},
            ],
            "candidate_matrix": [
                {"type": "point", "index": 1, "constraint_index": 1, "candidates": [[0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1]]},
                {"type": "pin", "index": 1, "constraint_index": 8, "candidates": [[5, 5, 0, 0, 1, 0], [6, 5, 0, 0, 1, 0]]},
            ],
        },
    }
    in_json = tmp_path / "optim_mixed.json"
    out_txt = tmp_path / "results_wizard_optim_mixed.txt"
    in_json.write_text(json.dumps(payload), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), str(in_json), str(out_txt)],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    lines = out_txt.read_text(encoding="utf-8").strip().splitlines()
    # 2x2 Cartesian product + header
    assert len(lines) >= 5


def test_run_wizard_optimization_supports_hoc_line_and_plane_candidates(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "run_wizard_optimization.py"
    if not script.is_file():
        return
    payload = {
        "version": 1,
        "analysis_input": {
            "version": 2,
            "point_contacts": [
                [0, 0, 0, 0, 0, 1],
                [20, 0, 0, 0, 0, 1],
                [0, 20, 0, 0, 0, 1],
                [0, 0, 20, 0, 0, 1],
                [10, 10, 0, 0, 0, 1],
                [10, 0, 10, 0, 0, 1],
                [0, 10, 10, 0, 0, 1],
            ],
            "pins": [],
            "lines": [[10, 10, 0, 1, 0, 0, 0, 0, 1, 12]],
            "planes": [[0, 0, -5, 0, 0, 1, 2, 10]],
        },
        "optimization": {
            "modified_constraints": [
                {"type": "line", "index": 1, "search_space": {"type": "discrete", "num_steps": 1}},
                {"type": "plane", "index": 1, "search_space": {"type": "discrete", "num_steps": 1}},
            ],
            "candidate_matrix": [
                {
                    "type": "line",
                    "index": 1,
                    "constraint_index": 8,
                    "candidates": [
                        [10, 10, 0, 1, 0, 0, 0, 0, 1, 12],
                        [12, 10, 0, 1, 0, 0, 0, 0, 1, 12],
                    ],
                },
                {
                    "type": "plane",
                    "index": 1,
                    "constraint_index": 9,
                    "candidates": [
                        [0, 0, -5, 0, 0, 1, 2, 10],
                        [0, 0, -6, 0, 0, 1, 2, 10],
                    ],
                },
            ],
        },
    }
    in_json = tmp_path / "optim_hoc_mixed.json"
    out_txt = tmp_path / "results_wizard_optim_hoc.txt"
    in_json.write_text(json.dumps(payload), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), str(in_json), str(out_txt)],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    lines = out_txt.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 5  # header + 2x2 candidates


def test_wizard_unit_conversion_scales_optimization_payload():
    from kst_rating_tool.wizard_units import MM_TO_INCH, scale_wizard_payload

    payload = {
        "analysis_input": {
            "version": 2,
            "point_contacts": [[25.4, 50.8, 76.2, 0, 0, 1]],
            "pins": [[25.4, 0, 0, 0, 1, 0]],
            "lines": [[25.4, 0, 0, 1, 0, 0, 0, 0, 1, 50.8]],
            "planes": [[0, 0, 25.4, 0, 0, 1, 2, 50.8]],
        },
        "optimization": {
            "modified_constraints": [
                {
                    "type": "point",
                    "index": 1,
                    "search_space": {"type": "line", "origin": [25.4, 0, 0], "half_length": 50.8},
                }
            ],
            "groups": [
                {
                    "rev_type": "line",
                    "srch_spc": [25.4, 0, 0, 0, 1, 0, 50.8],
                    "search_space": {
                        "type": "line",
                        "origin": [0, 25.4, 0],
                        "direction": [0, 1, 0],
                        "half_length": 50.8,
                    },
                }
            ],
            "candidate_matrix": [
                {
                    "type": "line",
                    "index": 1,
                    "candidates": [[25.4, 0, 0, 1, 0, 0, 0, 0, 1, 50.8]],
                }
            ],
        },
    }

    scale_wizard_payload(payload, MM_TO_INCH)

    assert payload["analysis_input"]["point_contacts"][0][:3] == pytest.approx([1.0, 2.0, 3.0])
    assert payload["analysis_input"]["pins"][0][:3] == pytest.approx([1.0, 0.0, 0.0])
    assert payload["analysis_input"]["lines"][0][0] == pytest.approx(1.0)
    assert payload["analysis_input"]["lines"][0][9] == pytest.approx(2.0)
    assert payload["analysis_input"]["planes"][0][2] == pytest.approx(1.0)
    assert payload["analysis_input"]["planes"][0][7] == pytest.approx(2.0)
    assert payload["optimization"]["modified_constraints"][0]["search_space"]["origin"] == pytest.approx([1.0, 0.0, 0.0])
    assert payload["optimization"]["modified_constraints"][0]["search_space"]["half_length"] == pytest.approx(2.0)
    assert payload["optimization"]["groups"][0]["srch_spc"] == pytest.approx([1.0, 0.0, 0.0, 0, 1, 0, 2.0])
    assert payload["optimization"]["groups"][0]["search_space"]["origin"] == pytest.approx([0.0, 1.0, 0.0])
    assert payload["optimization"]["groups"][0]["search_space"]["half_length"] == pytest.approx(2.0)
    assert payload["optimization"]["candidate_matrix"][0]["candidates"][0][0] == pytest.approx(1.0)
    assert payload["optimization"]["candidate_matrix"][0]["candidates"][0][9] == pytest.approx(2.0)


def test_run_wizard_revision_script_smoke(tmp_path: Path):
    """CLI test for run_wizard_revision.py"""
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "run_wizard_revision.py"
    if not script.is_file():
        return

    payload = {
        "analysis_input": {
            "version": 2,
            "point_contacts": [
                [0, 0, 0, 0, 0, 1],
                [20, 0, 0, 0, 0, 1],
                [0, 20, 0, 0, 0, 1],
                [0, 0, 20, 0, 0, 1],
                [10, 10, 0, 0, 0, 1],
                [10, 0, 10, 0, 0, 1],
            ],
            "pins": [],
            "lines": [],
            "planes": [],
        },
        "optimization": {
            "no_step": 3,
            "groups": [
                {
                    "type": "point",
                    "index": 1,
                    "rev_type": "line",
                    "srch_spc": [0, 0, 0, 1, 0, 0, 5.0],
                }
            ],
        },
    }
    in_json = tmp_path / "revision.json"
    out_tsv = tmp_path / "revision_results.tsv"
    in_json.write_text(json.dumps(payload), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(script), str(in_json), str(out_tsv)],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    text = out_tsv.read_text(encoding="utf-8")
    assert "candidate\tWTR\tMRR\tMTR\tTOR\tx1" in text
    lines = text.strip().splitlines()
    assert len(lines) == 5  # header + no_step+1 = 4 grid points


def test_run_wizard_revision_grouped_cis_and_de_smoke(tmp_path: Path):
    """Grouped JSON should support mixed members and both fair CIS and DE."""
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "run_wizard_revision.py"
    if not script.is_file():
        return

    payload = {
        "analysis_input": {
            "version": 2,
            "point_contacts": [
                [0, 0, 0, 0, 0, 1],
                [20, 0, 0, 0, 0, 1],
                [0, 20, 0, 0, 0, 1],
                [0, 0, 20, 0, 0, 1],
                [10, 10, 0, 0, 0, 1],
                [10, 0, 10, 0, 0, 1],
            ],
            "pins": [[5, 5, 5, 0, 0, 1]],
            "lines": [],
            "planes": [],
        },
        "optimization": {
            "method": "cis",
            "objective": "WTR",
            "groups": [
                {
                    "name": "mixed group",
                    "members": [
                        {"type": "point", "index": 1},
                        {"type": "pin", "index": 1},
                    ],
                    "search_space": {
                        "type": "line",
                        "origin": [0, 0, 0],
                        "direction": [1, 0, 0],
                        "half_length": 5.0,
                        "steps": 1,
                    },
                }
            ],
            "de": {"max_eval": 8, "seed": 42},
        },
    }
    in_json = tmp_path / "grouped_revision.json"
    in_json.write_text(json.dumps(payload), encoding="utf-8")

    cis_tsv = tmp_path / "grouped_cis.tsv"
    proc = subprocess.run(
        [sys.executable, str(script), str(in_json), str(cis_tsv)],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    cis_lines = cis_tsv.read_text(encoding="utf-8").strip().splitlines()
    assert cis_lines[0].startswith("candidate\tWTR\tMRR\tMTR\tTOR\tx1")
    assert len(cis_lines) == 3  # header + two line-search endpoints

    de_tsv = tmp_path / "grouped_de.tsv"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            str(in_json),
            str(de_tsv),
            "--method",
            "de",
            "--max-eval",
            "8",
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    de_lines = de_tsv.read_text(encoding="utf-8").strip().splitlines()
    assert de_lines[0].startswith("candidate\tWTR\tMRR\tMTR\tTOR\tx1")
    assert len(de_lines) > 1
    assert (tmp_path / "grouped_de.tsv.progress").exists()


def test_run_wizard_revision_de_rejects_zero_dimension_revision(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "run_wizard_revision.py"
    if not script.is_file():
        return

    payload = {
        "analysis_input": {
            "version": 2,
            "point_contacts": [
                [0, 0, 0, 0, 0, 1],
                [20, 0, 0, 0, 0, 1],
                [0, 20, 0, 0, 0, 1],
                [0, 0, 20, 0, 0, 1],
                [10, 10, 0, 0, 0, 1],
                [10, 0, 10, 0, 0, 1],
            ],
            "pins": [],
            "lines": [],
            "planes": [],
        },
        "optimization": {
            "method": "de",
            "groups": [{"type": "point", "index": 1, "rev_type": "none"}],
        },
    }
    in_json = tmp_path / "none_revision.json"
    out_tsv = tmp_path / "none_revision.tsv"
    in_json.write_text(json.dumps(payload), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(script), str(in_json), str(out_tsv), "--method", "de"],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )

    assert proc.returncode == 1
    assert "requires at least one revision parameter" in proc.stderr
    assert not out_tsv.exists()


def test_plot_wizard_revision_handles_4d_result_shape(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "plot_wizard_revision.py"
    if not script.is_file():
        return

    tsv = tmp_path / "grouped_4d.tsv"
    tsv.write_text(
        "\n".join(
            [
                "candidate\tWTR\tMRR\tMTR\tTOR\tx1\tx2\tx3\tx4",
                "1\t2.0\t4.0\t100.0\t25.0\t-1\t-1\t-1\t-1",
                "2\t2.2\t4.1\t101.0\t24.6\t-1\t0\t0\t1",
                "3\t2.5\t4.4\t110.0\t25.0\t0\t1\t-1\t0",
                "4\t2.9\t4.6\t120.0\t26.1\t1\t1\t1\t1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "plots"
    proc = subprocess.run(
        [sys.executable, str(script), str(tsv), "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )

    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert (out_dir / "metrics_convergence.png").is_file()
    assert (out_dir / "pair_scatter_WTR.png").is_file()
    assert (out_dir / "plot_manifest.json").is_file()


def test_plot_wizard_revision_skips_surface_for_incomplete_duplicate_grid(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "plot_wizard_revision.py"
    if not script.is_file():
        return

    tsv = tmp_path / "duplicate_incomplete_2d.tsv"
    tsv.write_text(
        "\n".join(
            [
                "candidate\tWTR\tMRR\tMTR\tTOR\tx1\tx2",
                "1\t2.0\t4.0\t100.0\t25.0\t0\t0",
                "2\t2.1\t4.1\t101.0\t24.6\t0\t0",
                "3\t2.5\t4.4\t110.0\t25.0\t1\t0",
                "4\t2.9\t4.6\t120.0\t26.1\t1\t1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "plots"
    proc = subprocess.run(
        [sys.executable, str(script), str(tsv), "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )

    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert not (out_dir / "metrics_2d_surfaces.png").exists()
    assert (out_dir / "pair_scatter_WTR.png").is_file()


def test_run_sensitivity_analysis_script_smoke(tmp_path: Path):
    """CLI test for run_sensitivity_analysis.py"""
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "run_sensitivity_analysis.py"
    if not script.is_file():
        return

    payload = {
        "version": 2,
        "point_contacts": [
            [0, 0, 0, 0, 0, 1],
            [20, 0, 0, 0, 0, 1],
            [0, 20, 0, 0, 0, 1],
            [0, 0, 20, 0, 0, 1],
        ],
        "pins": [],
        "lines": [],
        "planes": [],
    }
    in_json = tmp_path / "sensitivity.json"
    out_tsv = tmp_path / "sensitivity_results.tsv"
    in_json.write_text(json.dumps(payload), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(script), str(in_json), "--mode", "pos", "--steps", "2", "--output", str(out_tsv)],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    text = out_tsv.read_text(encoding="utf-8")
    assert "idx\ttype\tlabel\tmax_WTR_chg" in text
    lines = text.strip().splitlines()
    assert len(lines) == 5  # header + 4 constraints
