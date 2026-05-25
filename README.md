# KST Rating Tool

Python implementation of a Kinematic Screw Theory (KST) mechanical assembly
rating workflow, with command-line runners and a Fusion 360 add-in for preparing
constraint inputs from CAD geometry.

The library rates constraint configurations using:

- WTR: Weakest Total Resistance
- MRR: Mean Redundancy Ratio
- MTR: Mean Total Resistance
- TOR: Trade-Off Ratio

## Install

```bash
pip install -e ".[dev]"
```

Optional extras:

```bash
pip install -e ".[optimization]"
pip install -e ".[gpu]"
```

## Run Tests

```bash
pytest
```

Focused checks used during migration:

```bash
ruff check src tests scripts --select E9,F821,F822,F823
mypy src/kst_rating_tool
python fusion360_addin/build_bundle.py
```

## CLI Usage

Run one of the included benchmark cases:

```bash
python scripts/run_python_case.py 1
python scripts/run_python_case.py case1a_chair_height --full
```

Run analysis from a wizard/Fusion JSON file:

```bash
python scripts/run_wizard_analysis.py test_inputs/endcap_circular_plane.json results/endcap.tsv --skip-geometry-check
```

Run a wizard optimization sweep:

```bash
python scripts/run_wizard_optimization.py matlab_script/Input_files/generic_example_optimization.json results/optimization.tsv
```

## Fusion 360 Add-In

The Fusion add-in source is in `fusion360_addin/KstAnalysis/`. It provides
interactive constraint definition and writes JSON v2 inputs consumed by the
Python runners.

To build an installable bundle:

```bash
python fusion360_addin/build_bundle.py
```

Then copy `fusion360_addin/KstAnalysis.bundle/` to Fusion 360's ApplicationPlugins
directory.

## Repository Scope

This repository contains only the maintained Python backend, CLI runners,
tests, benchmark input fixtures, and Fusion 360 add-in. Thesis drafts, generated
evidence, CAD model binaries, and other CAD host prototypes are intentionally
excluded.
