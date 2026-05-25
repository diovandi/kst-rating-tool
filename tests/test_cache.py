"""Tests for the wizard analysis result cache."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kst_rating_tool import cache as kst_cache


# ---------------------------------------------------------------------------
# Canonicalization & hashing
# ---------------------------------------------------------------------------

def test_canonicalize_strips_unknown_keys():
    """Unknown keys should not affect the canonical form."""
    base = {
        "version": 2,
        "point_contacts": [[1.0, 2.0, 3.0, 0.0, 0.0, 1.0]],
        "pins": [],
        "lines": [],
        "planes": [],
    }
    extra = dict(base, output_path="/tmp/junk", timestamp="2026-04-26")
    assert kst_cache.canonicalize_input(base) == kst_cache.canonicalize_input(extra)


def test_canonicalize_robust_to_whitespace_in_input():
    """The input dict already lives in memory, but float-printing differences
    (e.g. JSON loaded from a pretty-printed vs minified file) must collapse."""
    a = {
        "version": 2,
        "point_contacts": [[0.1 + 0.2, 0.0, 0.0, 0.0, 0.0, 1.0]],
        "pins": [],
        "lines": [],
        "planes": [],
    }
    b = {
        "version": 2,
        "point_contacts": [[0.3, 0.0, 0.0, 0.0, 0.0, 1.0]],
        "pins": [],
        "lines": [],
        "planes": [],
    }
    assert kst_cache.canonicalize_input(a) == kst_cache.canonicalize_input(b)


def test_canonicalize_collapses_negative_zero():
    """-0.0 and 0.0 must produce the same canonical form."""
    a = {"version": 2, "point_contacts": [[-0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
         "pins": [], "lines": [], "planes": []}
    b = {"version": 2, "point_contacts": [[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
         "pins": [], "lines": [], "planes": []}
    assert kst_cache.canonicalize_input(a) == kst_cache.canonicalize_input(b)


def test_canonicalize_preserves_constraint_order():
    """Constraint order is semantically meaningful — reordering should change the hash."""
    a = {"version": 2, "pins": [], "lines": [], "planes": [],
         "point_contacts": [[1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                            [2.0, 0.0, 0.0, 0.0, 0.0, 1.0]]}
    b = {"version": 2, "pins": [], "lines": [], "planes": [],
         "point_contacts": [[2.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]]}
    assert kst_cache.canonicalize_input(a) != kst_cache.canonicalize_input(b)


def test_compute_hash_is_deterministic():
    canonical = '{"a":1}'
    h1 = kst_cache.compute_hash(canonical)
    h2 = kst_cache.compute_hash(canonical)
    assert h1 == h2
    assert len(h1) == 64  # SHA-256 hex


def test_compute_hash_differs_for_different_inputs():
    h1 = kst_cache.compute_hash('{"a":1}')
    h2 = kst_cache.compute_hash('{"a":2}')
    assert h1 != h2


# ---------------------------------------------------------------------------
# Cache hit/miss
# ---------------------------------------------------------------------------

def _make_outputs(tmp_path: Path, content: str = "stub") -> tuple[Path, Path, Path]:
    tsv = tmp_path / "results_wizard.txt"
    detail = tmp_path / "results_wizard_detailed.json"
    html = tmp_path / "Result - input.html"
    tsv.write_text(f"WTR\tMRR\tMTR\tTOR\n1.0\t2.0\t3.0\t4.0\n# {content}\n")
    detail.write_text(json.dumps({"success": True, "marker": content}))
    html.write_text(f"<html>{content}</html>")
    return tsv, detail, html


def test_save_then_load_roundtrip(tmp_path: Path):
    cache_root = tmp_path / "cache"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    tsv, detail, html = _make_outputs(out_dir, content="original")

    h = "0" * 64
    canonical = '{"hash":"placeholder"}'

    kst_cache.save_cached_outputs(
        h, canonical_str=canonical,
        output_tsv=tsv, detail_json=detail, html_path=html,
        cache_root=cache_root,
    )

    # Wipe the user-side outputs and load from cache
    target_dir = tmp_path / "fresh"
    target_dir.mkdir()
    target_tsv = target_dir / "results_wizard.txt"
    target_detail = target_dir / "results_wizard_detailed.json"
    target_html = target_dir / "Result - input.html"

    hit = kst_cache.load_cached_outputs(
        h, output_tsv=target_tsv, detail_json=target_detail,
        html_path=target_html, cache_root=cache_root,
    )
    assert hit is True
    assert target_tsv.read_text() == tsv.read_text()
    assert target_detail.read_text() == detail.read_text()
    assert target_html.read_text() == html.read_text()


def test_cache_miss_returns_false_and_does_not_create_files(tmp_path: Path):
    cache_root = tmp_path / "cache"
    target = tmp_path / "out" / "results_wizard.txt"
    detail = tmp_path / "out" / "results_wizard_detailed.json"

    hit = kst_cache.load_cached_outputs(
        "deadbeef" * 8, output_tsv=target, detail_json=detail,
        cache_root=cache_root,
    )
    assert hit is False
    # The function may or may not have created the parent dir on miss; the
    # contract is only that it does not produce stale output files.
    assert not target.exists()
    assert not detail.exists()


def test_clear_cache_removes_entries(tmp_path: Path):
    cache_root = tmp_path / "cache"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    tsv, detail, html = _make_outputs(out_dir)

    for h in ["a" * 64, "b" * 64, "c" * 64]:
        kst_cache.save_cached_outputs(
            h, canonical_str="{}", output_tsv=tsv, detail_json=detail,
            html_path=html, cache_root=cache_root,
        )
    assert sum(1 for _ in cache_root.iterdir()) == 3

    n = kst_cache.clear_cache(cache_root=cache_root)
    assert n == 3
    assert sum(1 for _ in cache_root.iterdir()) == 0


def test_clear_cache_on_missing_root_returns_zero(tmp_path: Path):
    n = kst_cache.clear_cache(cache_root=tmp_path / "does_not_exist")
    assert n == 0


# ---------------------------------------------------------------------------
# End-to-end via the wizard analysis script
# ---------------------------------------------------------------------------

@pytest.fixture
def isolated_cache_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Force the cache module to use a temp directory for the duration of one test."""
    root = tmp_path / "isolated_cache"
    monkeypatch.setattr(kst_cache, "default_cache_root", lambda: root)
    return root


def test_end_to_end_cache_hit_via_script(tmp_path: Path, isolated_cache_root: Path):
    """Run the wizard script twice on the same input; the second run hits the cache."""
    pytest.importorskip("numpy")

    # Use the existing endcap fixture (small but real)
    repo_root = Path(__file__).resolve().parent.parent
    fixture = repo_root / "test_inputs" / "endcap_circular_plane.json"
    if not fixture.is_file():
        pytest.skip(f"fixture missing: {fixture}")

    output_a = tmp_path / "run_a" / "results_wizard.txt"
    output_b = tmp_path / "run_b" / "results_wizard.txt"
    output_a.parent.mkdir(parents=True, exist_ok=True)
    output_b.parent.mkdir(parents=True, exist_ok=True)

    # Run #1 — cache miss
    import importlib.util
    script_path = repo_root / "scripts" / "run_wizard_analysis.py"
    spec = importlib.util.spec_from_file_location("run_wizard_analysis", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The script's logger is module-global; clear handlers between runs to
    # avoid stale FileHandlers pointing at deleted tmp dirs.
    import logging
    logging.getLogger("kst_wizard").handlers.clear()

    rc1 = module.main([
        "run_wizard_analysis.py",
        str(fixture),
        str(output_a),
        "--skip-geometry-check",
    ])
    assert rc1 == 0
    assert output_a.is_file()
    first_content = output_a.read_text()

    # Run #2 — same input, expect cache hit
    rc2 = module.main([
        "run_wizard_analysis.py",
        str(fixture),
        str(output_b),
        "--skip-geometry-check",
    ])
    assert rc2 == 0
    assert output_b.is_file()
    assert output_b.read_text() == first_content


def test_no_cache_flag_disables_cache(tmp_path: Path, isolated_cache_root: Path):
    """--no-cache must skip both the read and the write."""
    pytest.importorskip("numpy")

    repo_root = Path(__file__).resolve().parent.parent
    fixture = repo_root / "test_inputs" / "endcap_circular_plane.json"
    if not fixture.is_file():
        pytest.skip(f"fixture missing: {fixture}")

    output = tmp_path / "out" / "results_wizard.txt"
    output.parent.mkdir(parents=True, exist_ok=True)

    import importlib.util
    import logging
    logging.getLogger("kst_wizard").handlers.clear()
    script_path = repo_root / "scripts" / "run_wizard_analysis.py"
    spec = importlib.util.spec_from_file_location("run_wizard_analysis_noc", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rc = module.main([
        "run_wizard_analysis.py",
        str(fixture),
        str(output),
        "--skip-geometry-check",
        "--no-cache",
    ])
    assert rc == 0
    # No cache entry should have been created
    assert not isolated_cache_root.exists() or not any(isolated_cache_root.iterdir())
