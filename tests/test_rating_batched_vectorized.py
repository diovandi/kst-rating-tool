"""Parity tests for the vectorized non-CP batched rating implementations.

These cover the new ``_rate_cpin_batch_vectorized``, ``_rate_clin_batch_vectorized``,
and ``_rate_cpln_batch_vectorized`` paths added to ``rating_batched.py``. The
canonical reference is the scalar implementation in ``rating.py`` looped per
constraint; the vectorized output must be bit-identical (atol=1e-12) when
``react_wr_5`` has the canonical 5-row shape.
"""

from __future__ import annotations

import numpy as np
import pytest

from kst_rating_tool.rating import rate_cpin, rate_clin, rate_cpln1, rate_cpln2
from kst_rating_tool.rating_batched import (
    _rate_cpin_batch_vectorized,
    _rate_clin_batch_vectorized,
    _rate_cpln_batch_vectorized,
)


# ---------------------------------------------------------------------------
# Synthetic motion / wrench fixtures
# ---------------------------------------------------------------------------

def _motion(omu, muu, rho, h):
    return np.array([*omu, *muu, *rho, h], dtype=float)


def _react_wr_5(seed: int = 0) -> np.ndarray:
    """A 5-row, full-rank wrench bundle suitable for the rank-6 systems."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(5, 6))


def _input_wr(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(6,))


# ---------------------------------------------------------------------------
# CPIN
# ---------------------------------------------------------------------------

class TestCpinBatchVectorized:
    def test_empty(self):
        mot = _motion([1, 0, 0], [0, 0, 0], [0, 0, 0], 0.5)
        rw = _react_wr_5()
        b = _input_wr()
        out = _rate_cpin_batch_vectorized(mot, rw, b, np.zeros((0, 6)))
        assert out.shape == (0,)

    def test_matches_scalar_h_finite(self):
        mot = _motion([1, 0, 0], [0, 0, 0], [0, 0, 0], 0.5)
        rw = _react_wr_5()
        b = _input_wr()
        cpin = np.array([
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [2.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [-1.0, 2.0, 0.5, 1.0, 0.0, 0.0],
        ], dtype=float)
        scalar = np.array([rate_cpin(mot, rw, b, cpin[i]) for i in range(cpin.shape[0])])
        batch = _rate_cpin_batch_vectorized(mot, rw, b, cpin)
        np.testing.assert_allclose(batch, scalar, atol=1e-12, rtol=0)

    def test_matches_scalar_h_inf(self):
        mot = _motion([1, 0, 0], [0, 1, 0], [0, 0, 0], float("inf"))
        rw = _react_wr_5(seed=2)
        b = _input_wr(seed=3)
        cpin = np.array([
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        ], dtype=float)
        scalar = np.array([rate_cpin(mot, rw, b, cpin[i]) for i in range(cpin.shape[0])])
        batch = _rate_cpin_batch_vectorized(mot, rw, b, cpin)
        np.testing.assert_allclose(batch, scalar, atol=1e-12, rtol=0)

    def test_degenerate_const_dir_returns_inf(self):
        # Pin where line_action is parallel to the normal → const_dir = 0
        mot = _motion([0, 0, 1], [0, 0, 0], [0, 0, 0], 0.0)
        rw = _react_wr_5()
        b = _input_wr()
        # cpin_normal aligned with omu → const_dir collapses
        cpin = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=float)
        scalar = np.array([rate_cpin(mot, rw, b, cpin[i]) for i in range(cpin.shape[0])])
        batch = _rate_cpin_batch_vectorized(mot, rw, b, cpin)
        np.testing.assert_allclose(batch, scalar, atol=1e-12, rtol=0)


# ---------------------------------------------------------------------------
# CLIN
# ---------------------------------------------------------------------------

class TestClinBatchVectorized:
    def test_empty(self):
        mot = _motion([1, 0, 0], [0, 0, 0], [0, 0, 0], 0.5)
        rw = _react_wr_5()
        b = _input_wr()
        Rpos, Rneg = _rate_clin_batch_vectorized(mot, rw, b, np.zeros((0, 10)))
        assert Rpos.shape == (0,)
        assert Rneg.shape == (0,)

    def test_matches_scalar(self):
        mot = _motion([1, 0, 0], [0, 0, 0], [0, 0, 0], 0.5)
        rw = _react_wr_5(seed=4)
        b = _input_wr(seed=5)
        clin = np.array([
            # [center(3), line_dir(3), normal(3), length]
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0],
            [0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 3.0],
            [-1.0, 0.5, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.5],
        ], dtype=float)
        scalar_pos = np.empty(clin.shape[0])
        scalar_neg = np.empty(clin.shape[0])
        for i in range(clin.shape[0]):
            scalar_pos[i], scalar_neg[i] = rate_clin(mot, rw, b, clin[i])
        Rpos, Rneg = _rate_clin_batch_vectorized(mot, rw, b, clin)
        np.testing.assert_allclose(Rpos, scalar_pos, atol=1e-12, rtol=0)
        np.testing.assert_allclose(Rneg, scalar_neg, atol=1e-12, rtol=0)


# ---------------------------------------------------------------------------
# CPLN (rectangular + circular split)
# ---------------------------------------------------------------------------

class TestCplnBatchVectorized:
    def test_empty(self):
        mot = _motion([1, 0, 0], [0, 0, 0], [0, 0, 0], 0.5)
        rw = _react_wr_5()
        b = _input_wr()
        Rpos, Rneg = _rate_cpln_batch_vectorized(
            mot, rw, b, np.zeros((0, 7)), np.zeros((0, 8))
        )
        assert Rpos.shape == (0,)
        assert Rneg.shape == (0,)

    def test_rect_only_matches_scalar(self):
        mot = _motion([1, 0, 0], [0, 0, 0], [0, 0, 0], 0.5)
        rw = _react_wr_5(seed=6)
        b = _input_wr(seed=7)
        cpln = np.array([
            # [ctr(3), normal(3), ptype(=1)]
            [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1],
            [-1.0, 0.5, 0.0, 0.0, 1.0, 0.0, 1],
        ], dtype=float)
        prop = np.array([
            # [width_dir(3), width, height_dir(3), height]
            [1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.5, 1.0, 0.0, 0.0, 0.5],
        ], dtype=float)
        scalar_pos = np.empty(cpln.shape[0])
        scalar_neg = np.empty(cpln.shape[0])
        for i in range(cpln.shape[0]):
            scalar_pos[i], scalar_neg[i] = rate_cpln1(mot, rw, b, cpln[i], prop[i])
        Rpos, Rneg = _rate_cpln_batch_vectorized(mot, rw, b, cpln, prop)
        np.testing.assert_allclose(Rpos, scalar_pos, atol=1e-12, rtol=0)
        np.testing.assert_allclose(Rneg, scalar_neg, atol=1e-12, rtol=0)

    def test_circ_only_matches_scalar(self):
        mot = _motion([1, 0, 0], [0, 0, 0], [0, 0, 0], 0.5)
        rw = _react_wr_5(seed=8)
        b = _input_wr(seed=9)
        cpln = np.array([
            [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2],
            [-1.0, 0.5, 1.0, 1.0, 0.0, 0.0, 2],
        ], dtype=float)
        prop = np.array([[1.5], [0.7]], dtype=float)
        scalar_pos = np.empty(cpln.shape[0])
        scalar_neg = np.empty(cpln.shape[0])
        for i in range(cpln.shape[0]):
            scalar_pos[i], scalar_neg[i] = rate_cpln2(mot, rw, b, cpln[i], prop[i])
        Rpos, Rneg = _rate_cpln_batch_vectorized(mot, rw, b, cpln, prop)
        np.testing.assert_allclose(Rpos, scalar_pos, atol=1e-12, rtol=0)
        np.testing.assert_allclose(Rneg, scalar_neg, atol=1e-12, rtol=0)

    def test_mixed_ptype_matches_scalar(self):
        """Rect and circular planes interleaved must each map to the right kernel."""
        mot = _motion([0, 1, 0], [0, 0, 0], [0, 0, 0], 0.3)
        rw = _react_wr_5(seed=10)
        b = _input_wr(seed=11)
        cpln = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1],
            [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2],
            [-1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1],
        ], dtype=float)
        # prop is padded to width 8 (rectangular layout); circular kernel only reads col 0.
        prop = np.array([
            [1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0],
            [1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.5, 1.0, 0.0, 0.0, 0.5],
        ], dtype=float)
        scalar_pos = np.empty(cpln.shape[0])
        scalar_neg = np.empty(cpln.shape[0])
        for i in range(cpln.shape[0]):
            ptype = int(cpln[i, 6])
            kernel = rate_cpln2 if ptype == 2 else rate_cpln1
            scalar_pos[i], scalar_neg[i] = kernel(mot, rw, b, cpln[i], prop[i])
        Rpos, Rneg = _rate_cpln_batch_vectorized(mot, rw, b, cpln, prop)
        np.testing.assert_allclose(Rpos, scalar_pos, atol=1e-12, rtol=0)
        np.testing.assert_allclose(Rneg, scalar_neg, atol=1e-12, rtol=0)


# ---------------------------------------------------------------------------
# HOC (non-5-row react_wr_5) fallback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k_rw", [4, 6, 7])
def test_cpin_hoc_fallback_matches_scalar(k_rw):
    """When react_wr_5 has != 5 rows, the vectorized path must defer to the scalar one."""
    mot = _motion([1, 0, 0], [0, 0, 0], [0, 0, 0], 0.5)
    rng = np.random.default_rng(123)
    rw = rng.normal(size=(k_rw, 6))
    b = rng.normal(size=(6,))
    cpin = np.array([
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [2.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    ], dtype=float)
    scalar = np.array([rate_cpin(mot, rw, b, cpin[i]) for i in range(cpin.shape[0])])
    batch = _rate_cpin_batch_vectorized(mot, rw, b, cpin)
    np.testing.assert_allclose(batch, scalar, atol=1e-12, rtol=0)

# ---------------------------------------------------------------------------
# Motion-batched API parity (rate_motion_set_batched).
# Each test compares the new motion-batched output against per-motion
# rate_motion_all_constraints_batched_numpy reference for the same motions.
# ---------------------------------------------------------------------------

from kst_rating_tool.rating_batched import (
    rate_motion_all_constraints_batched_numpy,
    rate_motion_set_batched,
)


def _build_motion_set_inputs(case_path):
    """Helper: load case, run analysis, return aligned (mot_arr, react_wr_5, input_wr) lists."""
    from kst_rating_tool.io_legacy import load_case_m_file
    from kst_rating_tool import analyze_constraints_detailed
    from kst_rating_tool.react_wr import react_wr_5_compose
    from kst_rating_tool.input_wr import input_wr_compose
    from kst_rating_tool.motion import ScrewMotion
    from kst_rating_tool.wrench import cp_to_wrench

    cs = load_case_m_file(case_path)
    det = analyze_constraints_detailed(cs)
    cp, cpin, clin, cpln, cpln_prop = cs.to_matlab_style_arrays()
    _, pts, max_d = cp_to_wrench(cs)

    mots, reacts, inputs = [], [], []
    for i in range(det.mot_half.shape[0]):
        combo_row = det.combo_proc[i, 1:]
        mot_arr = det.mot_half[i]
        mot = ScrewMotion(omu=mot_arr[0:3], mu=mot_arr[3:6], rho=mot_arr[6:9], h=float(mot_arr[9]))
        rw = react_wr_5_compose(cs, combo_row, mot.rho)
        iw, _ = input_wr_compose(mot, pts, max_d)
        mots.append(mot_arr); reacts.append(rw); inputs.append(iw)
    return cs, mots, reacts, inputs, (cp, cpin, clin, cpln, cpln_prop)


@pytest.mark.parametrize(
    "case_path",
    [
        "matlab_script/Input_files/case1a_chair_height.m",
        "matlab_script/Input_files/case3a_cover_leverage.m",
        "matlab_script/Input_files/case5a_printer_4screws_orient.m",
    ],
)
def test_rate_motion_set_batched_parity(case_path):
    """rate_motion_set_batched must be bit-identical to per-motion calls."""
    cs, mots, reacts, inputs, (cp, cpin, clin, cpln, cpln_prop) = (
        _build_motion_set_inputs(case_path)
    )
    n = len(mots)

    # Per-motion reference
    ref = [[] for _ in range(7)]
    for i in range(n):
        out = rate_motion_all_constraints_batched_numpy(
            mots[i], reacts[i], inputs[i], cp, cpin, clin, cpln, cpln_prop,
        )
        for j, arr in enumerate(out):
            ref[j].append(arr)
    ref = [np.vstack(rows) if rows[0].size > 0 else np.zeros((n, 0)) for rows in ref]

    out = rate_motion_set_batched(
        mots, reacts, inputs, cp, cpin, clin, cpln, cpln_prop, state=None,
    )

    for r, b in zip(ref, out):
        if r.size == 0:
            continue
        # Inf parity must be exact.
        np.testing.assert_array_equal(np.isfinite(r), np.isfinite(b))
        finite_mask = np.isfinite(r) & np.isfinite(b)
        np.testing.assert_allclose(r[finite_mask], b[finite_mask], atol=1e-12, rtol=0)


def test_rate_motion_set_batched_empty():
    """Empty motion list returns 7 empty (0, N_*) arrays."""
    cp = np.zeros((3, 6), dtype=float)
    cpin = np.zeros((0, 6), dtype=float)
    clin = np.zeros((0, 10), dtype=float)
    cpln = np.zeros((0, 7), dtype=float)
    cpln_prop = np.zeros((0, 8), dtype=float)
    out = rate_motion_set_batched([], [], [], cp, cpin, clin, cpln, cpln_prop)
    for arr, expected_n in zip(out, [3, 3, 0, 0, 0, 0, 0]):
        assert arr.shape == (0, expected_n)

