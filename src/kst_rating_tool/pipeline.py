from __future__ import annotations

from dataclasses import dataclass, field
from multiprocessing import Pool
from typing import Dict, List, Set, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import null_space

from .combination import combo_preproc
from .constraints import ConstraintSet
from .input_wr import input_wr_compose
from .motion import ScrewMotion, rec_mot, specmot_row_to_screw
from .numeric_backend import BackendState, resolve_accelerator, should_fallback_torch_to_numpy
from .rating import RatingResults, aggregate_ratings
from .rating_batched import (
    rate_motion_all_constraints_batched_numpy,
    rate_motion_all_constraints_batched_torch,
)
from .react_wr import build_combo_wrench_batch, form_combo_wrench, react_wr_5_compose
from .utils import matlab_rank, matlab_rank_batched
from .wrench import WrenchSystem, cp_to_wrench


def _process_combo_chunk(
    args: Tuple[
        List[int],
        NDArray[np.int_],
        List[NDArray[np.float64]],
        NDArray[np.float64],
        float,
        ConstraintSet,
    ],
) -> List[Tuple[int, NDArray[np.float64], NDArray[np.float64]]]:  # R_two_rows (2, total_cp)
    """Process a chunk of combo rows; return (combo_i, mot_row, R_row) for rank-5 combos.
    Used by parallel analysis; no duplicate detection (done in main process).
    """
    combo_indices, combo_chunk, wr_all_list, pts, max_d, constraints = args
    cp, cpin, clin, cpln, cpln_prop = constraints.to_matlab_style_arrays()
    total_cp = constraints.total_cp
    out: List[Tuple[int, NDArray[np.float64], NDArray[np.float64]]] = []
    for idx, combo_row in zip(combo_indices, combo_chunk):
        W = form_combo_wrench(wr_all_list, combo_row)
        if W.size == 0:
            continue
        if matlab_rank(W) != 5:
            continue
        mot = rec_mot(W)
        mot_arr = mot.as_array().ravel()
        mot_arr = np.round(mot_arr * 1e4) / 1e4
        input_wr, _ = input_wr_compose(mot, pts, max_d)
        react_wr_5 = react_wr_5_compose(constraints, combo_row, mot.rho)
        rcp_pos, rcp_neg, rcpin, rclin_pos, rclin_neg, rcpln_pos, rcpln_neg = _rate_motion_all_constraints(
            mot_arr, react_wr_5, input_wr, cp, cpin, clin, cpln, cpln_prop
        )
        row_forward = np.hstack([rcp_pos, rcpin, rclin_pos, rcpln_pos])
        row_reverse = np.hstack([rcp_neg, rcpin, rclin_neg, rcpln_neg])
        R_two_rows = np.vstack([row_forward, row_reverse])
        out.append((idx, mot_arr, R_two_rows))
    return out


@dataclass
class DetailedAnalysisResult:
    """Result of full main_loop-style analysis for use by optimizers.

    Mirrors MATLAB globals: R, Ri, mot_half, mot_all, combo_proc, combo_dup_idx,
    no_mot_half, Rating_all.
    """
    R: NDArray[np.float64]
    Ri: NDArray[np.float64]
    mot_half: NDArray[np.float64]
    mot_all: NDArray[np.float64]
    combo_proc: NDArray[np.int_]
    combo_dup_idx: NDArray[np.int_]
    no_mot_half: int
    rating: RatingResults
    wr_all: List[NDArray[np.float64]]
    pts: NDArray[np.float64]
    max_d: float
    constraints: ConstraintSet
    combo: NDArray[np.int_]


def _rate_motion_all_constraints(
    mot_arr: NDArray[np.float64],
    react_wr_5: NDArray[np.float64],
    input_wr: NDArray[np.float64],
    cp: NDArray[np.float64],
    cpin: NDArray[np.float64],
    clin: NDArray[np.float64],
    cpln: NDArray[np.float64],
    cpln_prop: NDArray[np.float64],
    backend_state: BackendState | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Build one motion's Rcp_pos, Rcp_neg, Rcpin, Rclin_pos, Rclin_neg, Rcpln_pos, Rcpln_neg (match main_loop.m)."""
    if backend_state is not None and backend_state.kind == "torch":
        return rate_motion_all_constraints_batched_torch(
            mot_arr, react_wr_5, input_wr, cp, cpin, clin, cpln, cpln_prop, backend_state
        )
    return rate_motion_all_constraints_batched_numpy(
        mot_arr, react_wr_5, input_wr, cp, cpin, clin, cpln, cpln_prop
    )


def _rank_prefilter_combo(
    wr_all: List[NDArray[np.float64]],
    combo: NDArray[np.int_],
    backend_state: BackendState | None,
) -> NDArray[np.bool_]:
    """Return boolean mask of rank-5 combo rows using a single batched SVD call.

    Uses GPU SVD when *backend_state* is a CUDA/MPS torch device (not DirectML —
    ``svdvals`` falls back to CPU on DML, making torch slower than NumPy there).
    """
    if combo.size == 0:
        return np.zeros(0, dtype=bool)

    W_batch = build_combo_wrench_batch(wr_all, combo)

    if backend_state is not None and backend_state.kind == "torch":
        from .numeric_backend import is_directml_device
        from . import linalg_torch as _lt

        # Skip torch SVD for DirectML: linalg.svdvals falls back to CPU on DML,
        # making it slower than numpy's LAPACK path.
        if not is_directml_device(backend_state.device):
            t = backend_state.torch_module
            if t is not None:
                try:
                    Wt = t.as_tensor(W_batch, dtype=t.float64, device=backend_state.device)
                    ranks = _lt.matlab_rank_batched_torch(Wt)
                    return (ranks.cpu().numpy() == 5)
                except Exception:
                    pass  # fall through to NumPy

    return matlab_rank_batched(W_batch) == 5


def analyze_constraints(
    constraints: ConstraintSet,
    n_workers: int = 1,
    accelerator: str = "numpy",
    device: str | None = None,
) -> RatingResults:
    """High-level analysis pipeline for a fixed configuration.

    Mirrors main_loop.m and main.m: rates all constraint types (cp, cpin, clin, cpln),
    builds R = [Rcp Rcpin Rclin Rcpln], merges forward/reverse, unique motions, aggregate.

    Parameters
    ----------
    constraints
        Constraint set describing the assembly.
    n_workers
        Number of parallel workers for the combo loop (1 = sequential). Uses process-based
        parallelism; results are merged in combo order so output matches sequential run.
    accelerator
        ``numpy`` (default, batched CPU), ``torch`` (optional PyTorch on ``device``), or
        ``auto`` (prefers CUDA/MPS if available). Multiprocessing workers always use NumPy.
    device
        PyTorch device string when ``accelerator`` is ``torch`` (e.g. ``cuda``, ``cpu``).
    """

    backend_state: BackendState | None = None
    if n_workers is None or n_workers <= 1:
        try:
            st = resolve_accelerator(accelerator, device)
            if st.kind == "torch" and should_fallback_torch_to_numpy(
                st, (max(1, constraints.total_cp), 6, 6)
            ):
                backend_state = None
            else:
                backend_state = st if st.kind == "torch" else None
        except ImportError:
            backend_state = None

    wr_all_sys, pts, max_d = cp_to_wrench(constraints)
    wr_all: List[NDArray[np.float64]] = [w.as_array() for w in wr_all_sys]

    combo = combo_preproc(constraints)
    cp, cpin, clin, cpln, cpln_prop = constraints.to_matlab_style_arrays()
    no_cp, no_cpin, no_clin, no_cpln = cp.shape[0], cpin.shape[0], clin.shape[0], cpln.shape[0]
    total_cp = no_cp + no_cpin + no_clin + no_cpln

    # Batch rank pre-filter: one SVD call over all combos instead of per-combo rank checks.
    rank5_mask = _rank_prefilter_combo(wr_all, combo, backend_state)
    combo = combo[rank5_mask]

    mot_hold: List[NDArray[np.float64]] = []
    mot_seen = set()  # set of tuple(mot_arr) for O(1) duplicate checks
    Rcp_pos_rows: List[NDArray[np.float64]] = []
    Rcp_neg_rows: List[NDArray[np.float64]] = []
    Rcpin_rows: List[NDArray[np.float64]] = []
    Rclin_pos_rows: List[NDArray[np.float64]] = []
    Rclin_neg_rows: List[NDArray[np.float64]] = []
    Rcpln_pos_rows: List[NDArray[np.float64]] = []
    Rcpln_neg_rows: List[NDArray[np.float64]] = []

    if n_workers is not None and n_workers > 1:
        n_combo = combo.shape[0]
        chunk_size = max(1, (n_combo + n_workers - 1) // n_workers)
        chunks: List[Tuple[List[int], NDArray[np.int_]]] = []
        for s in range(0, n_combo, chunk_size):
            e = min(s + chunk_size, n_combo)
            chunks.append((list(range(s, e)), combo[s:e]))
        pool_args = [
            (indices, combo_chunk, wr_all, pts, max_d, constraints)
            for indices, combo_chunk in chunks
        ]
        with Pool(processes=n_workers) as pool:
            chunk_results = pool.map(_process_combo_chunk, pool_args)
        all_results: List[Tuple[int, NDArray[np.float64], NDArray[np.float64]]] = []
        for lst in chunk_results:
            all_results.extend(lst)
        all_results.sort(key=lambda x: x[0])
        for combo_i, mot_arr, R_two_rows in all_results:
            mot_row = mot_arr.reshape(1, -1)
            mot_tuple = tuple(mot_arr)
            if mot_tuple in mot_seen:
                continue
            mot_seen.add(mot_tuple)
            mot_hold.append(mot_row.ravel().copy())
            Rcp_pos_rows.append(R_two_rows[0, :no_cp])
            Rcp_neg_rows.append(R_two_rows[1, :no_cp])
            Rcpin_rows.append(R_two_rows[0, no_cp : no_cp + no_cpin])
            Rclin_pos_rows.append(R_two_rows[0, no_cp + no_cpin : no_cp + no_cpin + no_clin])
            Rclin_neg_rows.append(R_two_rows[1, no_cp + no_cpin : no_cp + no_cpin + no_clin])
            Rcpln_pos_rows.append(R_two_rows[0, no_cp + no_cpin + no_clin : total_cp])
            Rcpln_neg_rows.append(R_two_rows[1, no_cp + no_cpin + no_clin : total_cp])
    else:
        # Two-pass sequential path: collect unique motions first, then rate
        # them all in one batched call (see analyze_constraints_detailed).
        collected_mot: List[NDArray[np.float64]] = []
        collected_react: List[NDArray[np.float64]] = []
        collected_input: List[NDArray[np.float64]] = []
        for combo_row in combo:
            W = form_combo_wrench(wr_all, combo_row)
            if W.size == 0:
                continue
            mot = rec_mot(W)
            mot_arr = mot.as_array().ravel()
            mot_arr = np.round(mot_arr * 1e4) / 1e4
            mot_tuple = tuple(mot_arr)
            if mot_tuple in mot_seen:
                continue
            mot_seen.add(mot_tuple)
            mot_hold.append(mot_arr.copy())

            input_wr, _ = input_wr_compose(mot, pts, max_d)
            react_wr_5 = react_wr_5_compose(constraints, combo_row, mot.rho)
            collected_mot.append(mot_arr.copy())
            collected_react.append(react_wr_5)
            collected_input.append(input_wr)

        if collected_mot:
            from .rating_batched import rate_motion_set_batched

            Rcp_pos_arr, Rcp_neg_arr, Rcpin_arr, Rclin_pos_arr, Rclin_neg_arr, Rcpln_pos_arr, Rcpln_neg_arr = (
                rate_motion_set_batched(
                    collected_mot, collected_react, collected_input,
                    cp, cpin, clin, cpln, cpln_prop, state=backend_state,
                )
            )
            Rcp_pos_rows.extend(Rcp_pos_arr)
            Rcp_neg_rows.extend(Rcp_neg_arr)
            Rcpin_rows.extend(Rcpin_arr)
            Rclin_pos_rows.extend(Rclin_pos_arr)
            Rclin_neg_rows.extend(Rclin_neg_arr)
            Rcpln_pos_rows.extend(Rcpln_pos_arr)
            Rcpln_neg_rows.extend(Rcpln_neg_arr)

    if not mot_hold:
        R = np.full((1, max(1, total_cp)), np.inf, dtype=float)
        return aggregate_ratings(R)

    Rcp_pos = np.vstack(Rcp_pos_rows)
    Rcp_neg = np.vstack(Rcp_neg_rows)
    Rcpin_half = np.vstack(Rcpin_rows)
    Rclin_pos = np.vstack(Rclin_pos_rows)
    Rclin_neg = np.vstack(Rclin_neg_rows)
    Rcpln_pos = np.vstack(Rcpln_pos_rows)
    Rcpln_neg = np.vstack(Rcpln_neg_rows)
    Rcp = np.vstack([Rcp_pos, Rcp_neg])
    Rcpin = np.vstack([Rcpin_half, Rcpin_half])
    Rclin = np.vstack([Rclin_pos, Rclin_neg])
    Rcpln = np.vstack([Rcpln_pos, Rcpln_neg])
    R = np.hstack([Rcp, Rcpin, Rclin, Rcpln])

    mot_half = np.vstack(mot_hold)
    mot_half_rev = np.hstack([-mot_half[:, :6], mot_half[:, 6:]])
    mot_all = np.vstack([mot_half, mot_half_rev])
    mot_all = np.round(mot_all * 1e4) / 1e4

    # Match MATLAB unique(mot_all_org, 'rows'): keep first occurrence of each unique motion
    _, uniq_idx = np.unique(mot_all, axis=0, return_index=True)
    R_uniq = R[uniq_idx, :]
    return aggregate_ratings(R_uniq)


def analyze_constraints_gpu(
    constraints: ConstraintSet,
    device: str | None = None,
    n_workers: int = 1,
) -> RatingResults:
    """Same as ``analyze_constraints`` with ``accelerator='torch'`` (optional PyTorch)."""
    return analyze_constraints(constraints, n_workers=n_workers, accelerator="torch", device=device)


def analyze_constraints_detailed(
    constraints: ConstraintSet,
    n_workers: int = 1,
    accelerator: str = "numpy",
    device: str | None = None,
) -> DetailedAnalysisResult:
    """Full analysis returning R, mot_half, combo_proc, combo_dup_idx for optimizers.

    Same as analyze_constraints but also returns intermediate structures; rates all constraint types.

    Parameters
    ----------
    constraints
        Constraint set describing the assembly.
    n_workers
        Number of parallel workers for the combo loop (1 = sequential). Uses process-based
        parallelism; results are merged in combo order so output matches sequential run.
    accelerator
        Same as ``analyze_constraints``.
    device
        Same as ``analyze_constraints``.
    """
    backend_state: BackendState | None = None
    if n_workers is None or n_workers <= 1:
        try:
            st = resolve_accelerator(accelerator, device)
            if st.kind == "torch" and should_fallback_torch_to_numpy(
                st, (max(1, constraints.total_cp), 6, 6)
            ):
                backend_state = None
            else:
                backend_state = st if st.kind == "torch" else None
        except ImportError:
            backend_state = None

    wr_all_sys, pts, max_d = cp_to_wrench(constraints)
    wr_all_list: List[NDArray[np.float64]] = [w.as_array() for w in wr_all_sys]

    combo = combo_preproc(constraints)
    cp, cpin, clin, cpln, cpln_prop = constraints.to_matlab_style_arrays()
    no_cp, no_cpin, no_clin, no_cpln = cp.shape[0], cpin.shape[0], clin.shape[0], cpln.shape[0]
    total_cp = no_cp + no_cpin + no_clin + no_cpln

    combo_dup_idx = np.zeros(combo.shape[0], dtype=np.int_)

    # Batch rank pre-filter: one SVD call over all combos.
    rank5_mask = _rank_prefilter_combo(wr_all_list, combo, backend_state)
    rank5_orig_indices = np.where(rank5_mask)[0]  # maps filtered pos → original combo index
    combo_filt = combo[rank5_mask]

    mot_hold: List[NDArray[np.float64]] = []
    mot_map: dict[tuple[float, ...], int] = {}  # tuple(mot_arr) -> index in mot_hold
    Rcp_pos_rows: List[NDArray[np.float64]] = []
    Rcp_neg_rows: List[NDArray[np.float64]] = []
    Rcpin_rows: List[NDArray[np.float64]] = []
    Rclin_pos_rows: List[NDArray[np.float64]] = []
    Rclin_neg_rows: List[NDArray[np.float64]] = []
    Rcpln_pos_rows: List[NDArray[np.float64]] = []
    Rcpln_neg_rows: List[NDArray[np.float64]] = []
    combo_proc_indices: List[int] = []
    combo_proc_rows_list: List[NDArray[np.int_]] = []

    if n_workers is not None and n_workers > 1:
        n_combo = combo_filt.shape[0]
        chunk_size = max(1, (n_combo + n_workers - 1) // n_workers)
        chunks_d: List[Tuple[List[int], NDArray[np.int_]]] = []
        for s in range(0, n_combo, chunk_size):
            e = min(s + chunk_size, n_combo)
            # Pass original indices so combo_dup_idx is updated at the right positions.
            chunks_d.append((rank5_orig_indices[s:e].tolist(), combo_filt[s:e]))
        pool_args_d = [
            (indices, combo_chunk, wr_all_list, pts, max_d, constraints)
            for indices, combo_chunk in chunks_d
        ]
        with Pool(processes=n_workers) as pool:
            chunk_results_d = pool.map(_process_combo_chunk, pool_args_d)
        all_results_d: List[Tuple[int, NDArray[np.float64], NDArray[np.float64]]] = []
        for lst in chunk_results_d:
            all_results_d.extend(lst)
        all_results_d.sort(key=lambda x: x[0])
        for combo_i, mot_arr, R_two_rows in all_results_d:
            mot_row = mot_arr.reshape(1, -1)
            mot_tuple = tuple(mot_arr)
            if mot_tuple in mot_map:
                idx_existing = mot_map[mot_tuple]
                combo_dup_idx[combo_i] = idx_existing + 1
                continue
            combo_dup_idx[combo_i] = 0
            mot_map[mot_tuple] = len(mot_hold)
            mot_hold.append(mot_row.ravel().copy())
            combo_proc_rows_list.append(np.concatenate([[combo_i + 1], combo[combo_i]]).astype(np.int_))
            Rcp_pos_rows.append(R_two_rows[0, :no_cp])
            Rcp_neg_rows.append(R_two_rows[1, :no_cp])
            Rcpin_rows.append(R_two_rows[0, no_cp : no_cp + no_cpin])
            Rclin_pos_rows.append(R_two_rows[0, no_cp + no_cpin : no_cp + no_cpin + no_clin])
            Rclin_neg_rows.append(R_two_rows[1, no_cp + no_cpin : no_cp + no_cpin + no_clin])
            Rcpln_pos_rows.append(R_two_rows[0, no_cp + no_cpin + no_clin : total_cp])
            Rcpln_neg_rows.append(R_two_rows[1, no_cp + no_cpin + no_clin : total_cp])
    else:
        # Two-pass sequential path:
        # 1) Walk combos, dedup motions, collect (mot_arr, react_wr_5, input_wr) per unique motion.
        # 2) Rate the entire motion set in one batched call (rate_motion_set_batched).
        collected_mot: List[NDArray[np.float64]] = []
        collected_react: List[NDArray[np.float64]] = []
        collected_input: List[NDArray[np.float64]] = []
        for local_i, combo_row in enumerate(combo_filt):
            combo_i = int(rank5_orig_indices[local_i])
            W = form_combo_wrench(wr_all_list, combo_row)
            if W.size == 0:
                continue
            # No per-combo rank check — filtered by _rank_prefilter_combo above.
            mot = rec_mot(W)
            mot_arr = mot.as_array().ravel()
            mot_arr = np.round(mot_arr * 1e4) / 1e4
            mot_tuple = tuple(mot_arr)

            if mot_tuple in mot_map:
                idx_existing = mot_map[mot_tuple]
                combo_dup_idx[combo_i] = idx_existing + 1
                continue
            combo_dup_idx[combo_i] = 0
            mot_map[mot_tuple] = len(mot_hold)

            input_wr, _ = input_wr_compose(mot, pts, max_d)
            react_wr_5 = react_wr_5_compose(constraints, combo_row, mot.rho)

            collected_mot.append(mot_arr.copy())
            collected_react.append(react_wr_5)
            collected_input.append(input_wr)
            mot_hold.append(mot_arr.copy())
            combo_proc_indices.append(combo_i + 1)
            combo_proc_rows_list.append(combo_row.astype(np.int_))

        if collected_mot:
            from .rating_batched import rate_motion_set_batched

            Rcp_pos_arr, Rcp_neg_arr, Rcpin_arr, Rclin_pos_arr, Rclin_neg_arr, Rcpln_pos_arr, Rcpln_neg_arr = (
                rate_motion_set_batched(
                    collected_mot, collected_react, collected_input,
                    cp, cpin, clin, cpln, cpln_prop, state=backend_state,
                )
            )
            Rcp_pos_rows.extend(Rcp_pos_arr)
            Rcp_neg_rows.extend(Rcp_neg_arr)
            Rcpin_rows.extend(Rcpin_arr)
            Rclin_pos_rows.extend(Rclin_pos_arr)
            Rclin_neg_rows.extend(Rclin_neg_arr)
            Rcpln_pos_rows.extend(Rcpln_pos_arr)
            Rcpln_neg_rows.extend(Rcpln_neg_arr)

    if not mot_hold:
        R = np.full((1, max(1, total_cp)), np.inf, dtype=float)
        mot_half = np.empty((0, 10), dtype=float)
        combo_proc = np.empty((0, 6), dtype=np.int_)
        rating_res = aggregate_ratings(R)
        return DetailedAnalysisResult(
            R=R,
            Ri=rating_res.Ri,
            mot_half=mot_half,
            mot_all=np.empty((0, 10), dtype=float),
            combo_proc=combo_proc,
            combo_dup_idx=combo_dup_idx,
            no_mot_half=0,
            rating=rating_res,
            wr_all=wr_all_list,
            pts=pts,
            max_d=max_d,
            constraints=constraints,
            combo=combo,
        )

    Rcp_pos = np.vstack(Rcp_pos_rows)
    Rcp_neg = np.vstack(Rcp_neg_rows)
    Rcpin_half = np.vstack(Rcpin_rows)
    Rclin_pos = np.vstack(Rclin_pos_rows)
    Rclin_neg = np.vstack(Rclin_neg_rows)
    Rcpln_pos = np.vstack(Rcpln_pos_rows)
    Rcpln_neg = np.vstack(Rcpln_neg_rows)
    Rcp = np.vstack([Rcp_pos, Rcp_neg])
    Rcpin = np.vstack([Rcpin_half, Rcpin_half])
    Rclin = np.vstack([Rclin_pos, Rclin_neg])
    Rcpln = np.vstack([Rcpln_pos, Rcpln_neg])
    R = np.hstack([Rcp, Rcpin, Rclin, Rcpln])

    mot_half = np.vstack(mot_hold)
    mot_half_rev = np.hstack([-mot_half[:, :6], mot_half[:, 6:]])
    mot_all = np.vstack([mot_half, mot_half_rev])
    mot_all = np.round(mot_all * 1e4) / 1e4
    if combo_proc_rows_list and combo_proc_rows_list[0].shape[0] == combo.shape[1] + 1:
        # Parallel path stores [combo_index, combo_cols...] rows directly.
        combo_proc = np.vstack(combo_proc_rows_list).astype(np.int_, copy=False)
    elif combo_proc_indices:
        indices_arr = np.array(combo_proc_indices, dtype=np.int_).reshape(-1, 1)
        combos_arr = np.vstack(combo_proc_rows_list)
        combo_proc = np.hstack([indices_arr, combos_arr])
    else:
        combo_proc = np.empty((0, combo.shape[1] + 1), dtype=np.int_)

    # Match MATLAB unique(mot_all_org, 'rows'): first occurrence per unique motion
    _, uniq_idx = np.unique(mot_all, axis=0, return_index=True)
    R_uniq = R[uniq_idx, :]
    rating_res = aggregate_ratings(R_uniq)
    Ri_full = np.where(np.isfinite(R) & (R > 0), 1.0 / R, 0.0)
    Ri_full = np.round(Ri_full * 1e4) * 1e-4

    return DetailedAnalysisResult(
        R=R,
        Ri=Ri_full,
        mot_half=mot_half,
        mot_all=mot_all,
        combo_proc=combo_proc,
        combo_dup_idx=combo_dup_idx,
        no_mot_half=mot_half.shape[0],
        rating=rating_res,
        wr_all=wr_all_list,
        pts=pts,
        max_d=max_d,
        constraints=constraints,
        combo=combo,
    )


def run_main_loop(
    combo: NDArray[np.int_],
    wr_all: List[NDArray[np.float64]],
    constraints: ConstraintSet,
    pts: NDArray[np.float64],
    max_d: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Run main_loop on given combo and wr_all; return mot_half and R (forward+reverse, all constraint types)."""
    cp, cpin, clin, cpln, cpln_prop = constraints.to_matlab_style_arrays()
    total_cp = constraints.total_cp
    mot_hold: List[NDArray[np.float64]] = []
    Rcp_pos_rows: List[NDArray[np.float64]] = []
    Rcp_neg_rows: List[NDArray[np.float64]] = []
    Rcpin_rows: List[NDArray[np.float64]] = []
    Rclin_pos_rows: List[NDArray[np.float64]] = []
    Rclin_neg_rows: List[NDArray[np.float64]] = []
    Rcpln_pos_rows: List[NDArray[np.float64]] = []
    Rcpln_neg_rows: List[NDArray[np.float64]] = []

    rank5_mask = _rank_prefilter_combo(wr_all, combo, None)
    collected_mot: List[NDArray[np.float64]] = []
    collected_react: List[NDArray[np.float64]] = []
    collected_input: List[NDArray[np.float64]] = []
    for combo_row in combo[rank5_mask]:
        W = form_combo_wrench(wr_all, combo_row)
        if W.size == 0:
            continue
        mot = rec_mot(W)
        mot_arr = mot.as_array().ravel()
        input_wr, _ = input_wr_compose(mot, pts, max_d)
        react_wr_5 = react_wr_5_compose(constraints, combo_row, mot.rho)
        mot_hold.append(mot_arr)
        collected_mot.append(mot_arr.copy())
        collected_react.append(react_wr_5)
        collected_input.append(input_wr)

    if collected_mot:
        from .rating_batched import rate_motion_set_batched

        Rcp_pos_arr, Rcp_neg_arr, Rcpin_arr, Rclin_pos_arr, Rclin_neg_arr, Rcpln_pos_arr, Rcpln_neg_arr = (
            rate_motion_set_batched(
                collected_mot, collected_react, collected_input,
                cp, cpin, clin, cpln, cpln_prop, state=None,
            )
        )
        Rcp_pos_rows.extend(Rcp_pos_arr)
        Rcp_neg_rows.extend(Rcp_neg_arr)
        Rcpin_rows.extend(Rcpin_arr)
        Rclin_pos_rows.extend(Rclin_pos_arr)
        Rclin_neg_rows.extend(Rclin_neg_arr)
        Rcpln_pos_rows.extend(Rcpln_pos_arr)
        Rcpln_neg_rows.extend(Rcpln_neg_arr)

    if not mot_hold:
        return np.empty((0, 10), dtype=float), np.empty((0, max(1, total_cp)), dtype=float)
    mot_half = np.vstack(mot_hold)
    Rcp_pos = np.vstack(Rcp_pos_rows)
    Rcp_neg = np.vstack(Rcp_neg_rows)
    Rcpin_half = np.vstack(Rcpin_rows)
    Rclin_pos = np.vstack(Rclin_pos_rows)
    Rclin_neg = np.vstack(Rclin_neg_rows)
    Rcpln_pos = np.vstack(Rcpln_pos_rows)
    Rcpln_neg = np.vstack(Rcpln_neg_rows)
    Rcp = np.vstack([Rcp_pos, Rcp_neg])
    Rcpin = np.vstack([Rcpin_half, Rcpin_half])
    Rclin = np.vstack([Rclin_pos, Rclin_neg])
    Rcpln = np.vstack([Rcpln_pos, Rcpln_neg])
    R = np.hstack([Rcp, Rcpin, Rclin, Rcpln])
    return mot_half, R


@dataclass
class SpecmotResult:
    """Result of known-loading (specified motion) analysis. Mirrors MATLAB main_specmot_orig."""

    rating: RatingResults
    Ri: NDArray[np.float64]
    mot_proc: NDArray[np.float64]


def analyze_specified_motions(
    constraints: ConstraintSet,
    specmot: NDArray[np.float64],
) -> SpecmotResult:
    """Rate constraints for a set of specified screw motions (known loading).

    Mirrors MATLAB main_specmot_orig.m (option 6). Rates all constraint types (cp, cpin, clin, cpln).
    specmot: (n, 7) array, each row [omega_x, omega_y, omega_z, rho_x, rho_y, rho_z, h].
    """
    specmot = np.atleast_2d(specmot)
    if specmot.shape[1] != 7:
        raise ValueError("specmot must have 7 columns per row: omega(3), rho(3), h(1)")

    _, pts, max_d = cp_to_wrench(constraints)
    cp, cpin, clin, cpln, cpln_prop = constraints.to_matlab_style_arrays()

    Rcp_pos_rows: List[NDArray[np.float64]] = []
    Rcp_neg_rows: List[NDArray[np.float64]] = []
    Rcpin_rows: List[NDArray[np.float64]] = []
    Rclin_pos_rows: List[NDArray[np.float64]] = []
    Rclin_neg_rows: List[NDArray[np.float64]] = []
    Rcpln_pos_rows: List[NDArray[np.float64]] = []
    Rcpln_neg_rows: List[NDArray[np.float64]] = []

    for m in range(specmot.shape[0]):
        screw = specmot_row_to_screw(specmot[m, :])
        mot_arr = screw.as_array().ravel()
        rec_mot_mat = np.concatenate([screw.mu, screw.omu]).reshape(1, 6)
        ns = null_space(rec_mot_mat)
        pivot_wr = ns.T if ns.size else np.empty((0, 6), dtype=float)
        input_wr, _ = input_wr_compose(screw, pts, max_d)
        rcp_pos, rcp_neg, rcpin, rclin_pos, rclin_neg, rcpln_pos, rcpln_neg = _rate_motion_all_constraints(
            mot_arr, pivot_wr, input_wr, cp, cpin, clin, cpln, cpln_prop
        )
        Rcp_pos_rows.append(rcp_pos)
        Rcp_neg_rows.append(rcp_neg)
        Rcpin_rows.append(rcpin)
        Rclin_pos_rows.append(rclin_pos)
        Rclin_neg_rows.append(rclin_neg)
        Rcpln_pos_rows.append(rcpln_pos)
        Rcpln_neg_rows.append(rcpln_neg)

    Rcp_pos = np.vstack(Rcp_pos_rows)
    Rcp_neg = np.vstack(Rcp_neg_rows)
    Rcpin_half = np.vstack(Rcpin_rows)
    Rclin_pos = np.vstack(Rclin_pos_rows)
    Rclin_neg = np.vstack(Rclin_neg_rows)
    Rcpln_pos = np.vstack(Rcpln_pos_rows)
    Rcpln_neg = np.vstack(Rcpln_neg_rows)
    Rcp = np.vstack([Rcp_pos, Rcp_neg])
    Rcpin = np.vstack([Rcpin_half, Rcpin_half])
    Rclin = np.vstack([Rclin_pos, Rclin_neg])
    Rcpln = np.vstack([Rcpln_pos, Rcpln_neg])
    R = np.hstack([Rcp, Rcpin, Rclin, Rcpln])

    specmot_rev = np.hstack([-specmot[:, 0:3], specmot[:, 3:7]])
    mot_proc = np.vstack([specmot, specmot_rev])
    mot_proc_10 = np.zeros((mot_proc.shape[0], 10), dtype=float)
    for m in range(mot_proc.shape[0]):
        s = specmot_row_to_screw(mot_proc[m, :])
        mot_proc_10[m, :] = s.as_array().ravel()

    Ri = 1.0 / R
    Ri[np.isinf(Ri)] = 0.0
    Ri[np.isnan(Ri)] = 0.0
    Ri = np.round(Ri * 1e4) * 1e-4
    rating_res = aggregate_ratings(R)
    return SpecmotResult(rating=rating_res, Ri=Ri, mot_proc=mot_proc_10)

