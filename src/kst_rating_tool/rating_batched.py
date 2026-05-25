"""Batched constraint rating (vectorized NumPy / optional PyTorch).

Mirrors ``rating._rate_motion_all_constraints`` outputs for one motion.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .numeric_backend import BackendState
from .utils import matlab_rank_batched


def _solve_last_components_batched(
    react_wr_5: NDArray[np.float64],
    wr_set: NDArray[np.float64],
    input_wr: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Batched rank-6 solve returning the last component of each solution.

    Parameters
    ----------
    react_wr_5
        ``(5, 6)`` shared rows.
    wr_set
        ``(N, M, 6)`` per-constraint wrenches; for each (n, m) pair the
        system is ``stacked = vstack([react_wr_5, wr_set[n, m]])``,
        ``react_wr = stacked.T`` (i.e. columns = wrenches), then solve
        ``react_wr @ x = input_wr`` and return ``x[-1]``.
    input_wr
        ``(6,)`` right-hand side.

    Returns
    -------
    NDArray[np.float64]
        Shape ``(N, M)``. ``inf`` where the rank check fails, the matrix is
        singular, or any input is non-finite — matching the scalar reference.
    """
    if wr_set.size == 0:
        return np.zeros(wr_set.shape[:-1], dtype=np.float64)

    N, M, _ = wr_set.shape
    # Stack react_wr_5 (broadcast) with each wrench → (N, M, 6, 6) where each
    # row is a wrench. Then transpose so columns are wrenches: react_wr @ x = b.
    rw = np.broadcast_to(react_wr_5[None, None, :, :], (N, M, 5, 6))
    stacked = np.concatenate([rw, wr_set[:, :, None, :]], axis=2)  # (N, M, 6, 6)
    flat = stacked.reshape(N * M, 6, 6)
    ranks = matlab_rank_batched(flat).reshape(N, M)

    react_wr = np.transpose(stacked, (0, 1, 3, 2))  # (N, M, 6, 6) cols=wrenches
    b = np.asarray(input_wr, dtype=np.float64).reshape(6)
    finite_b = np.all(np.isfinite(b))
    finite_A = np.isfinite(react_wr).all(axis=(2, 3))
    good = (ranks == 6) & finite_A & finite_b

    out = np.full((N, M), np.inf, dtype=np.float64)
    if not bool(good.any()):
        return out

    idx_n, idx_m = np.nonzero(good)
    A_good = react_wr[idx_n, idx_m]  # (k, 6, 6)
    if A_good.shape[0] == 0:
        return out
    try:
        # 1D b → np.linalg.solve uses solve1 gufunc and broadcasts b across
        # the batch axis. Result is (k, 6); take the last column.
        x = np.linalg.solve(A_good, b)
        finite_x = np.isfinite(x).all(axis=1)
        last = np.where(finite_x, x[:, -1], np.inf)
    except np.linalg.LinAlgError:
        # Fall back to per-system solve to isolate the singular cases.
        last = np.full(A_good.shape[0], np.inf, dtype=np.float64)
        for i in range(A_good.shape[0]):
            try:
                xi = np.linalg.solve(A_good[i], b)
                if np.all(np.isfinite(xi)):
                    last[i] = float(xi[-1])
            except np.linalg.LinAlgError:
                pass
    out[idx_n, idx_m] = last
    return out


def _solve_last_components_motion_batched(
    react_wr_5_batch: NDArray[np.float64],
    wr_set: NDArray[np.float64],
    input_wr_batch: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Motion-batched analogue of :func:`_solve_last_components_batched`.

    Parameters
    ----------
    react_wr_5_batch
        ``(Nm, 5, 6)`` shared rows per motion.
    wr_set
        ``(Nm, Nc, M, 6)`` per-(motion, constraint) wrenches.
    input_wr_batch
        ``(Nm, 6)`` right-hand side per motion.

    Returns
    -------
    NDArray[np.float64]
        ``(Nm, Nc, M)`` last-component values; ``inf`` where the rank check
        fails, the matrix is singular, or any input is non-finite.
    """
    if wr_set.size == 0:
        return np.zeros(wr_set.shape[:-1], dtype=np.float64)

    Nm, Nc, M, _ = wr_set.shape
    rw = np.broadcast_to(
        react_wr_5_batch[:, None, None, :, :], (Nm, Nc, M, 5, 6)
    )
    stacked = np.concatenate(
        [rw, wr_set[:, :, :, None, :]], axis=3
    )  # (Nm, Nc, M, 6, 6)
    flat = stacked.reshape(Nm * Nc * M, 6, 6)
    ranks = matlab_rank_batched(flat).reshape(Nm, Nc, M)

    react_wr = np.transpose(stacked, (0, 1, 2, 4, 3))  # cols=wrenches
    finite_A = np.isfinite(react_wr).all(axis=(3, 4))  # (Nm, Nc, M)
    finite_b = np.all(np.isfinite(input_wr_batch), axis=1)  # (Nm,)
    good = (ranks == 6) & finite_A & finite_b[:, None, None]

    out = np.full((Nm, Nc, M), np.inf, dtype=np.float64)
    if not bool(good.any()):
        return out

    idx_nm, idx_nc, idx_m = np.nonzero(good)
    A_good = react_wr[idx_nm, idx_nc, idx_m]  # (k, 6, 6)
    b_good = input_wr_batch[idx_nm]            # (k, 6)
    if A_good.shape[0] == 0:
        return out
    try:
        # Use the (m,m),(m,n)->(m,n) gufunc with n=1.
        x = np.linalg.solve(A_good, b_good[..., None])[..., 0]  # (k, 6)
        finite_x = np.isfinite(x).all(axis=1)
        last = np.where(finite_x, x[:, -1], np.inf)
    except np.linalg.LinAlgError:
        last = np.full(A_good.shape[0], np.inf, dtype=np.float64)
        for i in range(A_good.shape[0]):
            try:
                xi = np.linalg.solve(A_good[i], b_good[i])
                if np.all(np.isfinite(xi)):
                    last[i] = float(xi[-1])
            except np.linalg.LinAlgError:
                pass
    out[idx_nm, idx_nc, idx_m] = last
    return out


def _solve_last_components_motion_batched_torch(
    react_wr_5_batch: NDArray[np.float64],
    wr_set: NDArray[np.float64],
    input_wr_batch: NDArray[np.float64],
    state: BackendState,
) -> NDArray[np.float64]:
    """GPU implementation of :func:`_solve_last_components_motion_batched`.

    Builds the (Nm·Nc·M, 6, 6) batch on device, solves with one
    ``torch.linalg.solve`` call. Rank pre-filtering still uses NumPy SVD
    (DirectML's ``svdvals`` falls back to CPU, so doing it on device is no
    win — the big amortizing call is the linear solve itself).
    """
    if wr_set.size == 0:
        return np.zeros(wr_set.shape[:-1], dtype=np.float64)

    assert state.kind == "torch" and state.torch_module is not None
    t = state.torch_module
    dev = state.device

    Nm, Nc, M, _ = wr_set.shape
    rw = np.broadcast_to(
        react_wr_5_batch[:, None, None, :, :], (Nm, Nc, M, 5, 6)
    )
    stacked = np.concatenate(
        [rw, wr_set[:, :, :, None, :]], axis=3
    )  # (Nm, Nc, M, 6, 6)
    flat = stacked.reshape(Nm * Nc * M, 6, 6)
    ranks = matlab_rank_batched(flat).reshape(Nm, Nc, M)

    react_wr = np.transpose(stacked, (0, 1, 2, 4, 3))  # cols=wrenches
    finite_A = np.isfinite(react_wr).all(axis=(3, 4))
    finite_b = np.all(np.isfinite(input_wr_batch), axis=1)
    good = (ranks == 6) & finite_A & finite_b[:, None, None]

    out = np.full((Nm, Nc, M), np.inf, dtype=np.float64)
    if not bool(good.any()):
        return out

    idx_nm, idx_nc, idx_m = np.nonzero(good)
    A_good = react_wr[idx_nm, idx_nc, idx_m]  # (k, 6, 6)
    b_good = input_wr_batch[idx_nm]            # (k, 6)
    if A_good.shape[0] == 0:
        return out

    last = np.full(A_good.shape[0], np.inf, dtype=np.float64)
    last_err: BaseException | None = None
    for dtype in (t.float64, t.float32):
        try:
            At = t.as_tensor(A_good, dtype=dtype, device=dev)
            bt = t.as_tensor(b_good, dtype=dtype, device=dev).unsqueeze(-1)
            xt = t.linalg.solve(At, bt).squeeze(-1)
            x = xt.detach().to(t.float64).cpu().numpy()
            finite_x = np.isfinite(x).all(axis=1)
            last = np.where(finite_x, x[:, -1], np.inf)
            last_err = None
            break
        except RuntimeError as e:
            last_err = e
            continue
    if last_err is not None:
        # Fallback to NumPy on hard failure.
        try:
            x = np.linalg.solve(A_good, b_good[..., None])[..., 0]
            finite_x = np.isfinite(x).all(axis=1)
            last = np.where(finite_x, x[:, -1], np.inf)
        except np.linalg.LinAlgError:
            for i in range(A_good.shape[0]):
                try:
                    xi = np.linalg.solve(A_good[i], b_good[i])
                    if np.all(np.isfinite(xi)):
                        last[i] = float(xi[-1])
                except np.linalg.LinAlgError:
                    pass

    out[idx_nm, idx_nc, idx_m] = last
    return out


def _cpin_wrenches(
    mot: NDArray[np.float64],
    cpin_rows: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Vectorized cpin wrench construction. Returns (wr_set, valid_mask).

    Mirrors ``rating.rate_cpin``'s pre-solve logic: builds the constraint
    direction per pin and packs it into a ``(N, 1, 6)`` wrench stack. Pins
    where the constraint direction degenerates to zero are marked invalid
    (the scalar version returns ``inf`` for them).
    """
    n = cpin_rows.shape[0]
    if n == 0:
        return np.zeros((0, 1, 6), dtype=np.float64), np.zeros(0, dtype=bool)

    omu = mot[0:3]
    muu = mot[3:6]
    rho = mot[6:9]
    h = float(mot[9])
    cpin_ctr = cpin_rows[:, 0:3]
    cpin_normal = cpin_rows[:, 3:6]

    if np.isfinite(h):
        mom_arm = cpin_ctr - rho  # (N, 3)
        mom_arm_nz = np.linalg.norm(mom_arm, axis=1) > 0  # (N,)
        cross_omu = np.cross(np.broadcast_to(omu, mom_arm.shape), mom_arm, axis=1)
        line_action = np.where(
            mom_arm_nz[:, None],
            h * omu[None, :] + cross_omu,
            np.zeros_like(mom_arm),
        )
    else:
        line_action = np.broadcast_to(muu[None, :], cpin_normal.shape).copy()

    inner = np.cross(line_action, cpin_normal, axis=1)
    const_dir = np.cross(cpin_normal, inner, axis=1)
    const_dir = np.round(const_dir * 1e5) * 1e-5
    norms = np.linalg.norm(const_dir, axis=1)
    valid = norms > 0
    safe_norms = np.where(valid, norms, 1.0)
    const_dir_unit = const_dir / safe_norms[:, None]

    cross_term = np.cross(cpin_ctr - rho, const_dir_unit, axis=1)
    wr = np.concatenate([const_dir_unit, cross_term], axis=1)  # (N, 6)
    wr_set = wr[:, None, :]  # (N, 1, 6)
    return wr_set, valid


def _rate_cpin_batch_vectorized(
    mot: NDArray[np.float64],
    react_wr_5: NDArray[np.float64],
    input_wr: NDArray[np.float64],
    cpin_rows: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized cpin rating; bit-identical to looping ``rate_cpin``."""
    n = cpin_rows.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    # The vectorized solve assumes a 5-row react_wr_5 (giving 6×6 systems).
    # In HOC paths react_wr_5 can have a different count and ``rate_cpin``
    # uses ``_matlab_mldivide`` (lstsq) — fall back to the scalar reference.
    if react_wr_5.shape[0] != 5:
        return _rate_cpin_batch_numpy(mot, react_wr_5, input_wr, cpin_rows)
    wr_set, valid = _cpin_wrenches(mot, cpin_rows)
    last = _solve_last_components_batched(react_wr_5, wr_set, input_wr)  # (N, 1)
    out = np.where(valid, np.abs(last[:, 0]), np.inf)
    return np.where(np.isfinite(out), out, np.inf)


def _clin_wrenches(
    mot: NDArray[np.float64],
    clin_rows: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized clin endpoint wrench construction. Returns ``(N, 2, 6)``."""
    n = clin_rows.shape[0]
    if n == 0:
        return np.zeros((0, 2, 6), dtype=np.float64)
    rho = mot[6:9]
    clin_ctr = clin_rows[:, 0:3]
    clin_dir = clin_rows[:, 3:6]
    clin_dir = clin_dir / np.linalg.norm(clin_dir, axis=1, keepdims=True)
    clin_normal = clin_rows[:, 6:9]
    clin_halflen = (clin_rows[:, 9] / 2.0)[:, None]
    end1 = clin_ctr + clin_halflen * clin_dir
    end2 = clin_ctr - clin_halflen * clin_dir
    wr1 = np.concatenate([clin_normal, np.cross(end1 - rho, clin_normal, axis=1)], axis=1)
    wr2 = np.concatenate([clin_normal, np.cross(end2 - rho, clin_normal, axis=1)], axis=1)
    return np.stack([wr1, wr2], axis=1)  # (N, 2, 6)


def _split_pos_neg_parallel(
    M: NDArray[np.float64],
    factor: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Apply the scalar ``rate_clin``/``rate_cpln`` aggregation in batch.

    For each row of ``M`` (shape ``(N, K)``), the scalar code:
      - rounds entries with ``|m| < 1e-4`` to 0,
      - splits into positive- and negative-direction sets,
      - returns ``1 / (factor * sum(1/m_pos))`` and ``1 / (factor * sum(1/m_neg))``,
        with ``inf`` where the sum is non-finite or zero.

    ``factor=1`` for clin and cpln1 (rect plane); ``factor=2`` for cpln2 (circ plane).
    """
    M = M.copy()
    M[np.abs(M) < 1e-4] = 0.0
    pos = np.where(M > 0, M, np.inf)
    neg = np.where(M < 0, -M, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        sum_pos = np.sum(1.0 / pos, axis=1)
        sum_neg = np.sum(1.0 / neg, axis=1)
        Rpos = 1.0 / (factor * sum_pos)
        Rneg = 1.0 / (factor * sum_neg)
    Rpos = np.where(np.isfinite(Rpos), Rpos, np.inf)
    Rneg = np.where(np.isfinite(Rneg), Rneg, np.inf)
    return Rpos, Rneg


def _rate_clin_batch_vectorized(
    mot: NDArray[np.float64],
    react_wr_5: NDArray[np.float64],
    input_wr: NDArray[np.float64],
    clin_rows: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized clin rating; bit-identical to looping ``rate_clin``."""
    n = clin_rows.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    # HOC fallback: the scalar ``rate_clin`` uses lstsq for non-square systems.
    if react_wr_5.shape[0] != 5:
        Rpos = np.full(n, np.inf, dtype=float)
        Rneg = np.full(n, np.inf, dtype=float)
        for j in range(n):
            Rpos[j], Rneg[j] = _rate_clin_numpy(mot, react_wr_5, input_wr, clin_rows[j, :])
        return Rpos, Rneg
    wr_set = _clin_wrenches(mot, clin_rows)
    last = _solve_last_components_batched(react_wr_5, wr_set, input_wr)  # (N, 2)
    return _split_pos_neg_parallel(last, factor=1.0)


def _cpln1_wrenches(
    mot: NDArray[np.float64],
    cpln_rows: NDArray[np.float64],
    cpln_prop: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Rectangular plane: 4 corner wrenches per plane. Returns ``(N, 4, 6)``."""
    rho = mot[6:9]
    ctr = cpln_rows[:, 0:3]
    normal = cpln_rows[:, 3:6]
    width_dir = cpln_prop[:, 0:3]
    height_dir = cpln_prop[:, 4:7]
    halfwidth = (cpln_prop[:, 3] / 2.0)[:, None]
    halfheight = (cpln_prop[:, 7] / 2.0)[:, None]
    end1 = ctr + halfwidth * width_dir + halfheight * height_dir
    end2 = ctr + halfwidth * width_dir - halfheight * height_dir
    end3 = ctr - halfwidth * width_dir + halfheight * height_dir
    end4 = ctr - halfwidth * width_dir - halfheight * height_dir
    out = np.empty((cpln_rows.shape[0], 4, 6), dtype=np.float64)
    for k, end in enumerate([end1, end2, end3, end4]):
        out[:, k, :3] = normal
        out[:, k, 3:] = np.cross(end - rho, normal, axis=1)
    return out


def _cpln2_wrenches(
    mot: NDArray[np.float64],
    cpln_rows: NDArray[np.float64],
    cpln_prop: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Circular plane: 2 edge-point wrenches per plane. Returns ``(N, 2, 6)``."""
    n = cpln_rows.shape[0]
    omu = mot[0:3]
    rho = mot[6:9]
    h = float(mot[9])
    ctr = cpln_rows[:, 0:3]
    normal = cpln_rows[:, 3:6]
    rad = cpln_prop[:, 0][:, None]

    if np.isfinite(h):
        mom_arm = ctr - rho
        norm_mom = np.linalg.norm(mom_arm, axis=1)
        mom_proj_main = np.cross(normal, np.cross(mom_arm, normal, axis=1), axis=1)
        mom_proj_alt = np.cross(np.broadcast_to(omu, mom_arm.shape), normal, axis=1)
        proj = np.where(
            (norm_mom > 0)[:, None],
            mom_proj_main,
            mom_proj_alt,
        )
        nrm = np.linalg.norm(proj, axis=1, keepdims=True)
        safe_nrm = np.where(nrm > 0, nrm, 1.0)
        proj_unit = proj / safe_nrm
        edge1 = ctr + proj_unit * rad
        edge2 = ctr - proj_unit * rad
    else:
        edge1 = ctr.copy()
        edge2 = ctr.copy()

    out = np.empty((n, 2, 6), dtype=np.float64)
    for k, edge in enumerate([edge1, edge2]):
        out[:, k, :3] = normal
        out[:, k, 3:] = np.cross(edge - rho, normal, axis=1)
    return out


def _rate_cpln_batch_vectorized(
    mot: NDArray[np.float64],
    react_wr_5: NDArray[np.float64],
    input_wr: NDArray[np.float64],
    cpln_rows: NDArray[np.float64],
    cpln_prop: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized cpln rating; splits rectangular vs circular by ``ptype``."""
    n = cpln_rows.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    # HOC fallback: scalar ``rate_cpln1``/``rate_cpln2`` use lstsq.
    if react_wr_5.shape[0] != 5:
        Rpos = np.full(n, np.inf, dtype=float)
        Rneg = np.full(n, np.inf, dtype=float)
        for j in range(n):
            ptype = int(cpln_rows[j, 6]) if cpln_rows.shape[1] >= 7 else 1
            Rpos[j], Rneg[j] = _rate_cpln_numpy(
                mot, react_wr_5, input_wr, cpln_rows[j, :], cpln_prop[j, :], ptype
            )
        return Rpos, Rneg
    if cpln_rows.shape[1] < 7:
        ptypes = np.ones(n, dtype=int)
    else:
        ptypes = cpln_rows[:, 6].astype(int)

    Rpos = np.full(n, np.inf, dtype=np.float64)
    Rneg = np.full(n, np.inf, dtype=np.float64)

    rect_idx = np.flatnonzero(ptypes != 2)
    circ_idx = np.flatnonzero(ptypes == 2)

    if rect_idx.size > 0:
        wr = _cpln1_wrenches(mot, cpln_rows[rect_idx], cpln_prop[rect_idx])
        last = _solve_last_components_batched(react_wr_5, wr, input_wr)  # (n_rect, 4)
        rp, rn = _split_pos_neg_parallel(last, factor=1.0)
        Rpos[rect_idx] = rp
        Rneg[rect_idx] = rn

    if circ_idx.size > 0:
        wr = _cpln2_wrenches(mot, cpln_rows[circ_idx], cpln_prop[circ_idx])
        last = _solve_last_components_batched(react_wr_5, wr, input_wr)  # (n_circ, 2)
        rp, rn = _split_pos_neg_parallel(last, factor=2.0)
        Rpos[circ_idx] = rp
        Rneg[circ_idx] = rn

    return Rpos, Rneg


def _rate_cp_batch_numpy(
    mot: NDArray[np.float64],
    react_wr_5: NDArray[np.float64],
    input_wr: NDArray[np.float64],
    cp_rows: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    from .rating import rate_cp

    N = cp_rows.shape[0]
    if N == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    k = int(react_wr_5.shape[0])
    if k != 5:
        Rpos = np.full(N, np.inf, dtype=np.float64)
        Rneg = np.full(N, np.inf, dtype=np.float64)
        for j in range(N):
            Rpos[j], Rneg[j] = rate_cp(mot, react_wr_5, input_wr, cp_rows[j, :])
        return Rpos, Rneg
    rho = mot[6:9]
    cp_pos = cp_rows[:, 0:3] - rho
    n = cp_rows[:, 3:6]
    wr_pt = np.concatenate([n, np.cross(cp_pos, n, axis=1)], axis=1)
    rw = react_wr_5[None, :, :]
    stacked = np.concatenate([np.broadcast_to(rw, (N, 5, 6)), wr_pt[:, None, :]], axis=1)
    ranks = matlab_rank_batched(stacked)
    rank_ok = ranks == 6
    react_wr = np.transpose(stacked, (0, 2, 1))
    b = np.asarray(input_wr, dtype=np.float64).reshape(6)
    finite_ok = np.isfinite(react_wr).all(axis=(1, 2)) & np.all(np.isfinite(b))
    good = rank_ok & finite_ok
    x = np.full((N, 6), np.nan, dtype=np.float64)
    if np.any(good):
        for i in np.flatnonzero(good):
            try:
                x[i] = np.linalg.solve(react_wr[i], b)
            except np.linalg.LinAlgError:
                pass
    val = x[:, -1]
    Rpos = np.where(~good, np.inf, np.where(val >= 0, val, np.inf))
    Rneg = np.where(~good, np.inf, np.where(val < 0, -val, np.inf))
    return Rpos, Rneg


def _rate_cpin_numpy(
    mot: NDArray[np.float64],
    react_wr_5: NDArray[np.float64],
    input_wr: NDArray[np.float64],
    cpin_row: NDArray[np.float64],
) -> float:
    from .rating import rate_cpin

    return rate_cpin(mot, react_wr_5, input_wr, cpin_row)


def _rate_cpin_batch_numpy(
    mot: NDArray[np.float64],
    react_wr_5: NDArray[np.float64],
    input_wr: NDArray[np.float64],
    cpin_rows: NDArray[np.float64],
) -> NDArray[np.float64]:
    """One value per pin (same as rate_cpin)."""
    n = cpin_rows.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    out = np.full(n, np.inf, dtype=np.float64)
    for j in range(n):
        out[j] = _rate_cpin_numpy(mot, react_wr_5, input_wr, cpin_rows[j, :])
    return out


def _rate_clin_numpy(
    mot: NDArray[np.float64],
    react_wr_5: NDArray[np.float64],
    input_wr: NDArray[np.float64],
    clin_row: NDArray[np.float64],
) -> tuple[float, float]:
    from .rating import rate_clin

    return rate_clin(mot, react_wr_5, input_wr, clin_row)


def _rate_cpln_numpy(
    mot: NDArray[np.float64],
    react_wr_5: NDArray[np.float64],
    input_wr: NDArray[np.float64],
    cpln_row: NDArray[np.float64],
    cpln_prop_row: NDArray[np.float64],
    ptype: int,
) -> tuple[float, float]:
    from .rating import rate_cpln1, rate_cpln2

    if ptype == 2:
        return rate_cpln2(mot, react_wr_5, input_wr, cpln_row, cpln_prop_row)
    return rate_cpln1(mot, react_wr_5, input_wr, cpln_row, cpln_prop_row)


def rate_motion_all_constraints_batched_numpy(
    mot_arr: NDArray[np.float64],
    react_wr_5: NDArray[np.float64],
    input_wr: NDArray[np.float64],
    cp: NDArray[np.float64],
    cpin: NDArray[np.float64],
    clin: NDArray[np.float64],
    cpln: NDArray[np.float64],
    cpln_prop: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Same return signature as ``pipeline._rate_motion_all_constraints``."""
    no_cp, no_cpin, no_clin, no_cpln = cp.shape[0], cpin.shape[0], clin.shape[0], cpln.shape[0]
    Rcp_pos, Rcp_neg = _rate_cp_batch_numpy(mot_arr, react_wr_5, input_wr, cp) if no_cp else (
        np.zeros(0),
        np.zeros(0),
    )
    Rcpin_row = (
        _rate_cpin_batch_vectorized(mot_arr, react_wr_5, input_wr, cpin)
        if no_cpin
        else np.zeros(0)
    )
    if no_clin:
        Rclin_pos, Rclin_neg = _rate_clin_batch_vectorized(mot_arr, react_wr_5, input_wr, clin)
    else:
        Rclin_pos = np.zeros(0, dtype=np.float64)
        Rclin_neg = np.zeros(0, dtype=np.float64)
    if no_cpln:
        Rcpln_pos, Rcpln_neg = _rate_cpln_batch_vectorized(
            mot_arr, react_wr_5, input_wr, cpln, cpln_prop
        )
    else:
        Rcpln_pos = np.zeros(0, dtype=np.float64)
        Rcpln_neg = np.zeros(0, dtype=np.float64)
    return Rcp_pos, Rcp_neg, Rcpin_row, Rclin_pos, Rclin_neg, Rcpln_pos, Rcpln_neg


def rate_motion_all_constraints_batched_torch(
    mot_arr: NDArray[np.float64],
    react_wr_5: NDArray[np.float64],
    input_wr: NDArray[np.float64],
    cp: NDArray[np.float64],
    cpin: NDArray[np.float64],
    clin: NDArray[np.float64],
    cpln: NDArray[np.float64],
    cpln_prop: NDArray[np.float64],
    state: BackendState,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Torch path: batched CP on device; other types delegate to NumPy rating (CPU)."""
    assert state.kind == "torch" and state.torch_module is not None
    import torch

    from . import linalg_torch

    t = state.torch_module
    dev = state.device
    no_cp, no_cpin, no_clin, no_cpln = cp.shape[0], cpin.shape[0], clin.shape[0], cpln.shape[0]

    if no_cp > 0:
        k_rw = int(react_wr_5.shape[0])
        if k_rw != 5:
            return rate_motion_all_constraints_batched_numpy(
                mot_arr, react_wr_5, input_wr, cp, cpin, clin, cpln, cpln_prop
            )
        try:
            rho = t.as_tensor(mot_arr[6:9], dtype=t.float64, device=dev)
            cp_rows = t.as_tensor(cp, dtype=t.float64, device=dev)
            cp_pos = cp_rows[:, 0:3] - rho
            n = cp_rows[:, 3:6]
            wr_pt = torch.cat([n, torch.cross(cp_pos, n, dim=1)], dim=1)
            rw = t.as_tensor(react_wr_5, dtype=t.float64, device=dev).unsqueeze(0).expand(no_cp, -1, -1)
            stacked = torch.cat([rw, wr_pt.unsqueeze(1)], dim=1)
            ranks = linalg_torch.matlab_rank_batched_torch(stacked)
            rank_ok = ranks == 6
            react_wr = stacked.transpose(1, 2)
            b = t.as_tensor(input_wr, dtype=t.float64, device=dev).reshape(6)
            finite_ok = torch.isfinite(react_wr).all(dim=(1, 2)) & torch.isfinite(b).all()
            good = rank_ok & finite_ok
            N = no_cp
            x = torch.full((N, 6), float("nan"), dtype=t.float64, device=dev)
            if bool(good.any()):
                idx = torch.nonzero(good, as_tuple=False).squeeze(-1)
                br = react_wr[idx]
                bb = b.unsqueeze(0).expand(br.shape[0], -1)
                x[idx] = torch.linalg.solve(br, bb)
            val = x[:, -1]
            inf64 = torch.tensor(float("inf"), dtype=torch.float64, device=dev)
            Rcp_pos_t = torch.where(~good, inf64, torch.where(val >= 0, val, inf64))
            Rcp_neg_t = torch.where(~good, inf64, torch.where(val < 0, -val, inf64))
            Rcp_pos = np.asarray(Rcp_pos_t.detach().cpu().numpy(), dtype=np.float64)
            Rcp_neg = np.asarray(Rcp_neg_t.detach().cpu().numpy(), dtype=np.float64)
        except RuntimeError:
            return rate_motion_all_constraints_batched_numpy(
                mot_arr, react_wr_5, input_wr, cp, cpin, clin, cpln, cpln_prop
            )
    else:
        Rcp_pos = np.zeros(0, dtype=np.float64)
        Rcp_neg = np.zeros(0, dtype=np.float64)

    # Pin/line/plane rating: vectorized batched numpy (no Python per-constraint
    # loop). The torch path keeps these on CPU since plane/line/pin batches are
    # small (≤10 typical) and GPU transfer overhead dominates at that scale.
    if no_cpin:
        Rcpin_row = _rate_cpin_batch_vectorized(mot_arr, react_wr_5, input_wr, cpin)
    else:
        Rcpin_row = np.zeros(0, dtype=np.float64)

    if no_clin:
        Rclin_pos, Rclin_neg = _rate_clin_batch_vectorized(mot_arr, react_wr_5, input_wr, clin)
    else:
        Rclin_pos = np.zeros(0, dtype=np.float64)
        Rclin_neg = np.zeros(0, dtype=np.float64)

    if no_cpln:
        Rcpln_pos, Rcpln_neg = _rate_cpln_batch_vectorized(
            mot_arr, react_wr_5, input_wr, cpln, cpln_prop
        )
    else:
        Rcpln_pos = np.zeros(0, dtype=np.float64)
        Rcpln_neg = np.zeros(0, dtype=np.float64)

    return Rcp_pos, Rcp_neg, Rcpin_row, Rclin_pos, Rclin_neg, Rcpln_pos, Rcpln_neg


# ---------------------------------------------------------------------------
# Motion-batched API: one rating call covers ALL unique motions × constraints.
# Used by the analyze_constraints two-pass path so DirectML kernel-launch
# overhead is amortized across the whole assembly (~Nm·Nc·M systems in one
# torch.linalg.solve).
# ---------------------------------------------------------------------------


def _cp_wrenches_motion_batched(
    mot_batch: NDArray[np.float64],
    cp_rows: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Returns ``(Nm, Ncp, 1, 6)`` wrench tensor."""
    Nm = mot_batch.shape[0]
    Nc = cp_rows.shape[0]
    if Nm == 0 or Nc == 0:
        return np.zeros((Nm, Nc, 1, 6), dtype=np.float64)
    rho = mot_batch[:, 6:9]                       # (Nm, 3)
    cp_ctr = cp_rows[:, 0:3]                      # (Nc, 3)
    n = cp_rows[:, 3:6]                           # (Nc, 3)
    cp_pos = cp_ctr[None, :, :] - rho[:, None, :] # (Nm, Nc, 3)
    n_b = np.broadcast_to(n[None, :, :], (Nm, Nc, 3))
    wr_pt = np.concatenate([n_b, np.cross(cp_pos, n_b, axis=2)], axis=2)  # (Nm, Nc, 6)
    return wr_pt[:, :, None, :]                   # (Nm, Nc, 1, 6)


def _cpin_wrenches_motion_batched(
    mot_batch: NDArray[np.float64],
    cpin_rows: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Returns ``((Nm, Ncpin, 1, 6) wrench, (Nm, Ncpin) valid)``."""
    Nm = mot_batch.shape[0]
    Nc = cpin_rows.shape[0]
    if Nm == 0 or Nc == 0:
        return (
            np.zeros((Nm, Nc, 1, 6), dtype=np.float64),
            np.zeros((Nm, Nc), dtype=bool),
        )

    omu = mot_batch[:, 0:3]
    muu = mot_batch[:, 3:6]
    rho = mot_batch[:, 6:9]
    h = mot_batch[:, 9]
    h_finite = np.isfinite(h)

    cpin_ctr = cpin_rows[:, 0:3]
    cpin_normal = cpin_rows[:, 3:6]

    cpin_ctr_b = np.broadcast_to(cpin_ctr[None, :, :], (Nm, Nc, 3))
    rho_b = np.broadcast_to(rho[:, None, :], (Nm, Nc, 3))
    mom_arm = cpin_ctr_b - rho_b
    mom_arm_nz = np.linalg.norm(mom_arm, axis=2) > 0  # (Nm, Nc)

    omu_b = np.broadcast_to(omu[:, None, :], (Nm, Nc, 3))
    cross_omu = np.cross(omu_b, mom_arm, axis=2)  # (Nm, Nc, 3)

    # finite-h branch: h * omu + cross_omu, zero if mom_arm degenerate.
    # Use a finite h-stand-in for inf-h motions so ``inf * 0`` doesn't fire a
    # spurious RuntimeWarning; those rows are overwritten by the inf branch.
    h_safe = np.where(h_finite, h, 0.0)
    h_b = h_safe[:, None, None]
    line_action_finite = h_b * omu_b + cross_omu
    line_action_finite = np.where(
        mom_arm_nz[:, :, None],
        line_action_finite,
        np.zeros_like(line_action_finite),
    )

    # inf-h branch: muu broadcast over constraints
    line_action_inf = np.broadcast_to(muu[:, None, :], (Nm, Nc, 3))

    line_action = np.where(
        h_finite[:, None, None], line_action_finite, line_action_inf
    )

    cpin_normal_b = np.broadcast_to(cpin_normal[None, :, :], (Nm, Nc, 3))
    inner = np.cross(line_action, cpin_normal_b, axis=2)
    const_dir = np.cross(cpin_normal_b, inner, axis=2)
    const_dir = np.round(const_dir * 1e5) * 1e-5
    norms = np.linalg.norm(const_dir, axis=2)
    valid = norms > 0
    safe_norms = np.where(valid, norms, 1.0)
    const_dir_unit = const_dir / safe_norms[:, :, None]

    cross_term = np.cross(cpin_ctr_b - rho_b, const_dir_unit, axis=2)
    wr = np.concatenate([const_dir_unit, cross_term], axis=2)  # (Nm, Nc, 6)
    return wr[:, :, None, :], valid


def _clin_wrenches_motion_batched(
    mot_batch: NDArray[np.float64],
    clin_rows: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Returns ``(Nm, Nclin, 2, 6)`` wrench tensor."""
    Nm = mot_batch.shape[0]
    Nc = clin_rows.shape[0]
    if Nm == 0 or Nc == 0:
        return np.zeros((Nm, Nc, 2, 6), dtype=np.float64)

    rho = mot_batch[:, 6:9]                       # (Nm, 3)
    clin_ctr = clin_rows[:, 0:3]
    clin_dir = clin_rows[:, 3:6]
    clin_dir = clin_dir / np.linalg.norm(clin_dir, axis=1, keepdims=True)
    clin_normal = clin_rows[:, 6:9]
    clin_halflen = (clin_rows[:, 9] / 2.0)[:, None]

    end1_c = clin_ctr + clin_halflen * clin_dir   # (Nc, 3)
    end2_c = clin_ctr - clin_halflen * clin_dir   # (Nc, 3)

    rho_b = rho[:, None, :]                       # (Nm, 1, 3)
    end1_b = end1_c[None, :, :] - rho_b           # (Nm, Nc, 3)
    end2_b = end2_c[None, :, :] - rho_b
    normal_b = np.broadcast_to(clin_normal[None, :, :], (Nm, Nc, 3))

    wr1 = np.concatenate([normal_b, np.cross(end1_b, normal_b, axis=2)], axis=2)
    wr2 = np.concatenate([normal_b, np.cross(end2_b, normal_b, axis=2)], axis=2)
    return np.stack([wr1, wr2], axis=2)           # (Nm, Nc, 2, 6)


def _cpln1_wrenches_motion_batched(
    mot_batch: NDArray[np.float64],
    cpln_rows: NDArray[np.float64],
    cpln_prop: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Rectangular planes: ``(Nm, Nplane, 4, 6)`` wrench tensor."""
    Nm = mot_batch.shape[0]
    Nc = cpln_rows.shape[0]
    if Nm == 0 or Nc == 0:
        return np.zeros((Nm, Nc, 4, 6), dtype=np.float64)

    rho = mot_batch[:, 6:9]
    ctr = cpln_rows[:, 0:3]
    normal = cpln_rows[:, 3:6]
    width_dir = cpln_prop[:, 0:3]
    height_dir = cpln_prop[:, 4:7]
    halfwidth = (cpln_prop[:, 3] / 2.0)[:, None]
    halfheight = (cpln_prop[:, 7] / 2.0)[:, None]

    end1_c = ctr + halfwidth * width_dir + halfheight * height_dir
    end2_c = ctr + halfwidth * width_dir - halfheight * height_dir
    end3_c = ctr - halfwidth * width_dir + halfheight * height_dir
    end4_c = ctr - halfwidth * width_dir - halfheight * height_dir

    rho_b = rho[:, None, :]
    normal_b = np.broadcast_to(normal[None, :, :], (Nm, Nc, 3))

    out = np.empty((Nm, Nc, 4, 6), dtype=np.float64)
    for k, end_c in enumerate([end1_c, end2_c, end3_c, end4_c]):
        end_b = end_c[None, :, :] - rho_b
        out[:, :, k, :3] = normal_b
        out[:, :, k, 3:] = np.cross(end_b, normal_b, axis=2)
    return out


def _cpln2_wrenches_motion_batched(
    mot_batch: NDArray[np.float64],
    cpln_rows: NDArray[np.float64],
    cpln_prop: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Circular planes: ``(Nm, Nplane, 2, 6)`` wrench tensor."""
    Nm = mot_batch.shape[0]
    Nc = cpln_rows.shape[0]
    if Nm == 0 or Nc == 0:
        return np.zeros((Nm, Nc, 2, 6), dtype=np.float64)

    omu = mot_batch[:, 0:3]
    rho = mot_batch[:, 6:9]
    h = mot_batch[:, 9]
    h_finite = np.isfinite(h)

    ctr = cpln_rows[:, 0:3]
    normal = cpln_rows[:, 3:6]
    rad = cpln_prop[:, 0]                         # (Nc,)

    rho_b = rho[:, None, :]                       # (Nm, 1, 3)
    ctr_b = np.broadcast_to(ctr[None, :, :], (Nm, Nc, 3))
    normal_b = np.broadcast_to(normal[None, :, :], (Nm, Nc, 3))

    mom_arm = ctr_b - rho_b
    norm_mom = np.linalg.norm(mom_arm, axis=2)    # (Nm, Nc)

    # finite-h branch
    mom_proj_main = np.cross(
        normal_b, np.cross(mom_arm, normal_b, axis=2), axis=2
    )
    omu_b = np.broadcast_to(omu[:, None, :], (Nm, Nc, 3))
    mom_proj_alt = np.cross(omu_b, normal_b, axis=2)
    proj_finite = np.where(
        (norm_mom > 0)[:, :, None], mom_proj_main, mom_proj_alt
    )
    nrm = np.linalg.norm(proj_finite, axis=2, keepdims=True)
    safe_nrm = np.where(nrm > 0, nrm, 1.0)
    proj_unit = proj_finite / safe_nrm
    rad_b = rad[None, :, None]                    # (1, Nc, 1)
    edge1_finite = ctr_b + proj_unit * rad_b
    edge2_finite = ctr_b - proj_unit * rad_b

    # inf-h branch: edge1 = edge2 = ctr
    edge1 = np.where(h_finite[:, None, None], edge1_finite, ctr_b)
    edge2 = np.where(h_finite[:, None, None], edge2_finite, ctr_b)

    out = np.empty((Nm, Nc, 2, 6), dtype=np.float64)
    for k, edge in enumerate([edge1, edge2]):
        end_b = edge - rho_b
        out[:, :, k, :3] = normal_b
        out[:, :, k, 3:] = np.cross(end_b, normal_b, axis=2)
    return out


def _split_pos_neg_motion_batched(
    M: NDArray[np.float64],
    factor: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Motion-batched analogue of ``_split_pos_neg_parallel``.

    Input ``M`` shape ``(Nm, Nc, K)``, output ``(Rpos, Rneg)`` each ``(Nm, Nc)``.
    """
    M = M.copy()
    M[np.abs(M) < 1e-4] = 0.0
    pos = np.where(M > 0, M, np.inf)
    neg = np.where(M < 0, -M, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        sum_pos = np.sum(1.0 / pos, axis=2)
        sum_neg = np.sum(1.0 / neg, axis=2)
        Rpos = 1.0 / (factor * sum_pos)
        Rneg = 1.0 / (factor * sum_neg)
    Rpos = np.where(np.isfinite(Rpos), Rpos, np.inf)
    Rneg = np.where(np.isfinite(Rneg), Rneg, np.inf)
    return Rpos, Rneg


def rate_motion_set_batched(
    mot_arr_list: list[NDArray[np.float64]],
    react_wr_5_list: list[NDArray[np.float64]],
    input_wr_list: list[NDArray[np.float64]],
    cp: NDArray[np.float64],
    cpin: NDArray[np.float64],
    clin: NDArray[np.float64],
    cpln: NDArray[np.float64],
    cpln_prop: NDArray[np.float64],
    state: BackendState | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Rate a set of motions × all constraints, bucketing by react_wr_5 shape.

    Parameters
    ----------
    mot_arr_list
        ``Nm`` motions, each a length-10 vector.
    react_wr_5_list
        ``Nm`` ``react_wr_5`` arrays. Most have shape ``(5, 6)``; HOC combos
        can produce other shapes (``(6, 6)``, ``(7, 6)``...). Mixed shapes
        are handled — row-5 motions go through the batched path, the rest
        through the per-motion fallback.
    input_wr_list
        ``Nm`` length-6 input wrenches.
    cp, cpin, clin, cpln, cpln_prop
        Constraint arrays (same shapes as the per-motion rating helpers).
    state
        Optional backend state. When kind == "torch" the row-5 batched solve
        runs on the torch device.

    Returns
    -------
    tuple of ``(Nm, N_*)`` arrays in the same row order as the input lists.
    """
    Nm = len(mot_arr_list)
    no_cp, no_cpin, no_clin, no_cpln = cp.shape[0], cpin.shape[0], clin.shape[0], cpln.shape[0]

    Rcp_pos = np.zeros((Nm, no_cp), dtype=np.float64)
    Rcp_neg = np.zeros((Nm, no_cp), dtype=np.float64)
    Rcpin = np.zeros((Nm, no_cpin), dtype=np.float64)
    Rclin_pos = np.zeros((Nm, no_clin), dtype=np.float64)
    Rclin_neg = np.zeros((Nm, no_clin), dtype=np.float64)
    Rcpln_pos = np.zeros((Nm, no_cpln), dtype=np.float64)
    Rcpln_neg = np.zeros((Nm, no_cpln), dtype=np.float64)

    if Nm == 0:
        return Rcp_pos, Rcp_neg, Rcpin, Rclin_pos, Rclin_neg, Rcpln_pos, Rcpln_neg

    row5_idx = [i for i, rw in enumerate(react_wr_5_list) if rw.shape == (5, 6)]
    hoc_idx = [i for i, rw in enumerate(react_wr_5_list) if rw.shape != (5, 6)]

    if row5_idx:
        idx_arr = np.asarray(row5_idx, dtype=np.int_)
        mot_b = np.stack([mot_arr_list[i] for i in row5_idx])
        react_b = np.stack([react_wr_5_list[i] for i in row5_idx])
        input_b = np.stack([input_wr_list[i] for i in row5_idx])
        out = _rate_row5_motion_batch(
            mot_b, react_b, input_b, cp, cpin, clin, cpln, cpln_prop, state
        )
        Rcp_pos[idx_arr] = out[0]
        Rcp_neg[idx_arr] = out[1]
        Rcpin[idx_arr] = out[2]
        Rclin_pos[idx_arr] = out[3]
        Rclin_neg[idx_arr] = out[4]
        Rcpln_pos[idx_arr] = out[5]
        Rcpln_neg[idx_arr] = out[6]

    for i in hoc_idx:
        # Per-motion fallback for HOC: the existing batched_numpy helper
        # already detects row-count != 5 internally and uses lstsq.
        rcp_pos, rcp_neg, rcpin, rclin_pos, rclin_neg, rcpln_pos, rcpln_neg = (
            rate_motion_all_constraints_batched_numpy(
                mot_arr_list[i],
                react_wr_5_list[i],
                input_wr_list[i],
                cp, cpin, clin, cpln, cpln_prop,
            )
        )
        Rcp_pos[i] = rcp_pos
        Rcp_neg[i] = rcp_neg
        Rcpin[i] = rcpin
        Rclin_pos[i] = rclin_pos
        Rclin_neg[i] = rclin_neg
        Rcpln_pos[i] = rcpln_pos
        Rcpln_neg[i] = rcpln_neg

    return Rcp_pos, Rcp_neg, Rcpin, Rclin_pos, Rclin_neg, Rcpln_pos, Rcpln_neg


def _rate_row5_motion_batch(
    mot_arr_batch: NDArray[np.float64],
    react_wr_5_batch: NDArray[np.float64],
    input_wr_batch: NDArray[np.float64],
    cp: NDArray[np.float64],
    cpin: NDArray[np.float64],
    clin: NDArray[np.float64],
    cpln: NDArray[np.float64],
    cpln_prop: NDArray[np.float64],
    state: BackendState | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Internal: rate a uniform batch of row-5 motions via one big solve.

    Caller must guarantee ``react_wr_5_batch.shape[1:] == (5, 6)``.
    """
    Nm = mot_arr_batch.shape[0]
    no_cp, no_cpin, no_clin, no_cpln = cp.shape[0], cpin.shape[0], clin.shape[0], cpln.shape[0]

    use_torch_solve = (
        state is not None
        and state.kind == "torch"
        and state.torch_module is not None
    )

    def _solve(react_wr_5_b, wr_set, input_wr_b):
        if use_torch_solve:
            assert state is not None
            return _solve_last_components_motion_batched_torch(
                react_wr_5_b, wr_set, input_wr_b, state
            )
        return _solve_last_components_motion_batched(
            react_wr_5_b, wr_set, input_wr_b
        )

    # CP: positive/negative split based on sign of last component.
    if no_cp > 0:
        wr_cp = _cp_wrenches_motion_batched(mot_arr_batch, cp)        # (Nm, Ncp, 1, 6)
        last = _solve(react_wr_5_batch, wr_cp, input_wr_batch)        # (Nm, Ncp, 1)
        val = last[:, :, 0]
        finite = np.isfinite(val)
        Rcp_pos = np.where(finite & (val >= 0), val, np.inf)
        Rcp_neg = np.where(finite & (val < 0), -val, np.inf)
    else:
        Rcp_pos = np.zeros((Nm, 0), dtype=np.float64)
        Rcp_neg = np.zeros((Nm, 0), dtype=np.float64)

    # CPIN: |last|, with valid mask.
    if no_cpin > 0:
        wr_cpin, valid_cpin = _cpin_wrenches_motion_batched(mot_arr_batch, cpin)  # (Nm, Ncpin, 1, 6)
        last = _solve(react_wr_5_batch, wr_cpin, input_wr_batch)
        Rcpin = np.where(valid_cpin, np.abs(last[:, :, 0]), np.inf)
        Rcpin = np.where(np.isfinite(Rcpin), Rcpin, np.inf)
    else:
        Rcpin = np.zeros((Nm, 0), dtype=np.float64)

    # CLIN: pos/neg via 1/sum(1/M).
    if no_clin > 0:
        wr_clin = _clin_wrenches_motion_batched(mot_arr_batch, clin)  # (Nm, Nclin, 2, 6)
        last = _solve(react_wr_5_batch, wr_clin, input_wr_batch)      # (Nm, Nclin, 2)
        Rclin_pos, Rclin_neg = _split_pos_neg_motion_batched(last, factor=1.0)
    else:
        Rclin_pos = np.zeros((Nm, 0), dtype=np.float64)
        Rclin_neg = np.zeros((Nm, 0), dtype=np.float64)

    # CPLN: split rectangular vs circular by ptype, recombine.
    if no_cpln > 0:
        if cpln.shape[1] < 7:
            ptypes = np.ones(no_cpln, dtype=int)
        else:
            ptypes = cpln[:, 6].astype(int)
        rect_idx = np.flatnonzero(ptypes != 2)
        circ_idx = np.flatnonzero(ptypes == 2)

        Rcpln_pos = np.full((Nm, no_cpln), np.inf, dtype=np.float64)
        Rcpln_neg = np.full((Nm, no_cpln), np.inf, dtype=np.float64)

        if rect_idx.size > 0:
            wr_rect = _cpln1_wrenches_motion_batched(
                mot_arr_batch, cpln[rect_idx], cpln_prop[rect_idx]
            )                                                          # (Nm, n_rect, 4, 6)
            last = _solve(react_wr_5_batch, wr_rect, input_wr_batch)   # (Nm, n_rect, 4)
            rp, rn = _split_pos_neg_motion_batched(last, factor=1.0)
            Rcpln_pos[:, rect_idx] = rp
            Rcpln_neg[:, rect_idx] = rn

        if circ_idx.size > 0:
            wr_circ = _cpln2_wrenches_motion_batched(
                mot_arr_batch, cpln[circ_idx], cpln_prop[circ_idx]
            )                                                          # (Nm, n_circ, 2, 6)
            last = _solve(react_wr_5_batch, wr_circ, input_wr_batch)   # (Nm, n_circ, 2)
            rp, rn = _split_pos_neg_motion_batched(last, factor=2.0)
            Rcpln_pos[:, circ_idx] = rp
            Rcpln_neg[:, circ_idx] = rn
    else:
        Rcpln_pos = np.zeros((Nm, 0), dtype=np.float64)
        Rcpln_neg = np.zeros((Nm, 0), dtype=np.float64)

    return Rcp_pos, Rcp_neg, Rcpin, Rclin_pos, Rclin_neg, Rcpln_pos, Rcpln_neg

