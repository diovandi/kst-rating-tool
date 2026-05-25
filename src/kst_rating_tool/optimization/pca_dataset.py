"""Persistent dataset generation for PCA/ML-based resistance prediction.

Generates and stores (parameter_vector, metric_vector) pairs for one
assembly-parameterization pair using LHS sampling + the full KST pipeline.
Datasets survive across sessions and can be incrementally extended.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from ..constraints import ConstraintSet
from ..pipeline import analyze_constraints
from ..rating import RatingResults
from .surrogate import _latin_hypercube

METRIC_NAMES: list[str] = ["WTR", "MRR", "MTR", "TOR"]

ProgressCallback = Callable[[int, int], None]


def _extract_all_metrics(results: RatingResults) -> NDArray[np.float64]:
    """Extract [WTR, MRR, MTR, TOR] from RatingResults as a (4,) array.

    Replaces infinite TOR with 0.0 to keep the dataset finite.
    """
    tor = results.TOR if results.TOR != float("inf") else 0.0
    return np.array([results.WTR, results.MRR, results.MTR, tor], dtype=np.float64)


def _eval_one_sample(
    args: tuple[Callable[[NDArray[np.float64]], ConstraintSet], NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Worker function for parallel dataset generation.

    Defined at module level so it can be pickled by multiprocessing on Windows
    (which uses spawn, not fork). Returns a (4,) metric vector.
    """
    parameterization, x_row = args
    cs = parameterization(x_row)
    res = analyze_constraints(cs)
    return _extract_all_metrics(res)


@dataclass
class AssemblyDataset:
    """Persistent (X, Y) dataset for one assembly-parameterization pair.

    X shape: (N, d) -- parameter vectors in the parameterization's input space
    Y shape: (N, 4) -- metric vectors [WTR, MRR, MTR, TOR]

    Parameters
    ----------
    case_name
        Assembly identifier, e.g. "case1a_chair_height".
    param_type
        Parameterization class name, e.g. "PerturbationParameterization".
    param_config
        Arbitrary dict for reproducibility metadata (max_delta, bounds, etc.).
    n_params
        Dimensionality of the parameter vector (d).
    X
        (N, d) parameter vectors.
    Y
        (N, 4) metric arrays [WTR, MRR, MTR, TOR].
    seed
        Seed used during dataset generation.
    """

    case_name: str
    param_type: str
    param_config: dict
    n_params: int
    X: NDArray[np.float64]
    Y: NDArray[np.float64]
    seed: int | None = None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path | str) -> None:
        """Save dataset to a compressed .npz file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta_str = json.dumps(
            {
                "case_name": self.case_name,
                "param_type": self.param_type,
                "param_config": self.param_config,
                "n_params": self.n_params,
                "seed": self.seed,
            }
        )
        np.savez_compressed(path, X=self.X, Y=self.Y, meta=np.array([meta_str], dtype=object))

    @classmethod
    def load(cls, path: Path | str) -> "AssemblyDataset":
        """Load dataset from a .npz file."""
        path = Path(path)
        data = np.load(path, allow_pickle=True)
        meta = json.loads(str(data["meta"][0]))
        return cls(
            case_name=meta["case_name"],
            param_type=meta["param_type"],
            param_config=meta.get("param_config", {}),
            n_params=int(meta["n_params"]),
            X=data["X"],
            Y=data["Y"],
            seed=meta.get("seed"),
        )

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def append(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> None:
        """Append one or more (x, y) rows to the dataset in-place.

        Parameters
        ----------
        x
            Shape (d,) or (k, d) -- parameter vector(s).
        y
            Shape (4,) or (k, 4) -- metric vector(s) [WTR, MRR, MTR, TOR].
        """
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        y = np.atleast_2d(np.asarray(y, dtype=np.float64))
        if x.shape[1] != self.n_params:
            raise ValueError(f"x has {x.shape[1]} columns, expected {self.n_params}")
        if y.shape[1] != 4:
            raise ValueError(f"y has {y.shape[1]} columns, expected 4")
        self.X = np.vstack([self.X, x])
        self.Y = np.vstack([self.Y, y])

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_samples(self) -> int:
        """Number of (x, y) pairs in the dataset."""
        return int(self.X.shape[0])

    def metric_array(self, metric: str) -> NDArray[np.float64]:
        """Return the (N,) array for a single named metric."""
        try:
            col = METRIC_NAMES.index(metric)
        except ValueError:
            raise ValueError(f"Unknown metric '{metric}'. Choose from {METRIC_NAMES}") from None
        return self.Y[:, col]

    def __repr__(self) -> str:
        return (
            f"AssemblyDataset(case={self.case_name!r}, "
            f"param={self.param_type!r}, "
            f"n={self.n_samples}, d={self.n_params})"
        )


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------


def generate_dataset(
    case_name: str,
    parameterization: Callable[[NDArray[np.float64]], ConstraintSet],
    n_params: int,
    n_samples: int = 1000,
    seed: int | None = 42,
    n_workers: int = 1,
    progress_callback: ProgressCallback | None = None,
    param_config: dict | None = None,
) -> AssemblyDataset:
    """Generate a labelled dataset for one assembly-parameterization pair.

    Samples ``n_samples`` points via Latin Hypercube Sampling in [-1, 1]^d,
    evaluates each via ``analyze_constraints()``, and stores the resulting
    [WTR, MRR, MTR, TOR] vectors.

    Parameters
    ----------
    case_name
        Assembly identifier (e.g. "case1a_chair_height").
    parameterization
        Callable mapping x in [-1, 1]^d -> ConstraintSet. Should accept
        any of the existing Parameterization classes: PerturbationParameterization,
        RevisionParameterization, PointOnLineParameterization, etc.
    n_params
        Dimensionality d of the parameter space.
    n_samples
        Number of LHS samples to generate and evaluate.
    seed
        Random seed for LHS sampling (ensures reproducibility).
    n_workers
        Number of parallel workers for evaluation. n_workers=1 is sequential.
        n_workers > 1 uses ``multiprocessing.Pool`` with ``imap`` so that the
        progress callback fires per completed sample (in submission order).
        WARNING: multiprocessing requires that ``parameterization`` and
        ``analyze_constraints`` are picklable (no GPU state). Use n_workers=1
        when ``analyze_constraints`` is configured with a GPU accelerator
        (each worker process would race for the same device handle).
    progress_callback
        Optional callable(n_done, n_total) called after each evaluation.
    param_config
        Arbitrary dict stored in the dataset for reproducibility metadata
        (e.g., {"max_delta": 0.5, "constraint_indices": [0, 1, 2]}).

    Returns
    -------
    AssemblyDataset
        Dataset with X (n_samples, d) and Y (n_samples, 4) arrays.
    """
    param_type = type(parameterization).__name__

    # LHS in [-1, 1]^d
    X = _latin_hypercube(n_samples, n_params, seed=seed)
    Y = np.zeros((n_samples, 4), dtype=np.float64)

    if n_workers > 1:
        from multiprocessing import Pool

        # imap preserves submission order so Y[i] aligns with X[i].
        # chunksize amortizes the IPC cost of dispatching tiny tasks.
        chunksize = max(1, n_samples // (n_workers * 4))
        args_iter = ((parameterization, X[i]) for i in range(n_samples))

        with Pool(n_workers) as pool:
            for i, row in enumerate(pool.imap(_eval_one_sample, args_iter, chunksize=chunksize)):
                Y[i] = row
                if progress_callback is not None:
                    progress_callback(i + 1, n_samples)
    else:
        for i in range(n_samples):
            cs = parameterization(X[i])
            res = analyze_constraints(cs)
            Y[i] = _extract_all_metrics(res)
            if progress_callback is not None:
                progress_callback(i + 1, n_samples)

    return AssemblyDataset(
        case_name=case_name,
        param_type=param_type,
        param_config=param_config or {},
        n_params=n_params,
        X=X,
        Y=Y,
        seed=seed,
    )
