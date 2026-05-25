"""Per-assembly persistent ML surrogate models for KST resistance prediction.

Trains and stores a reusable surrogate that maps constraint parameter vectors
to resistance metrics [WTR, MRR, MTR, TOR], bypassing the expensive KST pipeline
during optimization. Unlike the transient surrogates in surrogate.py (which
sample-train-discard within one call), these models are serialized and can be
loaded in future sessions.

Model types:
- "rf"        : Random Forest on raw parameters (baseline)
- "pca_ridge" : PCA reduction + Ridge regression (Dr. Eka's suggestion; interpretable)
- "pca_rf"    : PCA reduction + Random Forest (default; recommended)
- "gp"        : Gaussian Process on PCA-reduced space (small-d only)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution

from ..constraints import ConstraintSet
from ..pipeline import analyze_constraints
from ..rating import RatingResults
from .pca_dataset import METRIC_NAMES, AssemblyDataset, _extract_all_metrics
from .surrogate import SurrogateResult, _latin_hypercube

try:
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False
    PCA = None  # type: ignore[misc, assignment]
    RandomForestRegressor = None  # type: ignore[misc, assignment]
    Ridge = None  # type: ignore[misc, assignment]
    StandardScaler = None  # type: ignore[misc, assignment]

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel
    _HAS_GP = True
except ImportError:
    _HAS_GP = False
    GaussianProcessRegressor = None  # type: ignore[misc, assignment]

try:
    import joblib
    _HAS_JOBLIB = True
except ImportError:
    _HAS_JOBLIB = False


def _require_sklearn() -> None:
    if not _HAS_SKLEARN:
        raise ImportError(
            "pca_surrogate requires scikit-learn; install with: pip install scikit-learn"
        )


@dataclass
class ModelMetrics:
    """Per-metric performance statistics for one trained model."""
    r2_train: dict[str, float] = field(default_factory=dict)
    r2_test: dict[str, float] = field(default_factory=dict)
    mae_test: dict[str, float] = field(default_factory=dict)
    mre_test: dict[str, float] = field(default_factory=dict)  # mean relative error

    def summary_table(self) -> str:
        """Formatted table of train/test R^2 and test MAE."""
        lines = [
            f"{'Metric':<8}  {'R²_train':>8}  {'R²_test':>8}  {'MAE_test':>10}",
            "-" * 42,
        ]
        for m in METRIC_NAMES:
            lines.append(
                f"{m:<8}  {self.r2_train.get(m, float('nan')):>8.4f}  "
                f"{self.r2_test.get(m, float('nan')):>8.4f}  "
                f"{self.mae_test.get(m, float('nan')):>10.4f}"
            )
        return "\n".join(lines)


@dataclass
class PersistentSurrogateModel:
    """Trained, serializable surrogate for one assembly-parameterization pair.

    Attributes
    ----------
    case_name
        Assembly identifier.
    param_type
        Parameterization class name.
    model_type
        One of "rf", "pca_ridge", "pca_rf", "gp".
    n_params
        Dimensionality of the input parameter space.
    pca_transform
        Fitted PCA object (if model_type uses PCA reduction), else None.
    scaler_X
        Fitted StandardScaler for input standardization.
    models
        Dict mapping metric name -> fitted sklearn regressor.
    train_size, test_size
        Number of training/test samples.
    metrics
        Per-metric performance statistics.
    """

    case_name: str
    param_type: str
    model_type: str
    n_params: int
    pca_transform: Any  # sklearn PCA | None
    scaler_X: Any       # sklearn StandardScaler
    models: dict[str, Any]
    train_size: int
    test_size: int
    metrics: ModelMetrics

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Standardize then optionally apply PCA reduction."""
        X_std = self.scaler_X.transform(X)
        if self.pca_transform is not None:
            return self.pca_transform.transform(X_std)
        return X_std

    def predict(self, x: NDArray[np.float64]) -> dict[str, float]:
        """Predict all metrics for a single parameter vector x.

        Parameters
        ----------
        x
            Shape (d,) parameter vector in [-1, 1]^d.

        Returns
        -------
        dict with keys "WTR", "MRR", "MTR", "TOR".
        """
        X_in = np.asarray(x, dtype=np.float64).reshape(1, -1)
        X_tr = self._transform(X_in)
        return {
            m: float(self.models[m].predict(X_tr)[0])
            for m in METRIC_NAMES
        }

    def predict_batch(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict metrics for multiple parameter vectors.

        Parameters
        ----------
        X
            Shape (N, d) parameter matrix.

        Returns
        -------
        NDArray shape (N, 4) -- columns correspond to METRIC_NAMES order.
        """
        X_arr = np.asarray(X, dtype=np.float64)
        X_tr = self._transform(X_arr)
        preds = np.column_stack([
            self.models[m].predict(X_tr) for m in METRIC_NAMES
        ])
        return preds

    def predict_metric(self, X: NDArray[np.float64], metric: str) -> NDArray[np.float64]:
        """Predict a single metric for a batch of parameter vectors.

        Returns shape (N,).
        """
        if metric not in METRIC_NAMES:
            raise ValueError(f"Unknown metric '{metric}'. Choose from {METRIC_NAMES}")
        X_arr = np.asarray(X, dtype=np.float64)
        X_tr = self._transform(X_arr)
        return np.asarray(self.models[metric].predict(X_tr), dtype=np.float64)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path | str) -> None:
        """Serialize the model to a .joblib file."""
        if not _HAS_JOBLIB:
            raise ImportError("Saving requires joblib; install with: pip install joblib")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path | str) -> "PersistentSurrogateModel":
        """Load a previously saved model."""
        if not _HAS_JOBLIB:
            raise ImportError("Loading requires joblib; install with: pip install joblib")
        return joblib.load(Path(path))

    def __repr__(self) -> str:
        r2s = [f"{m}={self.metrics.r2_test.get(m, float('nan')):.3f}" for m in METRIC_NAMES]
        return (
            f"PersistentSurrogateModel("
            f"case={self.case_name!r}, type={self.model_type!r}, "
            f"n={self.train_size + self.test_size}, d={self.n_params}, "
            f"test_R² [{', '.join(r2s)}])"
        )


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def _compute_model_metrics(
    models: dict[str, Any],
    X_train_tr: NDArray,
    y_train: dict[str, NDArray],
    X_test_tr: NDArray,
    y_test: dict[str, NDArray],
) -> ModelMetrics:
    """Compute R^2, MAE, MRE for each metric on train and test sets."""
    mm = ModelMetrics()
    for m in METRIC_NAMES:
        y_tr_pred = models[m].predict(X_train_tr)
        y_te_pred = models[m].predict(X_test_tr)

        mm.r2_train[m] = float(r2_score(y_train[m], y_tr_pred))
        mm.r2_test[m] = float(r2_score(y_test[m], y_te_pred))
        mm.mae_test[m] = float(mean_absolute_error(y_test[m], y_te_pred))
        y_te_true = y_test[m]
        nonzero = y_te_true != 0
        if np.any(nonzero):
            mm.mre_test[m] = float(
                np.mean(np.abs((y_te_pred[nonzero] - y_te_true[nonzero]) / y_te_true[nonzero]))
            )
        else:
            mm.mre_test[m] = 0.0
    return mm


def train_surrogate(
    dataset: AssemblyDataset,
    model_type: str = "pca_rf",
    n_pca_components: int | float | None = 0.95,
    test_frac: float = 0.2,
    seed: int | None = 42,
) -> PersistentSurrogateModel:
    """Train a persistent surrogate model from an AssemblyDataset.

    Parameters
    ----------
    dataset
        Source (X, Y) dataset.
    model_type
        One of "rf", "pca_ridge", "pca_rf", "gp".
    n_pca_components
        Number of PCA components (int) or variance fraction (float in (0, 1]).
        Ignored for model_type "rf" (no PCA). If None, PCA is skipped.
    test_frac
        Fraction of samples held out for testing.
    seed
        Random seed for train/test split and model training.

    Returns
    -------
    PersistentSurrogateModel
        Fitted model with performance metrics.
    """
    _require_sklearn()

    if model_type not in ("rf", "pca_ridge", "pca_rf", "gp"):
        raise ValueError(f"Unknown model_type {model_type!r}. Choose from 'rf', 'pca_ridge', 'pca_rf', 'gp'.")
    if model_type == "gp" and not _HAS_GP:
        raise ImportError("model_type='gp' requires scikit-learn with GaussianProcessRegressor.")

    X = dataset.X.astype(np.float64)
    Y = dataset.Y.astype(np.float64)
    N, d = X.shape

    # --- Train/test split ---
    idx = np.arange(N)
    idx_train, idx_test = train_test_split(idx, test_size=test_frac, random_state=seed)

    X_train, X_test = X[idx_train], X[idx_test]
    y_train_dict = {m: Y[idx_train, i] for i, m in enumerate(METRIC_NAMES)}
    y_test_dict = {m: Y[idx_test, i] for i, m in enumerate(METRIC_NAMES)}

    # --- Standardize X ---
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_test_std = scaler.transform(X_test)

    # --- Optional PCA reduction ---
    pca_obj = None
    use_pca = model_type in ("pca_ridge", "pca_rf", "gp") and n_pca_components is not None

    if use_pca:
        if isinstance(n_pca_components, float):
            pca_obj = PCA(n_components=n_pca_components, svd_solver="full")
        else:
            pca_obj = PCA(n_components=min(int(n_pca_components), min(len(idx_train), d)), svd_solver="full")
        X_train_tr = pca_obj.fit_transform(X_train_std)
        X_test_tr = pca_obj.transform(X_test_std)
    else:
        X_train_tr = X_train_std
        X_test_tr = X_test_std

    # --- Train one model per metric ---
    models: dict[str, Any] = {}

    for metric in METRIC_NAMES:
        y_tr = y_train_dict[metric]

        if model_type == "rf":
            mdl = RandomForestRegressor(
                n_estimators=200,
                max_depth=None,
                min_samples_leaf=2,
                random_state=seed,
                n_jobs=1,  # n_jobs=1 avoids joblib compat warnings when predict is called from scipy workers
            )
        elif model_type == "pca_ridge":
            mdl = Ridge(alpha=1.0)
        elif model_type == "pca_rf":
            mdl = RandomForestRegressor(
                n_estimators=200,
                max_depth=None,
                min_samples_leaf=2,
                random_state=seed,
                n_jobs=1,  # n_jobs=1 avoids joblib compat warnings when predict is called from scipy workers
            )
        elif model_type == "gp":
            kernel = Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-3)
            mdl = GaussianProcessRegressor(
                kernel=kernel,
                alpha=1e-6,
                normalize_y=True,
                n_restarts_optimizer=3,
                random_state=seed,
            )

        mdl.fit(X_train_tr, y_tr)
        models[metric] = mdl

    # --- Compute performance metrics ---
    mm = _compute_model_metrics(models, X_train_tr, y_train_dict, X_test_tr, y_test_dict)

    return PersistentSurrogateModel(
        case_name=dataset.case_name,
        param_type=dataset.param_type,
        model_type=model_type,
        n_params=d,
        pca_transform=pca_obj,
        scaler_X=scaler,
        models=models,
        train_size=len(idx_train),
        test_size=len(idx_test),
        metrics=mm,
    )


def compare_models(
    dataset: AssemblyDataset,
    model_types: list[str] | None = None,
    n_pca_components: int | float = 0.95,
    test_frac: float = 0.2,
    seed: int | None = 42,
) -> dict[str, PersistentSurrogateModel]:
    """Train multiple model types and return a comparison dict.

    Parameters
    ----------
    dataset
        Source (X, Y) dataset.
    model_types
        List of model types to train. Defaults to ["rf", "pca_ridge", "pca_rf"].
    n_pca_components, test_frac, seed
        Forwarded to train_surrogate().

    Returns
    -------
    dict mapping model_type -> PersistentSurrogateModel.
    """
    _require_sklearn()
    if model_types is None:
        model_types = ["rf", "pca_ridge", "pca_rf"]
    return {
        mt: train_surrogate(
            dataset,
            model_type=mt,
            n_pca_components=n_pca_components,
            test_frac=test_frac,
            seed=seed,
        )
        for mt in model_types
    }


def print_comparison(models_dict: dict[str, PersistentSurrogateModel]) -> None:
    """Print a side-by-side comparison table of model performance."""
    print(f"\n{'Model':<12} {'Metric':<8} {'R²_train':>8} {'R²_test':>8} {'MAE_test':>10}")
    print("-" * 54)
    for mt, model in models_dict.items():
        for m in METRIC_NAMES:
            print(
                f"{mt:<12} {m:<8} "
                f"{model.metrics.r2_train.get(m, float('nan')):>8.4f} "
                f"{model.metrics.r2_test.get(m, float('nan')):>8.4f} "
                f"{model.metrics.mae_test.get(m, float('nan')):>10.4f}"
            )
    print()


# ---------------------------------------------------------------------------
# Optimization using a persistent surrogate
# ---------------------------------------------------------------------------

def optimize_with_persistent_surrogate(
    model: PersistentSurrogateModel,
    parameterization: Callable[[NDArray[np.float64]], ConstraintSet],
    bounds: list[tuple[float, float]],
    objective: str = "TOR",
    n_validate: int = 10,
    n_surrogate_evals: int = 5000,
    seed: int | None = None,
) -> SurrogateResult:
    """Optimize using a pre-trained persistent surrogate -- no training needed.

    Replaces the 300+ training evaluations from the transient surrogates with
    zero training cost. Only ``n_validate`` real evaluations are needed to
    confirm the surrogate's top candidates.

    Parameters
    ----------
    model
        Trained PersistentSurrogateModel.
    parameterization
        Callable mapping x -> ConstraintSet.
    bounds
        Per-dimension (low, high) bounds (typically (-1, 1) for each).
    objective
        Metric to maximize: "TOR", "WTR", "MRR", or "MTR".
    n_validate
        Number of surrogate top-k candidates to validate with the real pipeline.
    n_surrogate_evals
        Max evaluations when optimizing the surrogate via DE.
    seed
        Random seed for DE.

    Returns
    -------
    SurrogateResult
        Best x, ConstraintSet, RatingResults, and eval counts.
    """
    if objective not in METRIC_NAMES:
        raise ValueError(f"Unknown objective '{objective}'. Choose from {METRIC_NAMES}")

    d = len(bounds)
    rng = np.random.default_rng(seed)

    # --- Optimize surrogate via Differential Evolution (very cheap) ---
    def neg_pred(x: NDArray[np.float64]) -> float:
        return -float(model.predict_metric(x.reshape(1, -1), objective)[0])

    # Suppress sklearn joblib compatibility warnings that appear when sklearn's
    # predict() is called from within scipy's DE workers.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
        de_result = differential_evolution(
            neg_pred,
            bounds,
            maxiter=max(1, n_surrogate_evals // (d * 10)),
            popsize=min(20, max(5, 5 * d)),
            seed=rng,
            polish=True,
            atol=1e-8,
            tol=1e-8,
            updating="deferred",
            workers=1,
            disp=False,
        )

    # --- Generate a pool of top candidates from random LHS + DE result ---
    n_pool = max(n_validate * 10, 200)
    X_pool = _latin_hypercube(n_pool, d, seed=seed)
    # Scale pool to actual bounds
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    X_pool_scaled = lo + (X_pool + 1.0) / 2.0 * (hi - lo)
    X_pool_scaled = np.vstack([X_pool_scaled, de_result.x.reshape(1, -1)])

    preds = model.predict_metric(X_pool_scaled, objective)
    top_idx = np.argsort(-preds)[:n_validate]

    # --- Validate top candidates with real pipeline ---
    best_metric = float("-inf")
    best_x = X_pool_scaled[top_idx[0]].copy()
    best_rating: RatingResults | None = None
    history: list[tuple[NDArray[np.float64], float]] = []

    for idx in top_idx:
        x = X_pool_scaled[idx]
        cs = parameterization(x)
        res = analyze_constraints(cs)
        val_wtr = res.WTR
        val_mrr = res.MRR
        val_mtr = res.MTR
        val_tor = res.TOR if res.TOR != float("inf") else 0.0
        metric_map = {"WTR": val_wtr, "MRR": val_mrr, "MTR": val_mtr, "TOR": val_tor}
        val = metric_map[objective]
        history.append((x.copy(), val))
        if val > best_metric:
            best_metric = val
            best_x = x.copy()
            best_rating = res

    if best_rating is None:
        best_constraints = parameterization(best_x)
        best_rating = analyze_constraints(best_constraints)
    else:
        best_constraints = parameterization(best_x)

    return SurrogateResult(
        best_x=best_x,
        best_constraints=best_constraints,
        best_rating=best_rating,
        n_real_evals=n_validate,
        n_surrogate_evals=n_surrogate_evals,
        model_r2=float(model.metrics.r2_test.get(objective, 0.0)),
        history=history,
    )


# ---------------------------------------------------------------------------
# Landscape visualization
# ---------------------------------------------------------------------------

def predict_landscape(
    model: PersistentSurrogateModel,
    param_ranges: list[tuple[float, float]],
    resolution: int = 50,
    fixed_params: dict[int, float] | None = None,
    metric: str = "TOR",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Generate a grid of surrogate predictions for metric landscape visualization.

    For 1D or 2D sweeps: sweep the first two non-fixed dimensions while
    holding all others at ``fixed_params`` (or 0.0 by default).

    Parameters
    ----------
    model
        Trained PersistentSurrogateModel.
    param_ranges
        List of (low, high) per dimension. Must have length == model.n_params.
    resolution
        Number of grid points per free dimension.
    fixed_params
        Dict of {param_index: value} for dimensions to hold constant.
        Dimensions not listed here are the "free" dimensions swept in the grid.
    metric
        Metric to predict.

    Returns
    -------
    (grid_X, pred_Y)
        grid_X: (resolution^n_free, d) parameter array
        pred_Y: (resolution^n_free,) predicted metric values
    """
    if metric not in METRIC_NAMES:
        raise ValueError(f"Unknown metric '{metric}'")

    d = model.n_params
    if len(param_ranges) != d:
        raise ValueError(f"param_ranges has {len(param_ranges)} entries, expected {d}")

    fixed = fixed_params or {}
    free_dims = [i for i in range(d) if i not in fixed]

    if not free_dims:
        raise ValueError("All dimensions are fixed; nothing to sweep.")

    n_free = len(free_dims)
    # Only sweep first 2 free dims for grids; remaining free dims are set to 0
    sweep_dims = free_dims[:2]

    if n_free == 1:
        lo, hi = param_ranges[sweep_dims[0]]
        grid_vals = np.linspace(lo, hi, resolution)
        X_grid = np.zeros((resolution, d), dtype=np.float64)
        for j, val in fixed.items():
            X_grid[:, j] = val
        X_grid[:, sweep_dims[0]] = grid_vals
    else:
        lo0, hi0 = param_ranges[sweep_dims[0]]
        lo1, hi1 = param_ranges[sweep_dims[1]]
        g0, g1 = np.meshgrid(
            np.linspace(lo0, hi0, resolution),
            np.linspace(lo1, hi1, resolution),
        )
        n_points = resolution * resolution
        X_grid = np.zeros((n_points, d), dtype=np.float64)
        for j, val in fixed.items():
            X_grid[:, j] = val
        X_grid[:, sweep_dims[0]] = g0.ravel()
        X_grid[:, sweep_dims[1]] = g1.ravel()

    pred_Y = model.predict_metric(X_grid, metric)
    return X_grid, pred_Y
