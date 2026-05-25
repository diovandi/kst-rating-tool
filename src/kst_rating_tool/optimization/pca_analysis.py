"""PCA analysis of assembly datasets for interpretability and dimensionality reduction.

Applies PCA to the parameter space X of an AssemblyDataset to reveal:
- The effective dimensionality of each assembly's design space
- Which constraint parameters (directions) most influence resistance metrics
- Whether a low-dimensional surrogate is justified

These results are publishable independently of ML model performance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

import warnings

from .pca_dataset import METRIC_NAMES, AssemblyDataset

try:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
except ImportError:
    PCA = None  # type: ignore[misc, assignment]
    StandardScaler = None  # type: ignore[misc, assignment]

try:
    from scipy.stats import pearsonr, spearmanr
    _HAS_SCIPY_STATS = True
except ImportError:
    _HAS_SCIPY_STATS = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


@dataclass
class PCAResult:
    """Result of PCA analysis on an AssemblyDataset.

    Attributes
    ----------
    case_name
        Assembly identifier.
    param_type
        Parameterization class name.
    n_samples
        Number of samples in the dataset.
    n_params
        Original dimensionality d.
    n_components
        Number of principal components retained.
    explained_variance_ratio
        (n_components,) fraction of variance explained by each PC.
    cumulative_variance
        (n_components,) cumulative sum of explained_variance_ratio.
    components
        (n_components, d) principal directions in the original parameter space.
        Each row is a unit vector; components[0] captures the most variance.
    param_importance
        (d,) per-parameter importance score = sum(|loading| * variance_explained)
        across all retained components. Larger -> more influential.
    metric_correlations
        (d, 4) Pearson correlation coefficients between each raw parameter and
        each metric [WTR, MRR, MTR, TOR].
    spearman_correlations
        (d, 4) Spearman rank correlations (captures monotone nonlinear relationships).
    pc_metric_correlations
        (n_components, 4) Pearson correlation between each PC score and each metric.
    pca_model
        Fitted sklearn PCA object (use for transform/inverse_transform).
    scaler
        Fitted StandardScaler used to standardize X before PCA.
    """

    case_name: str
    param_type: str
    n_samples: int
    n_params: int
    n_components: int
    explained_variance_ratio: NDArray[np.float64]
    cumulative_variance: NDArray[np.float64]
    components: NDArray[np.float64]
    param_importance: NDArray[np.float64]
    metric_correlations: NDArray[np.float64]
    spearman_correlations: NDArray[np.float64]
    pc_metric_correlations: NDArray[np.float64]
    pca_model: Any  # sklearn PCA
    scaler: Any     # sklearn StandardScaler

    def n_components_for_variance(self, threshold: float = 0.95) -> int:
        """Return number of PCs needed to explain at least ``threshold`` variance."""
        idx = np.searchsorted(self.cumulative_variance, threshold)
        return int(min(idx + 1, self.n_components))

    def top_params(self, n: int = 10) -> list[int]:
        """Return indices of the n most important parameters."""
        return list(np.argsort(-self.param_importance)[:n])

    def summary(self) -> str:
        """Human-readable summary of PCA results."""
        n90 = self.n_components_for_variance(0.90)
        n95 = self.n_components_for_variance(0.95)
        n99 = self.n_components_for_variance(0.99)
        lines = [
            f"PCA Summary: {self.case_name} / {self.param_type}",
            f"  Samples: {self.n_samples}, Parameters: {self.n_params}",
            f"  PCs for 90% variance: {n90}",
            f"  PCs for 95% variance: {n95}",
            f"  PCs for 99% variance: {n99}",
            f"  Effective dimensionality (95%): {n95}/{self.n_params} = "
            f"{100 * n95 / self.n_params:.1f}%",
        ]
        lines.append("  Top 5 most important parameters:")
        for rank, idx in enumerate(self.top_params(5)):
            lines.append(
                f"    #{rank + 1}: param[{idx}]  importance={self.param_importance[idx]:.4f}"
            )
        return "\n".join(lines)


def analyze_pca(
    dataset: AssemblyDataset,
    n_components: int | float = 0.95,
) -> PCAResult:
    """Perform PCA on the parameter matrix X and correlate with metrics Y.

    Parameters
    ----------
    dataset
        AssemblyDataset with X (N, d) and Y (N, 4).
    n_components
        If float in (0, 1]: retain components explaining this fraction of variance.
        If int: retain exactly this many components.

    Returns
    -------
    PCAResult
        Full PCA analysis with correlations, importance scores, and fitted models.
    """
    if PCA is None or StandardScaler is None:
        raise ImportError(
            "analyze_pca requires scikit-learn; install with: pip install scikit-learn"
        )

    X = dataset.X
    Y = dataset.Y
    N, d = X.shape

    # --- 1. Standardize X ---
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)

    # --- 2. Fit PCA ---
    if isinstance(n_components, float):
        pca = PCA(n_components=n_components, svd_solver="full")
    else:
        pca = PCA(n_components=min(n_components, min(N, d)), svd_solver="full")
    pca.fit(X_std)

    n_comp = pca.n_components_
    evr = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)
    cumvar = np.cumsum(evr)
    components = np.asarray(pca.components_, dtype=np.float64)  # (n_comp, d)

    # --- 3. Per-parameter importance ---
    # Importance of param j = sum over PCs of |loading_j_on_pc| * variance_explained_by_pc
    param_importance = np.sum(np.abs(components) * evr[:, np.newaxis], axis=0)  # (d,)

    # --- 4. Pearson correlations between raw params and metrics ---
    metric_correlations = np.zeros((d, 4), dtype=np.float64)
    spearman_correlations = np.zeros((d, 4), dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # suppress ConstantInputWarning for degenerate metrics
        for j in range(d):
            for m in range(4):
                x_col = X[:, j]
                y_col = Y[:, m]
                if np.std(x_col) > 0 and np.std(y_col) > 0:
                    if _HAS_SCIPY_STATS:
                        r_p, _ = pearsonr(x_col, y_col)
                        r_s, _ = spearmanr(x_col, y_col)
                    else:
                        # Fallback: manual Pearson
                        r_p = float(np.corrcoef(x_col, y_col)[0, 1])
                        r_s = r_p  # can't compute Spearman without scipy
                    metric_correlations[j, m] = r_p if np.isfinite(r_p) else 0.0
                    spearman_correlations[j, m] = r_s if np.isfinite(r_s) else 0.0

    # --- 5. PC scores correlated with metrics ---
    X_pca = pca.transform(X_std)  # (N, n_comp)
    pc_metric_correlations = np.zeros((n_comp, 4), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(n_comp):
            for m in range(4):
                x_col = X_pca[:, k]
                y_col = Y[:, m]
                if np.std(x_col) > 0 and np.std(y_col) > 0:
                    if _HAS_SCIPY_STATS:
                        r_p, _ = pearsonr(x_col, y_col)
                    else:
                        r_p = float(np.corrcoef(x_col, y_col)[0, 1])
                    pc_metric_correlations[k, m] = r_p if np.isfinite(r_p) else 0.0

    return PCAResult(
        case_name=dataset.case_name,
        param_type=dataset.param_type,
        n_samples=N,
        n_params=d,
        n_components=n_comp,
        explained_variance_ratio=evr,
        cumulative_variance=cumvar,
        components=components,
        param_importance=param_importance,
        metric_correlations=metric_correlations,
        spearman_correlations=spearman_correlations,
        pc_metric_correlations=pc_metric_correlations,
        pca_model=pca,
        scaler=scaler,
    )


def plot_pca_results(
    pca_result: PCAResult,
    dataset: AssemblyDataset,
    output_dir: Path | str | None = None,
    target_metric: str = "TOR",
    show: bool = False,
) -> None:
    """Generate publication-quality PCA analysis plots.

    Produces five figures:
    1. Scree plot -- explained variance per component
    2. Cumulative variance -- PCs needed for 90/95/99% variance
    3. Parameter importance -- bar chart of most influential parameters
    4. PC1 vs PC2 scatter colored by target metric
    5. Correlation heatmap -- parameters vs metrics (Pearson)

    Parameters
    ----------
    pca_result
        PCAResult from analyze_pca().
    dataset
        The source AssemblyDataset (used for PC scatter data).
    output_dir
        Directory to save figures. If None, figures are not saved.
    target_metric
        Metric to use for coloring the PC1 vs PC2 scatter ("WTR", "MRR", "MTR", "TOR").
    show
        If True, call plt.show() after each figure (interactive mode).
    """
    if not _HAS_MPL:
        raise ImportError("plot_pca_results requires matplotlib; install with: pip install matplotlib")

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    title_prefix = f"{pca_result.case_name} / {pca_result.param_type}"
    n_comp = pca_result.n_components
    comp_indices = np.arange(1, n_comp + 1)

    # ---- Figure 1: Scree plot ----
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    ax1.bar(comp_indices[:min(n_comp, 30)], pca_result.explained_variance_ratio[:30],
            color="steelblue", alpha=0.8, edgecolor="white")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Explained Variance Ratio")
    ax1.set_title(f"Scree Plot\n{title_prefix}")
    ax1.set_xticks(comp_indices[:min(n_comp, 30)])
    fig1.tight_layout()
    if output_dir is not None:
        fig1.savefig(output_dir / f"{pca_result.case_name}_{pca_result.param_type}_scree.png",
                     dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig1)

    # ---- Figure 2: Cumulative variance ----
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.plot(comp_indices, pca_result.cumulative_variance * 100, "o-",
             color="steelblue", linewidth=2, markersize=4)
    for thresh, color, label in [(90, "orange", "90%"), (95, "red", "95%"), (99, "purple", "99%")]:
        n_needed = pca_result.n_components_for_variance(thresh / 100)
        ax2.axhline(thresh, color=color, linestyle="--", linewidth=1, alpha=0.7, label=f"{label} ({n_needed} PCs)")
    ax2.set_xlabel("Number of Principal Components")
    ax2.set_ylabel("Cumulative Explained Variance (%)")
    ax2.set_title(f"Cumulative Variance\n{title_prefix}")
    ax2.legend(fontsize=9)
    ax2.set_ylim(0, 105)
    fig2.tight_layout()
    if output_dir is not None:
        fig2.savefig(output_dir / f"{pca_result.case_name}_{pca_result.param_type}_cumvar.png",
                     dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig2)

    # ---- Figure 3: Parameter importance (top 20) ----
    n_show = min(20, pca_result.n_params)
    top_idx = np.argsort(-pca_result.param_importance)[:n_show]
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    ax3.bar(np.arange(n_show), pca_result.param_importance[top_idx],
            color="steelblue", alpha=0.8, edgecolor="white")
    ax3.set_xticks(np.arange(n_show))
    ax3.set_xticklabels([f"p[{i}]" for i in top_idx], rotation=45, ha="right", fontsize=8)
    ax3.set_ylabel("Importance Score\n(sum |loading| × variance)")
    ax3.set_title(f"Parameter Importance (Top {n_show})\n{title_prefix}")
    fig3.tight_layout()
    if output_dir is not None:
        fig3.savefig(output_dir / f"{pca_result.case_name}_{pca_result.param_type}_importance.png",
                     dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig3)

    # ---- Figure 4: PC1 vs PC2 scatter colored by target metric ----
    X_std = pca_result.scaler.transform(dataset.X)
    X_pca = pca_result.pca_model.transform(X_std)
    try:
        metric_col = METRIC_NAMES.index(target_metric)
    except ValueError:
        metric_col = 3  # TOR
    metric_vals = dataset.Y[:, metric_col]

    fig4, ax4 = plt.subplots(figsize=(7, 5))
    if n_comp >= 2:
        sc = ax4.scatter(X_pca[:, 0], X_pca[:, 1], c=metric_vals, cmap="viridis",
                         alpha=0.6, s=12, linewidths=0)
        plt.colorbar(sc, ax=ax4, label=target_metric)
        ax4.set_xlabel(f"PC1 ({pca_result.explained_variance_ratio[0] * 100:.1f}% var)")
        ax4.set_ylabel(f"PC2 ({pca_result.explained_variance_ratio[1] * 100:.1f}% var)")
    else:
        sc = ax4.scatter(X_pca[:, 0], np.zeros(len(X_pca)), c=metric_vals, cmap="viridis",
                         alpha=0.6, s=12, linewidths=0)
        plt.colorbar(sc, ax=ax4, label=target_metric)
        ax4.set_xlabel(f"PC1 ({pca_result.explained_variance_ratio[0] * 100:.1f}% var)")
        ax4.set_ylabel("(only 1 component)")
    ax4.set_title(f"PC1 vs PC2, colored by {target_metric}\n{title_prefix}")
    fig4.tight_layout()
    if output_dir is not None:
        fig4.savefig(
            output_dir / f"{pca_result.case_name}_{pca_result.param_type}_pc_scatter_{target_metric}.png",
            dpi=150, bbox_inches="tight",
        )
    if show:
        plt.show()
    plt.close(fig4)

    # ---- Figure 5: Correlation heatmap (top 15 params x 4 metrics) ----
    n_heat = min(15, pca_result.n_params)
    top_heat_idx = np.argsort(-pca_result.param_importance)[:n_heat]
    corr_sub = pca_result.metric_correlations[top_heat_idx, :]  # (n_heat, 4)

    fig5, ax5 = plt.subplots(figsize=(6, max(4, n_heat // 2)))
    im = ax5.imshow(corr_sub, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax5, label="Pearson r")
    ax5.set_xticks(np.arange(4))
    ax5.set_xticklabels(METRIC_NAMES)
    ax5.set_yticks(np.arange(n_heat))
    ax5.set_yticklabels([f"p[{i}]" for i in top_heat_idx], fontsize=8)
    ax5.set_title(f"Param-Metric Correlations (Top {n_heat} params)\n{title_prefix}")
    for i in range(n_heat):
        for j in range(4):
            ax5.text(j, i, f"{corr_sub[i, j]:.2f}", ha="center", va="center",
                     fontsize=7, color="black" if abs(corr_sub[i, j]) < 0.5 else "white")
    fig5.tight_layout()
    if output_dir is not None:
        fig5.savefig(
            output_dir / f"{pca_result.case_name}_{pca_result.param_type}_corr_heatmap.png",
            dpi=150, bbox_inches="tight",
        )
    if show:
        plt.show()
    plt.close(fig5)


# ---------------------------------------------------------------------------
# Correlation analysis helpers (Dr. Eka follow-up, April 2026)
# ---------------------------------------------------------------------------

def print_correlation_table(
    result: PCAResult,
    threshold: float = 0.10,
) -> None:
    """Print full d×4 correlation table sorted by max |r| across metrics.

    Parameters with max|r| < threshold are marked [LOW].
    """
    d = result.n_params
    max_abs_r = np.max(np.abs(result.metric_correlations), axis=1)
    order = np.argsort(-max_abs_r)

    col_w = 8
    header = f"  {'param':>8}  " + "  ".join(
        f"{m+'(P)':>{col_w}} {m+'(S)':>{col_w}}" for m in METRIC_NAMES
    ) + f"  {'max|r|':>{col_w}}"
    sep = "-" * len(header)

    print(f"\nCorrelation Table: {result.case_name} / {result.param_type}")
    print(sep)
    print(header)
    print(sep)
    for idx in order:
        cols = "  ".join(
            f"{result.metric_correlations[idx, m]:>{col_w}.3f} "
            f"{result.spearman_correlations[idx, m]:>{col_w}.3f}"
            for m in range(4)
        )
        flag = "  [LOW]" if max_abs_r[idx] < threshold else ""
        print(f"  p[{idx:>3}]  {cols}  {max_abs_r[idx]:>{col_w}.3f}{flag}")
    print(sep)
    n_low = int(np.sum(max_abs_r < threshold))
    print(
        f"  {d - n_low}/{d} params above threshold |r| >= {threshold:.2f}  "
        f"({n_low} flagged [LOW])\n"
    )


def export_correlation_csv(
    result: PCAResult,
    output_path: "Path | str",
    dataset: "AssemblyDataset | None" = None,
) -> None:
    """Save param-metric correlations (and optionally input-input matrix) to CSV.

    Parameters
    ----------
    result
        PCAResult from analyze_pca().
    output_path
        Path for the param-metric CSV file.
    dataset
        If provided, also writes an input-input Pearson correlation matrix CSV
        next to output_path (stem + ``_input_corr.csv``).
    """
    from pathlib import Path as _Path
    output_path = _Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    d = result.n_params
    max_abs_r = np.max(np.abs(result.metric_correlations), axis=1)
    order = np.argsort(-max_abs_r)

    # --- param-metric CSV ---
    header_parts = ["param_idx"]
    for m in METRIC_NAMES:
        header_parts += [f"{m}_pearson", f"{m}_spearman"]
    header_parts.append("max_abs_pearson")

    rows = [",".join(header_parts)]
    for idx in order:
        row_parts = [str(idx)]
        for m in range(4):
            row_parts += [
                f"{result.metric_correlations[idx, m]:.6f}",
                f"{result.spearman_correlations[idx, m]:.6f}",
            ]
        row_parts.append(f"{max_abs_r[idx]:.6f}")
        rows.append(",".join(row_parts))

    output_path.write_text("\n".join(rows) + "\n")
    print(f"  Saved correlation CSV → {output_path.name}")

    # --- input-input Pearson correlation matrix ---
    if dataset is not None:
        X = dataset.X
        if d == 1:
            corr_matrix = np.array([[1.0]])
        else:
            corr_matrix = np.atleast_2d(np.corrcoef(X, rowvar=False))  # (d, d)
        input_corr_path = output_path.with_name(output_path.stem + "_input_corr.csv")
        header2 = "param_idx," + ",".join(f"p[{j}]" for j in range(d))
        rows2 = [header2]
        for i in range(d):
            rows2.append(
                f"p[{i}]," + ",".join(f"{corr_matrix[i, j]:.6f}" for j in range(d))
            )
        input_corr_path.write_text("\n".join(rows2) + "\n")
        print(f"  Saved input-input correlation CSV → {input_corr_path.name}")


def analyze_per_output_pca(
    dataset: "AssemblyDataset",
    metric_idx: int,
    n_components: "float | int" = 0.95,
) -> dict:
    """PCA on the augmented matrix [X_std | y_i_std] for one output metric.

    Concatenates standardised inputs with one standardised output column and
    fits PCA on the joint matrix.  The loading of the output column on each PC
    (``loadings_on_y``) shows which PCs co-vary with the target — a supervised
    complement to plain X-only PCA.

    Parameters
    ----------
    dataset
        Source AssemblyDataset.
    metric_idx
        Column index into METRIC_NAMES (0=WTR, 1=MRR, 2=MTR, 3=TOR).
    n_components
        Fraction of variance to retain (float) or exact count (int) for the
        returned PCA model. Full-spectrum diagnostics are always computed from
        an unconstrained PCA fit.

    Returns
    -------
    dict with keys: metric, n_needed_95, n_needed_99, evr,
    loadings_on_y, pca, constant_output.
    """
    if PCA is None or StandardScaler is None:
        raise ImportError("analyze_per_output_pca requires scikit-learn")

    if not (0 <= metric_idx < len(METRIC_NAMES)):
        raise ValueError(
            f"metric_idx must be in 0..{len(METRIC_NAMES) - 1}; got {metric_idx}"
        )

    metric_name = METRIC_NAMES[metric_idx]
    X = dataset.X
    y = dataset.Y[:, metric_idx : metric_idx + 1]  # (N, 1)
    N, d = X.shape

    if np.std(y) < 1e-10:
        return {
            "metric": metric_name,
            "n_needed_95": 0,
            "n_needed_99": 0,
            "evr": np.array([], dtype=np.float64),
            "loadings_on_y": np.array([], dtype=np.float64),
            "pca": None,
            "constant_output": True,
        }

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_std = scaler_X.fit_transform(X)
    y_std = scaler_y.fit_transform(y)

    Z = np.hstack([X_std, y_std])  # (N, d+1)

    n_max = min(N, d + 1)
    # Always fit the full joint PCA for reporting so variance thresholds and
    # y-loadings are computed from the complete eigenspectrum.
    full_pca = PCA(n_components=n_max, svd_solver="full")
    full_pca.fit(Z)

    evr = np.asarray(full_pca.explained_variance_ratio_, dtype=np.float64)
    cumvar = np.cumsum(evr)
    components = np.asarray(full_pca.components_, dtype=np.float64)  # (n_max, d+1)
    loadings_on_y = components[:, d]  # weight of y column in each PC

    n_needed_95 = int(min(np.searchsorted(cumvar, 0.95) + 1, len(evr)))
    n_needed_99 = int(min(np.searchsorted(cumvar, 0.99) + 1, len(evr)))

    # Honour the caller's requested dimensionality for the returned PCA model.
    if isinstance(n_components, float):
        if np.isclose(n_components, 1.0):
            pca = full_pca
        else:
            pca = PCA(n_components=n_components, svd_solver="full")
            pca.fit(Z)
    else:
        requested = min(n_components, n_max)
        if requested == n_max:
            pca = full_pca
        else:
            pca = PCA(n_components=requested, svd_solver="full")
            pca.fit(Z)
    return {
        "metric": metric_name,
        "n_needed_95": n_needed_95,
        "n_needed_99": n_needed_99,
        "evr": evr,
        "loadings_on_y": loadings_on_y,
        "pca": pca,
        "constant_output": False,
    }


def select_features_by_correlation(
    result: PCAResult,
    threshold: float = 0.10,
) -> "tuple[NDArray[np.bool_], list[int]]":
    """Return a boolean feature mask: True where max |Pearson r| >= threshold.

    Parameters
    ----------
    result
        PCAResult from analyze_pca().
    threshold
        Minimum max absolute Pearson correlation across all metrics to keep a
        parameter.  Params below this are candidate noise features.

    Returns
    -------
    mask
        Boolean array shape (d,); True = keep.
    dropped
        List of parameter indices flagged as low-correlation (below threshold).
    """
    max_abs_r = np.max(np.abs(result.metric_correlations), axis=1)
    mask = max_abs_r >= threshold
    dropped = [int(i) for i in np.where(~mask)[0]]
    return mask, dropped
