"""
Statistical significance testing for ADR prediction methods.

Runs the Friedman Aligned Ranks test (Garcia & Herrera, 2008) across all
methods x datasets, followed by Holm-corrected pairwise Wilcoxon signed-rank
post-hoc tests.

Usage
-----
    python scripts/run_significance_tests.py \\
        --scores_dir results/scores/ \\
        --output     results/significance.json \\
        --metric     auroc

Score file format
-----------------
One CSV per method, named <method>.csv, placed in --scores_dir:

    dataset,auroc,auprc,f1
    neonatal,0.91,0.88,0.84
    offsides,0.87,0.83,0.79
    adrecs,0.89,0.85,0.81
    twosides,0.90,0.86,0.82

Datasets must be listed in the same order across all method CSV files.
"""

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
from scipy.stats import rankdata


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_scores(
    scores_dir: str,
    metric: str = "auroc",
) -> Tuple[List[str], List[str], np.ndarray]:
    """
    Load per-method score CSV files from *scores_dir*.

    Parameters
    ----------
    scores_dir : str
        Directory containing one CSV per method.
    metric : str
        Column name to extract (e.g. 'auroc', 'auprc', 'f1').

    Returns
    -------
    methods : list[str]
        Method names derived from file stems, sorted alphabetically.
    datasets : list[str]
        Dataset names from the 'dataset' column of the first file read.
    matrix : ndarray, shape (n_datasets, n_methods)
        Score matrix; rows = datasets (blocks), cols = methods (treatments).
    """
    path = Path(scores_dir)
    if not path.is_dir():
        sys.exit(f"[ERROR] scores_dir not found: {scores_dir}")

    csv_files = sorted(path.glob("*.csv"))
    if not csv_files:
        sys.exit(f"[ERROR] No .csv files found in {scores_dir}")

    methods: List[str] = []
    data: Dict[str, Dict[str, float]] = {}   # method -> {dataset: score}

    for csv_file in csv_files:
        method = csv_file.stem
        methods.append(method)
        data[method] = {}
        with open(csv_file, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if "dataset" not in (reader.fieldnames or []):
                sys.exit(
                    f"[ERROR] 'dataset' column missing in {csv_file.name}. "
                    f"Found: {reader.fieldnames}"
                )
            if metric not in (reader.fieldnames or []):
                sys.exit(
                    f"[ERROR] Metric '{metric}' missing in {csv_file.name}. "
                    f"Found: {reader.fieldnames}"
                )
            for row in reader:
                data[method][row["dataset"]] = float(row[metric])

    # Dataset order comes from the first file read
    datasets = list(data[methods[0]].keys())

    # Validate that every method has the same datasets
    for method in methods[1:]:
        missing = set(datasets) - set(data[method].keys())
        if missing:
            sys.exit(
                f"[ERROR] Method '{method}' is missing datasets: {missing}"
            )

    # Build matrix: (n_datasets x n_methods)
    matrix = np.array(
        [[data[method][ds] for method in methods] for ds in datasets],
        dtype=float,
    )
    return methods, datasets, matrix


# ---------------------------------------------------------------------------
# Friedman Aligned Ranks test  (Garcia & Herrera, 2008)
# ---------------------------------------------------------------------------

def friedman_aligned_ranks_test(
    matrix: np.ndarray,
) -> Tuple[float, float, int]:
    """
    Friedman Aligned Ranks test.

    Unlike the standard Friedman test, this variant aligns observations
    across all blocks before ranking, which is more powerful when the
    number of blocks (datasets) is small.

    Reference
    ---------
    Garcia, S., & Herrera, F. (2008). An Extension on "Statistical
    Comparisons of Classifiers over Multiple Data Sets" for all Pairwise
    Comparisons. JMLR, 9, 2677-2694.

    Parameters
    ----------
    matrix : ndarray, shape (n_datasets, n_methods)

    Returns
    -------
    statistic : float   Friedman Aligned Ranks statistic (chi-square approx.)
    p_value   : float
    df        : int     Degrees of freedom = n_methods - 1
    """
    n, k = matrix.shape   # n = blocks (datasets), k = treatments (methods)

    # 1. Align: subtract row (dataset) location from each observation
    row_means = matrix.mean(axis=1, keepdims=True)
    aligned = matrix - row_means                     # shape (n, k)

    # 2. Rank all n*k aligned values jointly (ties: average)
    flat_ranks = rankdata(aligned.ravel())           # shape (n*k,)
    ranks = flat_ranks.reshape(n, k)                 # shape (n, k)

    # 3. Column rank sums  R_j
    R_j = ranks.sum(axis=0)                          # shape (k,)

    # 4. Row rank sums  L_i  (needed for denominator correction)
    L_i = ranks.sum(axis=1)                          # shape (n,)

    nk = n * k
    # Numerator
    numerator = (k - 1) * (
        np.sum(R_j ** 2) - k * (n ** 2) * ((nk + 1) ** 2) / 4.0
    )
    # Denominator
    denominator = (
        k * n * (nk + 1) * (2 * nk + 1) / 6.0
        - (1.0 / k) * np.sum(L_i ** 2)
    )

    if abs(denominator) < 1e-12:
        raise ValueError(
            "Denominator of Friedman Aligned Ranks statistic is zero — "
            "all methods may be producing identical scores."
        )

    fa_stat = numerator / denominator
    df = k - 1
    p_value = float(1.0 - stats.chi2.cdf(fa_stat, df=df))
    return float(fa_stat), p_value, df


# ---------------------------------------------------------------------------
# Holm post-hoc  (Wilcoxon signed-rank pairwise + Holm step-down correction)
# ---------------------------------------------------------------------------

def holm_posthoc(
    matrix: np.ndarray,
    methods: List[str],
    alpha: float = 0.05,
) -> List[Dict]:
    """
    Pairwise Wilcoxon signed-rank tests with Holm step-down correction.

    Parameters
    ----------
    matrix  : ndarray, shape (n_datasets, n_methods)
    methods : list[str]
    alpha   : float  Family-wise error rate (default 0.05)

    Returns
    -------
    comparisons : list of dicts, one per method pair, containing:
        method_a, method_b, W_statistic, p_raw, p_adjusted, significant
    """
    k = matrix.shape[1]
    pairs = list(itertools.combinations(range(k), 2))
    raw: List[Dict] = []

    for i, j in pairs:
        x, y = matrix[:, i], matrix[:, j]
        try:
            w_stat, p_raw = stats.wilcoxon(
                x, y, alternative="two-sided", method="auto"
            )
        except ValueError:
            # Raised when all differences are zero
            w_stat, p_raw = 0.0, 1.0
        raw.append(
            {
                "method_a": methods[i],
                "method_b": methods[j],
                "W_statistic": round(float(w_stat), 4),
                "p_raw": float(p_raw),
            }
        )

    # Holm step-down: sort by p_raw ascending
    raw.sort(key=lambda r: r["p_raw"])
    m = len(raw)
    comparisons: List[Dict] = []
    still_rejecting = True

    for rank_idx, entry in enumerate(raw):
        # Holm-adjusted threshold for this step
        holm_threshold = alpha / (m - rank_idx)
        # Adjusted p-value (for reporting)
        p_adj = min(entry["p_raw"] * (m - rank_idx), 1.0)
        significant = still_rejecting and (entry["p_raw"] <= holm_threshold)
        if not significant:
            still_rejecting = False
        comparisons.append(
            {
                **entry,
                "p_adjusted": round(p_adj, 6),
                "significant": significant,
            }
        )

    # Return in alphabetical order for readability
    comparisons.sort(key=lambda r: (r["method_a"], r["method_b"]))
    return comparisons


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def _print_matrix(datasets: List[str], methods: List[str], matrix: np.ndarray) -> None:
    col_w = 10
    header = f"{'':22}" + "".join(f"{m:>{col_w}}" for m in methods)
    print(header)
    print("-" * len(header))
    for i, ds in enumerate(datasets):
        row = f"{ds:<22}" + "".join(f"{matrix[i, j]:>{col_w}.4f}" for j in range(len(methods)))
        print(row)


def _print_posthoc(comparisons: List[Dict]) -> None:
    print(
        f"\n{'Method A':<22} {'Method B':<22} {'W':>8} "
        f"{'p_raw':>10} {'p_adj':>10} {'Sig':>5}"
    )
    print("-" * 80)
    for c in comparisons:
        flag = "✓" if c["significant"] else " "
        print(
            f"{c['method_a']:<22} {c['method_b']:<22} "
            f"{c['W_statistic']:>8.2f} {c['p_raw']:>10.6f} "
            f"{c['p_adjusted']:>10.6f} {flag:>5}"
        )
    print("-" * 80)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Friedman Aligned Ranks test + Holm post-hoc "
            "for multi-method ADR prediction comparison."
        )
    )
    parser.add_argument(
        "--scores_dir",
        type=str,
        default="results/scores/",
        help="Directory with one <method>.csv per method (default: results/scores/)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/significance.json",
        help="Output JSON path (default: results/significance.json)",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="auroc",
        choices=["auroc", "auprc", "f1"],
        help="Metric column to test (default: auroc)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Family-wise error rate for Holm correction (default: 0.05)",
    )
    args = parser.parse_args()

    # ── Load ────────────────────────────────────────────────────────────────
    print(f"[INFO] Loading '{args.metric}' scores from: {args.scores_dir}")
    methods, datasets, matrix = load_scores(args.scores_dir, metric=args.metric)
    print(f"[INFO] Methods  ({len(methods)}): {methods}")
    print(f"[INFO] Datasets ({len(datasets)}): {datasets}")
    print()
    _print_matrix(datasets, methods, matrix)

    # ── Friedman Aligned Ranks ───────────────────────────────────────────────
    print("\n[INFO] Friedman Aligned Ranks test ...")
    fa_stat, fa_p, fa_df = friedman_aligned_ranks_test(matrix)
    significant_global = fa_p < args.alpha
    print(
        f"       FA = {fa_stat:.4f},  df = {fa_df},  "
        f"p = {fa_p:.6f}  "
        f"({'SIGNIFICANT' if significant_global else 'not significant'} "
        f"at α = {args.alpha})"
    )

    # ── Holm post-hoc ────────────────────────────────────────────────────────
    print("\n[INFO] Holm post-hoc (Wilcoxon signed-rank, pairwise) ...")
    comparisons = holm_posthoc(matrix, methods, alpha=args.alpha)
    n_sig = sum(1 for c in comparisons if c["significant"])
    print(f"       {n_sig} of {len(comparisons)} pairs significant (Holm-adjusted, α = {args.alpha})")
    _print_posthoc(comparisons)

    # ── Save JSON ────────────────────────────────────────────────────────────
    result = {
        "metric": args.metric,
        "alpha": args.alpha,
        "methods": methods,
        "datasets": datasets,
        "score_matrix": matrix.tolist(),
        "friedman_aligned_ranks": {
            "statistic": round(fa_stat, 4),
            "df": fa_df,
            "p_value": round(fa_p, 6),
            "significant_at_alpha": significant_global,
        },
        "holm_posthoc": comparisons,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"\n[INFO] Full results saved to: {out_path}")


if __name__ == "__main__":
    main()
