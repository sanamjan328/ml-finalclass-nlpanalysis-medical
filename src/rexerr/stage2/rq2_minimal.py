"""Step 8: a minimal RQ2 run, reported as a negative result.

Stage 1 found that BPSO, binary GWO and random search keep about 5% of the
chi-squared features and lose about 10 macro-F1 points against using all
``k`` features. Running the full 20-seed design (36,000 to 1,080,000 SVM
fits) would not change that conclusion, so stage 2 keeps one view, one ``k``
and a few seeds, and reports the result honestly.

Design (reuses ``rexerr.selection`` from stage 1 unchanged)
-----------------------------------------------------------
1. **Search sample.** The chi-squared filter and every fitness evaluation use
   a patient sample of the training split (default 2,000 patients), as in
   stage 1. Fitness = 0.99 (1 - macro-F1) + 0.01 |mask| / k on a grouped
   inner hold-out; a mask above 10% of ``k`` is infeasible.
2. **Search.** BPSO, binary GWO and random search share each seed (paired
   initial population) and the 600-evaluation budget from
   ``configs/rq2_selection.yaml``.
3. **Refit on full data.** Each best mask, and the all-``k`` baseline, is
   refit on the full (collapsed, weighted) training split with the step-2
   ``C`` and scored on the validation split.

With 3 seeds a Wilcoxon test has no power (its smallest two-sided p-value is
0.25), so the comparison is descriptive.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from rexerr.config import RQ2Config
from rexerr.eval.metrics import macro_f1
from rexerr.selection import ChiSquaredFilter, FitnessEvaluator, run_bpso, run_gwo, run_random_search
from rexerr.stage2.baseline import GRID_COLOR, TEXT_SECONDARY, CollapsedRows, fit_linear_svc

METHODS = ("bpso", "gwo", "random_search")
METHOD_LABELS = {"bpso": "BPSO", "gwo": "Binary GWO", "random_search": "Random search"}
METHOD_COLORS = {"bpso": "#2a78d6", "gwo": "#eb6834", "random_search": "#1baf7a"}  # validated slots 1-3


@dataclass
class SearchRun:
    method: str
    seed: int
    mask: np.ndarray
    selected: int
    fraction: float
    inner_fitness: float
    inner_macro_f1: float | None
    feasible: bool
    curve: tuple[float, ...]
    seconds: float


def run_searches(
    X_sample: sp.csr_matrix,
    y_sample: np.ndarray,
    groups: np.ndarray,
    rq2: RQ2Config,
    *,
    seeds: tuple[int, ...],
    n_iterations: int | None = None,
    log=print,
) -> list[SearchRun]:
    """BPSO, binary GWO and random search for each seed, on the chi-squared columns.

    ``n_iterations`` overrides the config (QUICK mode only); the random
    search budget follows it so all three methods stay equal.
    """
    iterations = n_iterations or rq2.n_iterations
    budget = rq2.n_agents * iterations
    prior = float(rq2.initialization["bit_probability"])
    k = X_sample.shape[1]
    runs: list[SearchRun] = []
    for seed in seeds:
        evaluator = FitnessEvaluator.from_rq2(X_sample, y_sample, groups, rq2, seed=seed)
        for method in METHODS:
            if method == "bpso":
                found = run_bpso(evaluator, n_features=k, seed=seed, n_agents=rq2.n_agents,
                                 n_iterations=iterations, bit_probability=prior)
            elif method == "gwo":
                found = run_gwo(evaluator, n_features=k, seed=seed, n_agents=rq2.n_agents,
                                n_iterations=iterations, bit_probability=prior)
            else:
                found = run_random_search(evaluator, n_features=k, seed=seed, n_evaluations=budget,
                                          n_agents=rq2.n_agents, bit_probability=prior)
            runs.append(
                SearchRun(
                    method=method,
                    seed=seed,
                    mask=np.asarray(found.best_mask, dtype=bool),
                    selected=found.selected,
                    fraction=found.selected_fraction,
                    inner_fitness=found.best_fitness,
                    inner_macro_f1=found.best_macro_f1,
                    feasible=found.feasible,
                    curve=found.fitness_curve,
                    seconds=found.elapsed_seconds,
                )
            )
            log(f"  seed {seed}  {METHOD_LABELS[method]:<14} kept {found.selected:>4} "
                f"({found.selected_fraction:.1%})  inner macro-F1 {found.best_macro_f1 or float('nan'):.4f}  "
                f"({found.elapsed_seconds:.0f}s)")
    return runs


def refit_masks(
    X_train_k: sp.csr_matrix,
    rows: CollapsedRows,
    X_val_k: sp.csr_matrix,
    y_val: np.ndarray,
    runs: list[SearchRun],
    *,
    C: float,
    seed: int,
) -> pd.DataFrame:
    """Refit the all-k model and every search mask on the full training rows; score validation."""
    records = []
    all_k, seconds = fit_linear_svc(X_train_k, rows, C, seed)
    all_k_score = macro_f1(y_val, all_k.predict(X_val_k))
    records.append({"method": "all k", "seed": None, "kept": X_train_k.shape[1], "kept_share": 1.0,
                    "inner_macro_f1": None, "val_macro_f1": all_k_score, "fit_seconds": seconds})
    for run in runs:
        started = time.perf_counter()
        model, _ = fit_linear_svc(X_train_k[:, run.mask], rows, C, seed)
        score = macro_f1(y_val, model.predict(X_val_k[:, run.mask]))
        records.append({"method": METHOD_LABELS[run.method], "seed": run.seed, "kept": run.selected,
                        "kept_share": run.fraction, "inner_macro_f1": run.inner_macro_f1,
                        "val_macro_f1": score, "fit_seconds": round(time.perf_counter() - started, 1)})
    table = pd.DataFrame(records)
    table["vs_all_k_pp"] = 100 * (table["val_macro_f1"] - all_k_score)
    return table.round(4)


def method_summary(table: pd.DataFrame, tolerance_pp: float) -> pd.DataFrame:
    """Median over seeds per method, and the H2b decision (within ``tolerance_pp`` of all-k)."""
    searched = table.loc[table["method"].ne("all k")]
    summary = searched.groupby("method", sort=False).agg(
        seeds=("seed", "nunique"),
        median_kept_share=("kept_share", "median"),
        median_val_macro_f1=("val_macro_f1", "median"),
        median_vs_all_k_pp=("vs_all_k_pp", "median"),
    )
    summary["h2b_within_tolerance"] = summary["median_vs_all_k_pp"] >= -tolerance_pp
    return summary.round(4)


def plot_convergence(runs: list[SearchRun], ax=None):
    """Best inner fitness per iteration (lower is better), mean over seeds, one line per method."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    for method in METHODS:
        curves = [run.curve for run in runs if run.method == method]
        if not curves:
            continue
        length = min(len(curve) for curve in curves)
        mean = np.mean([curve[:length] for curve in curves], axis=0)
        x = np.arange(1, length + 1)
        ax.plot(x, mean, color=METHOD_COLORS[method], linewidth=2, label=METHOD_LABELS[method])
        ax.annotate(f"{METHOD_LABELS[method]} {mean[-1]:.3f}", (x[-1], mean[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color="#0b0b0b")
    ax.set_xlabel("Iteration (20 evaluations each)", color=TEXT_SECONDARY)
    ax.set_ylabel("Best inner fitness (lower is better)", color=TEXT_SECONDARY)
    ax.set_title("RQ2 search convergence on the search sample", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.grid(True, axis="y", color=GRID_COLOR, linewidth=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.margins(x=0.25)
    return ax
