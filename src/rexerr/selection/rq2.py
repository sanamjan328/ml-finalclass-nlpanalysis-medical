"""One RQ2 seed: paired BPSO, binary GWO, and random search, plus equal-count baselines."""

from __future__ import annotations

from typing import Any

import numpy as np

from rexerr.config import RQ2Config
from rexerr.eval.stability import stability_by_method
from rexerr.selection.baselines import baseline_rankings
from rexerr.selection.bpso import run_bpso
from rexerr.selection.fitness import FitnessEvaluator
from rexerr.selection.gwo import run_gwo
from rexerr.selection.prepare import character_chi2_matrix
from rexerr.selection.random_search import run_random_search

METHOD_NAMES = ("bpso", "gwo", "random_search")


def run_one_seed(
    texts,
    labels,
    groups,
    rq2: RQ2Config,
    *,
    seed: int,
    n_splits: int,
    k: int,
    min_df: int,
    ngram_range: tuple[int, int],
    n_jobs: int,
    tolerance_pp: float,
    verbose: bool = False,
) -> dict[str, Any]:
    """Fit view A and chi-squared on this seed's training patients, then search."""
    prepared = character_chi2_matrix(
        texts,
        labels,
        groups,
        seed=seed,
        n_splits=n_splits,
        k=k,
        min_df=min_df,
        ngram_range=ngram_range,
    )
    if verbose:
        print(
            f"Seed {seed}: {prepared.chi2.n_features_in_:,} character columns, "
            f"kept {prepared.chi2.k_:,}. View fit {prepared.view_fit_seconds:.2f}s, "
            f"chi-squared {prepared.chi2_fit_seconds:.2f}s.",
            flush=True,
        )
    evaluator = FitnessEvaluator.from_rq2(
        prepared.matrix,
        labels,
        groups,
        rq2,
        seed=seed,
        n_splits=n_splits,
        n_jobs=n_jobs,
    )
    if not np.array_equal(evaluator.train_index_, prepared.fold.train_index):
        raise AssertionError("The fitness hold-out does not match the chi-squared training rows")

    bit_probability = float(rq2.initialization["bit_probability"])
    width = int(prepared.matrix.shape[1])
    searches = {
        "bpso": lambda: run_bpso(
            evaluator,
            n_features=width,
            seed=seed,
            n_agents=rq2.n_agents,
            n_iterations=rq2.n_iterations,
            bit_probability=bit_probability,
        ),
        "gwo": lambda: run_gwo(
            evaluator,
            n_features=width,
            seed=seed,
            n_agents=rq2.n_agents,
            n_iterations=rq2.n_iterations,
            bit_probability=bit_probability,
        ),
        "random_search": lambda: run_random_search(
            evaluator,
            n_features=width,
            seed=seed,
            n_evaluations=rq2.n_evaluations,
            n_agents=rq2.n_agents,
            bit_probability=bit_probability,
        ),
    }
    methods: dict[str, dict[str, Any]] = {}
    for name, runner in searches.items():
        if verbose:
            print(f"Seed {seed} {name}: {rq2.n_evaluations} evaluations", flush=True)
        before = _counters(evaluator)
        found = runner()
        used = _delta(before, _counters(evaluator))
        methods[name] = _method_record(found, used)
        if verbose:
            score = methods[name]["macro_f1"]
            score_text = "none" if score is None else f"{score:.4f}"
            print(
                f"Seed {seed} {name}: fitness {found.best_fitness:.4f}, "
                f"macro-F1 {score_text}, kept {found.selected}, "
                f"SVM fits {used['fits']}, {found.elapsed_seconds:.1f}s.",
                flush=True,
            )

    all_k_score = evaluator.holdout_macro_f1(np.ones(width, dtype=bool))
    counts = [item["selected"] for item in methods.values() if item["selected"] > 0]
    train_x, train_y = evaluator.training_block()
    ranking = baseline_rankings(train_x, train_y, counts or [1], seed=seed, n_jobs=n_jobs)
    for name, item in methods.items():
        kept = item["selected"]
        if kept < 1:
            item["baselines"] = {}
            item["gap_vs_all_k"] = None
            continue
        equal = ranking.masks_by_count[kept]
        item["baselines"] = {
            baseline_name: {
                "macro_f1": evaluator.holdout_macro_f1(equal[baseline_name].mask),
                "selected": equal[baseline_name].selected,
            }
            for baseline_name in ("chi2", "mutual_info", "l1_logistic")
        }
        item["gap_vs_all_k"] = (
            None if item["macro_f1"] is None else item["macro_f1"] - all_k_score
        )
        item["within_tolerance"] = (
            item["gap_vs_all_k"] is not None
            and abs(item["gap_vs_all_k"]) <= tolerance_pp / 100
        )
    return {
        "seed": int(seed),
        "rows": int(prepared.matrix.shape[0]),
        "fit_rows": int(len(prepared.fold.train_index)),
        "holdout_rows": int(len(prepared.fold.test_index)),
        "fit_patients": int(len(evaluator.train_groups_)),
        "holdout_patients": int(len(evaluator.holdout_groups_)),
        "k_requested": int(prepared.chi2.k_requested_),
        "k_used": int(prepared.chi2.k_),
        "capped": bool(prepared.chi2.capped_),
        "n_features_in": int(prepared.chi2.n_features_in_),
        "view_fit_seconds": prepared.view_fit_seconds,
        "chi2_fit_seconds": prepared.chi2_fit_seconds,
        "all_k_macro_f1": all_k_score,
        "l1_iterations": ranking.l1_iterations,
        "l1_converged": ranking.l1_converged,
        "methods": methods,
    }


def summarize_seeds(records: list[dict[str, Any]], tolerance_pp: float) -> dict[str, Any]:
    """Median macro-F1 gap against the all-k baseline of the same seed."""
    summary = {}
    limit = tolerance_pp / 100
    for name in METHOD_NAMES:
        gaps = [
            record["methods"][name]["gap_vs_all_k"]
            for record in records
            if record["methods"][name]["gap_vs_all_k"] is not None
        ]
        scores = [
            record["methods"][name]["macro_f1"]
            for record in records
            if record["methods"][name]["macro_f1"] is not None
        ]
        median_gap = None if not gaps else float(np.median(np.asarray(gaps, dtype=float)))
        summary[name] = {
            "median_macro_f1": None if not scores else float(np.median(np.asarray(scores))),
            "median_gap_vs_all_k": median_gap,
            "within_tolerance": median_gap is not None and abs(median_gap) <= limit,
            "failures": sum(record["methods"][name]["search_failure"] for record in records),
        }
    return summary


def render_rq2(result: dict[str, Any]) -> str:
    """Markdown report for the patient-sample search."""
    settings = result["settings"]
    lines = [
        "# RQ2 sample: BPSO, binary GWO, and random search",
        "",
        f"Patients {settings['patients']:,}. Sentences {settings['rows']:,}. "
        f"View A character n-grams {tuple(settings['ngram_range'])}, "
        f"min_df {settings['min_df']}, k {settings['k']:,}.",
        f"Seeds {', '.join(str(seed) for seed in settings['seeds'])}. "
        f"{settings['n_agents']} agents, {settings['n_iterations']} iterations, "
        f"{settings['n_evaluations']} evaluations per method. "
        f"Bit probability {settings['bit_probability']}.",
        "Each seed fits the character view and the chi-squared filter on its own "
        "inner training patients. Macro-F1 is a linear SVM on the held-out patients. "
        f"The 1 percentage point band around all-k is ±{settings['tolerance_pp']:g} pp.",
        "",
        "## Search",
        "",
        "| Seed | Method | Macro-F1 | All-k | Gap | Kept | Fraction | Feasible | SVM fits | Seconds |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for record in result["seeds"]:
        for name in METHOD_NAMES:
            item = record["methods"][name]
            lines.append(
                "| {seed} | {name} | {score} | {all_k} | {gap} | {kept} | {fraction:.3f} | "
                "{feasible} | {fits} | {seconds:.1f} |".format(
                    seed=record["seed"],
                    name=name,
                    score=_fmt(item["macro_f1"]),
                    all_k=f"{record['all_k_macro_f1']:.4f}",
                    gap=_fmt(item["gap_vs_all_k"]),
                    kept=item["selected"],
                    fraction=item["selected_fraction"],
                    feasible=item["feasible"],
                    fits=item["svm_fits"],
                    seconds=item["elapsed_seconds"],
                )
            )
    lines.extend(
        [
            "",
            "## Equal-count baselines",
            "",
            "Chi-squared, mutual information, and L1 logistic keep the same number of "
            "columns as that seed's search mask. The rankings are fit on the inner training patients.",
            "",
            "| Seed | Method | Kept | Search | Chi-squared | Mutual information | L1 logistic |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for record in result["seeds"]:
        for name in METHOD_NAMES:
            item = record["methods"][name]
            baselines = item.get("baselines") or {}
            lines.append(
                f"| {record['seed']} | {name} | {item['selected']} | {_fmt(item['macro_f1'])} | "
                f"{_baseline(baselines, 'chi2')} | {_baseline(baselines, 'mutual_info')} | "
                f"{_baseline(baselines, 'l1_logistic')} |"
            )
    lines.extend(["", "## Median gap against all-k", ""])
    lines.append("| Method | Median macro-F1 | Median gap | Within 1 pp | Search failures |")
    lines.append("| --- | --- | --- | --- | --- |")
    for name in METHOD_NAMES:
        block = result["summary"][name]
        lines.append(
            f"| {name} | {_fmt(block['median_macro_f1'])} | {_fmt(block['median_gap_vs_all_k'])} | "
            f"{block['within_tolerance']} | {block['failures']} |"
        )
    if "stability" in result:
        lines.extend(
            [
                "",
                "## Nogueira stability",
                "",
                "Each index compares that method's masks across seeds. "
                "It is 1 when the seeds select the same columns, 0 when the overlap "
                "matches chance at the observed feature count, and negative when the "
                "overlap is below chance.",
                "",
                "| Method | Runs | Stability | In every seed | In some but not all | Mean kept |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for name in METHOD_NAMES:
            block = result["stability"][name]
            lines.append(
                f"| {name} | {block['n_runs']} | {block['stability']:.4f} | "
                f"{block['in_every_run']} | {block['in_some_but_not_all']} | "
                f"{block['mean_selected']:.1f} |"
            )
    l1_notes = [
        f"seed {record['seed']}: {record['l1_iterations']} iterations, converged {record['l1_converged']}"
        for record in result["seeds"]
    ]
    lines.extend(
        [
            "",
            "L1 logistic " + "; ".join(l1_notes) + ".",
            "",
            "This is the fast seed budget on the patient sample. "
            "The Wilcoxon comparison uses the 20-seed runs.",
            "",
        ]
    )
    return "\n".join(lines)


def _method_record(found, used: dict[str, int]) -> dict[str, Any]:
    return {
        "best_fitness": found.best_fitness,
        "macro_f1": found.best_macro_f1,
        "selected": found.selected,
        "selected_fraction": found.selected_fraction,
        "feasible": found.feasible,
        "search_failure": found.search_failure,
        "n_evaluations": found.n_evaluations,
        "svm_fits": used["fits"],
        "cache_hits": used["cache_hits"],
        "infeasible_evaluations": used["infeasible"],
        "elapsed_seconds": found.elapsed_seconds,
        "fitness_curve": [float(value) for value in found.fitness_curve],
        "mask": np.asarray(found.best_mask, dtype=int).tolist(),
    }


def _counters(evaluator: FitnessEvaluator) -> dict[str, int]:
    return {
        "calls": evaluator.n_calls_,
        "fits": evaluator.n_fits_,
        "cache_hits": evaluator.n_cache_hits_,
        "infeasible": evaluator.n_infeasible_,
    }


def _delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {key: after[key] - before[key] for key in before}


def _fmt(value) -> str:
    if value is None:
        return ""
    return f"{value:.4f}"


def _baseline(baselines: dict, name: str) -> str:
    block = baselines.get(name)
    if not block:
        return ""
    return f"{block['macro_f1']:.4f}"
