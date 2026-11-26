"""Figure extractors read the saved summary fields."""

from __future__ import annotations

from rexerr.eval.figures import cue_drop_rows, equal_count_gaps, rq1_macro_f1, save_cue_drops


def test_extractors_keep_the_saved_scores() -> None:
    rq1 = {"scores": {"linear_svc": {"A": {"macro_f1": 0.5}, "B": {"macro_f1": 0.6}}}}
    assert rq1_macro_f1(rq1) == [("linear_svc", "A", 0.5), ("linear_svc", "B", 0.6)]
    baselines = {
        "seeds": [
            {
                "seed": 6601,
                "masks": [
                    {"name": "all_k", "source": "all_k", "classifiers": {}},
                    {
                        "name": "random_search_l1_logistic",
                        "source": "l1_logistic",
                        "classifiers": {"linear_svc": {"gap_vs_all_k": -0.02}},
                    },
                ],
            }
        ]
    }
    assert equal_count_gaps(baselines) == [(6601, "random_search", "l1_logistic", -0.02)]
    assert cue_drop_rows({"drops": [{"family": "negation", "drop": 0.01}]}) == [("negation", 0.01)]


def test_cue_chart_writes_a_png(tmp_path) -> None:
    path = tmp_path / "drops.png"
    save_cue_drops({"drops": [{"family": "negation", "drop": 0.01}, {"family": "digit", "drop": 0.0}]}, path)
    assert path.is_file()
    assert path.stat().st_size > 0
