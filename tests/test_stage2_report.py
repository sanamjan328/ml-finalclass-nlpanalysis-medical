"""Steps 9 and 11: classifier cost table and the markdown report."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from rexerr.stage2.baseline import CollapsedRows
from rexerr.stage2.report import Report, markdown_table, pct, pp
from rexerr.stage2.rq3_cost import compare_classifiers, mark_pareto


def test_markdown_table_formats_values():
    frame = pd.DataFrame({"score": [0.12345, np.nan], "rows": [1200, 3], "ok": [True, False]},
                         index=pd.Index(["a|b", "c"], name="model"))
    text = markdown_table(frame, digits=2)
    lines = text.splitlines()
    assert lines[0] == "| model | score | rows | ok |"
    assert lines[2] == "| a\\|b | 0.12 | 1,200 | yes |"
    assert lines[3] == "| c |  | 3 | no |"
    assert pct(0.4321) == "43.2%" and pp(0.0184) == "+1.8 points"


def test_report_writes_sections_figures_and_tables(tmp_path):
    report = Report(tmp_path, "stage2_quick")
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    report.save_figure(fig, "line")
    table = report.table(pd.DataFrame({"x": [1.0]}), "tiny")
    report.add("Results", f"{table}\n\n{report.image('line', 'A line.')}\n\n{report.image('missing', 'No.')}")
    path = report.write("Title", preamble="> note")
    text = path.read_text()
    assert path == tmp_path / "reports" / "stage2_quick_report.md"
    assert "![A line.](figures/stage2_quick/line.png)" in text
    assert "was not produced" in text
    assert (tmp_path / "reports" / "figures" / "stage2_quick" / "line.png").is_file()
    assert (tmp_path / "reports" / "tables" / "stage2_quick" / "tiny.csv").is_file()


def test_rq3_compares_four_classifiers_and_marks_a_pick():
    rng = np.random.default_rng(0)
    n, k = 300, 20
    labels = rng.integers(0, 3, size=n)
    X = np.abs(rng.normal(size=(n, k))) * 0.1
    X[np.arange(n), labels] += 1.0
    rows = CollapsedRows(np.arange(n), labels, np.ones(n), n)
    table, predictions = compare_classifiers(sp.csr_matrix(X), rows, sp.csr_matrix(X), labels,
                                             C=1.0, seed=0, quick=True, log=lambda _: None)
    assert set(table.index) == {"LinearSVC", "Logistic regression (L2)", "Complement NB", "LightGBM"}
    assert set(predictions) == set(table.index)
    marked = mark_pareto(table)
    assert marked["rq3_pick"].sum() == 1
    assert marked.loc[marked["rq3_pick"], "on_front"].all()


def test_unnamed_index_has_blank_header_and_pvalue_text():
    from rexerr.stage2.report import pvalue

    text = markdown_table(pd.DataFrame({"x": [1]}, index=["train"]))
    assert text.splitlines()[0] == "|  | x |"
    assert pvalue(0.00001) == "< 0.001" and pvalue(0.0342) == "= 0.034"
