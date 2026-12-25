from evals.dataset import Question
from evals.report import regressions, retrieval_report
from evals.retrieval import STRATEGIES, RetrievalRun, metrics


def question(id_: str, *, answerable: bool = True) -> Question:
    document = "a.md" if answerable else None
    return Question(id_, "text", document, document, (), ("en",))


RUN = RetrievalRun(
    ranks={strategy: {"q1": 1, "q2": 9} for strategy in STRATEGIES}
    | {"text": {"q1": None, "q2": None}},
    best_scores={"q1": 0.9, "q2": 0.45, "none": 0.35},
    without_text_match=["q1", "q2"],
)


def test_the_report_shows_metrics_misses_and_thresholds() -> None:
    report = retrieval_report(
        RUN, [question("q1"), question("q2"), question("none", answerable=False)]
    )

    assert "All (2 questions)" in report
    assert "English (2 questions)" in report
    assert "Ukrainian" not in report  # no such questions
    assert "| hybrid | 0.500 | 0.500 | 0.500 | 0.556 |" in report
    assert "- vector: 1 (q2)" in report  # rank 9 is beyond what chat uses
    assert "- text: 2 (q1, q2)" in report
    assert "No full-text match: 2 of 2 questions" in report
    assert "| 0.4 | 0 of 2 | 1 of 1 |" in report
    assert "| 0.5 | 1 of 2 | 1 of 1 |" in report


def test_only_a_lower_hybrid_metric_is_a_regression() -> None:
    baseline = metrics(RUN, ["q1", "q2"])
    assert regressions(baseline, baseline) == []

    current = {name: dict(values) for name, values in baseline.items()}
    current["vector"]["hit@1"] = 0.0  # not checked
    current["hybrid"]["hit@1"] = 1.0  # better
    assert regressions(current, baseline) == []

    current["hybrid+rerank"]["hit@8"] = 0.25
    assert regressions(current, baseline) == ["hybrid+rerank hit@8: 0.2500, baseline 0.5000"]
