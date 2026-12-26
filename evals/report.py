"""The text of a retrieval run's report, and its comparison with the baseline."""

from collections.abc import Iterable, Sequence

from evals.dataset import Question
from evals.retrieval import METRICS, STRATEGIES, Metrics, RetrievalRun, metrics

GROUPS = {"en": "English", "uk": "Ukrainian", "cross": "Cross-language"}
CHECKED_STRATEGIES = ("hybrid", "hybrid+rerank")
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
CONTEXT_CHUNKS = 8  # what chat gives the model; a question ranked lower counts as missed


def retrieval_report(run: RetrievalRun, questions: Sequence[Question]) -> str:
    answerable = [question for question in questions if question.answerable]
    sections = [_metrics_table("All", run, answerable)]
    for tag, title in GROUPS.items():
        if group := [question for question in answerable if tag in question.tags]:
            sections.append(_metrics_table(title, run, group))
    sections.append(_missed(run))
    sections.append(
        f"No full-text match: {len(run.without_text_match)} of {len(answerable)} questions"
    )
    sections.append(_threshold_table(run, questions))
    return "\n\n".join(sections) + "\n"


def regressions(current: Metrics, baseline: Metrics) -> list[str]:
    """One line per checked metric that is below the baseline."""
    return [
        f"{strategy} {name}: {current[strategy][name]:.4f}, baseline {baseline[strategy][name]:.4f}"
        for strategy in CHECKED_STRATEGIES
        for name in METRICS
        if current[strategy][name] < baseline[strategy][name]
    ]


def table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """A Markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _metrics_table(title: str, run: RetrievalRun, questions: Sequence[Question]) -> str:
    values = metrics(run, [question.id for question in questions])
    rows = [[name, *(f"{values[name][metric]:.3f}" for metric in METRICS)] for name in STRATEGIES]
    return f"{title} ({len(questions)} questions)\n\n" + table(["Strategy", *METRICS], rows)


def _missed(run: RetrievalRun) -> str:
    lines = [f"Missed in the first {CONTEXT_CHUNKS} results:"]
    for strategy in STRATEGIES:
        ids = [
            id_
            for id_, rank in run.ranks[strategy].items()
            if rank is None or rank > CONTEXT_CHUNKS
        ]
        lines.append(f"- {strategy}: {len(ids)}" + (f" ({', '.join(ids)})" if ids else ""))
    return "\n".join(lines)


def _threshold_table(run: RetrievalRun, questions: Sequence[Question]) -> str:
    scores: dict[bool, list[float]] = {True: [], False: []}
    for question in questions:
        # No results at all is refused by any threshold.
        scores[question.answerable].append(run.best_scores.get(question.id, 0.0))
    lines = ["Best rerank score per question (min / median / max):"]
    for answerable, label in ((True, "answerable"), (False, "unanswerable")):
        if ordered := sorted(scores[answerable]):
            middle = ordered[len(ordered) // 2]
            lines.append(f"- {label}: {ordered[0]:.3f} / {middle:.3f} / {ordered[-1]:.3f}")
    rows = [
        [
            f"{threshold:.1f}",
            *(
                f"{sum(score < threshold for score in scores[answerable])} "
                f"of {len(scores[answerable])}"
                for answerable in (True, False)
            ),
        ]
        for threshold in THRESHOLDS
    ]
    header = ["Threshold", "Answerable refused", "Unanswerable refused"]
    return "\n".join(lines) + "\n\n" + table(header, rows)
