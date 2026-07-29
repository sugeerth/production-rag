"""Unit tests for the pure metric-aggregation logic in evaluation.

These avoid disk I/O by operating on the in-memory log store directly. The
module only depends on stdlib + ``config``.
"""

import pytest

from rag import evaluation
from rag.evaluation import EvalMetrics, QueryLog, get_metrics, record_feedback


@pytest.fixture(autouse=True)
def _clean_log_store():
    """Isolate each test from the module-level in-memory log list."""
    saved = list(evaluation._query_logs)
    evaluation._query_logs.clear()
    yield
    evaluation._query_logs.clear()
    evaluation._query_logs.extend(saved)


def _log(status="success", citations=None, top_score=0.5, feedback=""):
    return QueryLog(
        timestamp="t",
        query="q",
        query_rewritten="q",
        num_chunks_retrieved=2,
        retrieval_scores=[top_score, top_score],
        top_score=top_score,
        answer_length=10,
        citations=citations or [],
        latency_ms=100.0,
        status=status,
        user_feedback=feedback,
    )


def test_get_metrics_empty_returns_defaults():
    assert get_metrics() == EvalMetrics()


def test_get_metrics_averages_latency_and_scores():
    evaluation._query_logs.extend([
        _log(top_score=0.4),
        _log(top_score=0.6),
    ])
    m = get_metrics()
    assert m.total_queries == 2
    assert m.avg_latency_ms == pytest.approx(100.0)
    assert m.avg_retrieval_score == pytest.approx(0.5)


def test_get_metrics_counts_errors_and_abstentions():
    evaluation._query_logs.extend([
        _log(status="success"),
        _log(status="error"),
        _log(status="blocked"),
        _log(status="success"),
    ])
    m = get_metrics()
    assert m.error_rate == pytest.approx(1 / 4)
    assert m.abstention_rate == pytest.approx(1 / 4)


def test_get_metrics_feedback_rates_use_feedback_total():
    evaluation._query_logs.extend([
        _log(feedback="thumbs_up"),
        _log(feedback="thumbs_up"),
        _log(feedback="thumbs_down"),
        _log(feedback=""),  # no feedback -> excluded from rates
    ])
    m = get_metrics()
    # 2 up / 3 total feedback, not / 4 queries.
    assert m.positive_feedback_rate == pytest.approx(2 / 3)
    assert m.negative_feedback_rate == pytest.approx(1 / 3)


def test_get_metrics_avg_citations_per_answer():
    evaluation._query_logs.extend([
        _log(citations=["a.txt", "b.txt"]),
        _log(citations=[]),
    ])
    m = get_metrics()
    assert m.avg_citations_per_answer == pytest.approx(1.0)


def test_record_feedback_updates_existing_entry():
    evaluation._query_logs.append(_log())
    record_feedback(0, "thumbs_up")
    assert evaluation._query_logs[0].user_feedback == "thumbs_up"


def test_record_feedback_ignores_out_of_range_index():
    evaluation._query_logs.append(_log())
    # Should be a no-op, not raise.
    record_feedback(99, "thumbs_down")
    record_feedback(-1, "thumbs_down")
    assert evaluation._query_logs[0].user_feedback == ""
