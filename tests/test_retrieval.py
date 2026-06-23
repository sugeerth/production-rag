"""Unit tests for pure retrieval logic.

Covers the shared ``effective_score`` helper introduced during refactoring,
the rule-based ``rewrite_query`` expansion, and the ``rerank_results`` scoring
math. ``rag.retrieval`` imports embedding/indexing modules at import time; if
those heavy deps are unavailable the whole module is skipped.
"""

import pytest

retrieval = pytest.importorskip("rag.retrieval")
np = pytest.importorskip("numpy")


# --- effective_score (extracted shared helper) ---

def test_effective_score_prefers_combined_score():
    assert retrieval.effective_score({"combined_score": 0.9, "score": 0.1}) == 0.9


def test_effective_score_falls_back_to_score():
    assert retrieval.effective_score({"score": 0.42}) == 0.42


def test_effective_score_defaults_to_zero():
    assert retrieval.effective_score({}) == 0


# --- rewrite_query ---

def test_rewrite_query_strips_trailing_question_mark():
    assert retrieval.rewrite_query("what is rag?").startswith("what is")
    assert "?" not in retrieval.rewrite_query("what is rag?")


def test_rewrite_query_expands_known_acronyms():
    out = retrieval.rewrite_query("API and ML")
    assert "Application Programming Interface" in out
    assert "Machine Learning" in out


def test_rewrite_query_only_expands_whole_word_acronyms():
    # "MLflow" must not be expanded because ML is not a standalone token.
    out = retrieval.rewrite_query("MLflow tracking")
    assert "Machine Learning" not in out


def test_rewrite_query_leaves_plain_text_untouched():
    assert retrieval.rewrite_query("the quick brown fox") == "the quick brown fox"


# --- rerank_results scoring math ---

def _make_result(score, embedding):
    return {"score": score, "embedding": embedding}


def test_rerank_results_empty_input_returns_empty():
    q = np.array([1.0, 0.0], dtype=np.float32)
    assert retrieval.rerank_results(q, []) == []


def test_rerank_results_combined_score_uses_documented_weights():
    q = np.array([1.0, 0.0], dtype=np.float32)
    # Embedding identical to the query -> cosine similarity 1.0.
    results = [_make_result(score=0.5, embedding=[1.0, 0.0])]
    ranked = retrieval.rerank_results(q, results, top_k=1)
    expected = 0.4 * 0.5 + 0.6 * 1.0
    assert ranked[0]["combined_score"] == pytest.approx(expected)
    assert ranked[0]["rerank_score"] == pytest.approx(1.0)


def test_rerank_results_sorts_by_combined_score_desc():
    q = np.array([1.0, 0.0], dtype=np.float32)
    results = [
        _make_result(score=0.9, embedding=[0.0, 1.0]),  # orthogonal -> low rerank
        _make_result(score=0.1, embedding=[1.0, 0.0]),  # aligned -> high rerank
    ]
    ranked = retrieval.rerank_results(q, results, top_k=2)
    # The aligned chunk should win despite the lower original score.
    assert ranked[0]["embedding"] == [1.0, 0.0]
    assert ranked[0]["combined_score"] >= ranked[1]["combined_score"]


def test_rerank_results_respects_top_k():
    q = np.array([1.0, 0.0], dtype=np.float32)
    results = [_make_result(0.5, [1.0, 0.0]) for _ in range(5)]
    assert len(retrieval.rerank_results(q, results, top_k=2)) == 2
