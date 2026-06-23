"""Unit test for the named RRF constant promoted during refactoring.

The full indexing module needs ChromaDB; if it (or numpy) is unavailable the
module is skipped. This only asserts the documented fusion constant so the
README math and code stay in lock-step.
"""

import pytest

indexing = pytest.importorskip("rag.indexing")


def test_rrf_constant_matches_documented_value():
    # README: "k = 60 (standard RRF constant)".
    assert indexing.RRF_K == 60
