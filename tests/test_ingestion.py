"""Unit tests for the pure ingestion logic (parse-free helpers).

These exercise the deterministic, dependency-light functions: ID generation,
text cleaning, heading-aware chunking, and the parser dispatch table. No
network, model, or vector-store access is required.
"""

import hashlib

import pytest

from rag import ingestion
from rag.ingestion import (
    DocumentChunk,
    clean_text,
    chunk_text,
    generate_chunk_id,
    generate_doc_id,
    parse_document,
)


# --- ID generation ---

def test_generate_doc_id_is_stable_md5_of_path():
    path = "/docs/report.md"
    expected = hashlib.md5(path.encode()).hexdigest()
    assert generate_doc_id(path) == expected
    # Stable across calls.
    assert generate_doc_id(path) == generate_doc_id(path)


def test_generate_doc_id_differs_per_path():
    assert generate_doc_id("/a.txt") != generate_doc_id("/b.txt")


def test_generate_chunk_id_depends_on_index():
    doc_id = generate_doc_id("/a.txt")
    assert generate_chunk_id(doc_id, 0) != generate_chunk_id(doc_id, 1)
    # Deterministic.
    assert generate_chunk_id(doc_id, 3) == generate_chunk_id(doc_id, 3)


# --- DocumentChunk ---

def test_document_chunk_to_dict_flattens_metadata():
    chunk = DocumentChunk(
        chunk_id="c1",
        doc_id="d1",
        text="hello",
        metadata={"source": "a.txt", "chunk_index": 2},
    )
    d = chunk.to_dict()
    assert d["chunk_id"] == "c1"
    assert d["doc_id"] == "d1"
    assert d["text"] == "hello"
    # Metadata keys are merged into the top level.
    assert d["source"] == "a.txt"
    assert d["chunk_index"] == 2


# --- Cleaning ---

def test_clean_text_normalizes_crlf_and_trims_lines():
    raw = "  line one  \r\n  line two  "
    assert clean_text(raw) == "line one\nline two"


def test_clean_text_collapses_excess_blank_lines():
    raw = "a\n\n\n\n\nb"
    # 3+ newlines collapse to a single blank line.
    assert clean_text(raw) == "a\n\nb"


def test_clean_text_strips_control_characters():
    raw = "good\x00\x07text"
    assert clean_text(raw) == "goodtext"


def test_clean_text_keeps_tab_and_newline():
    raw = "a\tb\nc"
    assert clean_text(raw) == "a\tb\nc"


# --- Chunking ---

def test_chunk_text_returns_short_doc_as_single_chunk():
    text = "word " * 60  # 60 words, above MIN_CHUNK_SIZE, below CHUNK_SIZE
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0].split()[0] == "word"


def test_chunk_text_drops_too_small_documents():
    # Below MIN_CHUNK_SIZE (50) and no headings -> nothing retained.
    chunks = chunk_text("tiny bit of text")
    assert chunks == []


def test_chunk_text_splits_large_document_into_multiple_chunks():
    # The chunker splits oversized sections on sentence boundaries, so the
    # text needs real sentence terminators to exceed one chunk.
    text = " ".join(f"This is sentence number {i} here." for i in range(200))
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=10, min_chunk_size=20)
    assert len(chunks) > 1
    # Every chunk respects the minimum size.
    assert all(len(c.split()) >= 20 for c in chunks)


def test_chunk_text_respects_explicit_chunk_size_param():
    body = " ".join(f"w{i}" for i in range(400)) + "."
    small = chunk_text(body, chunk_size=50, chunk_overlap=5, min_chunk_size=10)
    large = chunk_text(body, chunk_size=200, chunk_overlap=5, min_chunk_size=10)
    # A smaller window produces at least as many chunks as a larger one.
    assert len(small) >= len(large)


def test_chunk_text_preserves_heading_in_chunk():
    text = "# Introduction\n\n" + " ".join(f"word{i}" for i in range(60))
    chunks = chunk_text(text)
    assert any("Introduction" in c for c in chunks)


# --- Parser dispatch ---

def test_parse_document_rejects_unknown_extension():
    with pytest.raises(ValueError, match="Unsupported file format"):
        parse_document("/tmp/file.xyz")


def test_parser_table_covers_documented_extensions():
    # The README and upload endpoint rely on this exact set.
    for ext in (".txt", ".md", ".pdf", ".docx", ".html", ".htm"):
        assert ext in ingestion.PARSERS


def test_parse_text_reads_file(tmp_path):
    p = tmp_path / "note.txt"
    p.write_text("hello world", encoding="utf-8")
    assert ingestion.parse_text(str(p)) == "hello world"


def test_parse_document_dispatches_by_extension(tmp_path):
    p = tmp_path / "note.md"
    p.write_text("# Title\n\nbody", encoding="utf-8")
    assert "Title" in parse_document(str(p))
