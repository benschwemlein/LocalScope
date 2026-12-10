"""Structure-aware chunking: unit tests."""

import logging

import pytest

from indexing.ast_chunker import ASTChunker, chunk_text


@pytest.fixture
def broken_astchunk(monkeypatch):
    """A chunker whose astchunk backend is installed but fails."""
    def fail(self, code, file_path, language):
        raise ValueError("no grammar")

    monkeypatch.setattr(ASTChunker, "_check_astchunk", lambda self: True)
    monkeypatch.setattr(ASTChunker, "_chunk_with_astchunk", fail)
    return ASTChunker(max_chunk_size=40, chunk_overlap=10)


def test_a_failing_backend_is_logged_and_the_file_is_still_chunked(broken_astchunk, caplog):
    code = "class A { int a; int b; int c; int d; int e; }"
    with caplog.at_level(logging.WARNING):
        chunks = broken_astchunk.chunk_code(code, "A.java")
    assert chunks == chunk_text(code, 40, 10)
    assert "astchunk failed for A.java: no grammar" in caplog.text


def test_python_falls_back_to_its_own_parser(broken_astchunk):
    code = "import os\n\ndef a():\n    return 1\n\ndef b():\n    return 2\n"
    assert broken_astchunk.chunk_code(code, "m.py") == [
        "def a():\n    return 1\n", "def b():\n    return 2\n"]


@pytest.mark.parametrize("path", ["m.py", "A.java", "notes.txt"])
def test_no_chunk_is_larger_than_the_limit(broken_astchunk, path):
    chunks = broken_astchunk.chunk_code("def f():\n" + "    x = 1\n" * 50, path)
    assert chunks and max(map(len, chunks)) <= 40
