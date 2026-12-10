"""
The errors run_query raises. No Ollama: each query stops before a model call,
or has the call replaced.
"""

import threading

import pytest

import config
import querying.query_engine as qe
from errors import (
    EmbeddingError,
    IndexUnavailableError,
    LocalScopeError,
    NoResultsError,
    QueryCancelledError,
)


class _Collection:
    name = "repo_chunks"

    def query(self, **kwargs):
        return {"documents": [[]], "metadatas": [[]], "distances": [[]]}


class _Client:
    collections = [_Collection()]

    def __init__(self, *args, **kwargs):
        pass

    def list_collections(self):
        return self.collections

    def get_collection(self, name):
        return self.collections[0]


@pytest.fixture(autouse=True)
def engine(monkeypatch):
    monkeypatch.setattr(qe.chromadb, "PersistentClient", _Client)
    monkeypatch.setattr(qe, "embed_text", lambda text, log: [0.1])
    monkeypatch.setattr(config, "ANSWER_MODE", "snippets")
    monkeypatch.setattr(config, "HYDE_MODE", "off")
    monkeypatch.setattr(config, "RERANK_ENABLED", False)


def _query(**kwargs):
    return qe.run_query("why?", index_dir="unused", log=lambda _: None, **kwargs)


def test_cancelled_query():
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(QueryCancelledError, match="Cancelled."):
        _query(cancel_event=cancelled)


def test_index_directory_without_a_collection(monkeypatch):
    monkeypatch.setattr(_Client, "collections", [])
    with pytest.raises(IndexUnavailableError, match="No collections found"):
        _query()


def test_no_embedding(monkeypatch):
    monkeypatch.setattr(qe, "embed_text", lambda text, log: None)
    with pytest.raises(EmbeddingError):
        _query()


def test_empty_index():
    with pytest.raises(NoResultsError):
        _query()


@pytest.mark.parametrize("error", [
    EmbeddingError, IndexUnavailableError, NoResultsError, QueryCancelledError,
])
def test_every_error_has_the_same_root(error):
    assert issubclass(error, LocalScopeError)
    assert issubclass(error, RuntimeError)
