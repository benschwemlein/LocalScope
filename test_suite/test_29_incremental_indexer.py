"""
Incremental indexing: unit tests. No Ollama: the index is a real ChromaDB
collection in a temporary directory with a stand-in embedding function.
"""

import chromadb
import pytest
from chromadb.config import Settings

import indexing.incremental_indexer as inc
from indexing.incremental_indexer import RepoFile


class _FakeEmbedding(chromadb.EmbeddingFunction):
    def __init__(self):
        pass

    def __call__(self, input):
        return [[float(len(text)), 1.0] for text in input]


@pytest.fixture(autouse=True)
def fake_embedding(monkeypatch):
    monkeypatch.setattr(inc, "make_embedding_function", _FakeEmbedding)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "node_modules").mkdir(parents=True)
    (root / "node_modules" / "dep.java").write_text("class Dep {}")
    (root / "Keep.java").write_text("class Keep {}")
    (root / "Edit.java").write_text("class Edit {}")
    (root / "Drop.java").write_text("class Drop {}")
    (root / "logo.png").write_bytes(b"\x89PNG")
    return root


@pytest.fixture
def index(repo, tmp_path):
    """Index the repository, returning the log and what the index then holds."""
    index_dir = str(tmp_path / "index")

    def run(**kwargs):
        log = []
        inc.index_repo_incremental(str(repo), index_dir, "chunks", log=log.append, **kwargs)
        client = chromadb.PersistentClient(index_dir, Settings(anonymized_telemetry=False))
        got = client.get_collection("chunks").get(include=["documents", "metadatas"])
        return log, {m["source"]: d for m, d in zip(got["metadatas"], got["documents"], strict=True)}

    return run


def _file(path, content_hash):
    return RepoFile(path, "/repo/" + path, content_hash)


def test_plan_sorts_files_by_what_changed():
    current = {f.rel_path: f for f in (_file("new", "1"), _file("edited", "2"), _file("same", "3"))}
    plan = inc.plan_changes(current, {"edited": "old", "same": "3", "gone": "4"})
    assert [f.rel_path for f in plan.to_add] == ["new"]
    assert [f.rel_path for f in plan.to_update] == ["edited"]
    assert plan.to_delete == ["gone"]
    assert [f.rel_path for f in plan.to_process] == ["new", "edited"]
    assert not plan.is_empty


def test_plan_is_empty_when_nothing_changed():
    assert inc.plan_changes({"same": _file("same", "3")}, {"same": "3"}).is_empty


def test_first_run_indexes_source_files_only(index):
    _, held = index()
    assert set(held) == {"Keep.java", "Edit.java", "Drop.java"}
    assert held["Keep.java"].startswith("// Keep.java\n")
    assert held["Keep.java"].endswith("class Keep {}")


def test_second_run_applies_only_the_changes(index, repo):
    index()
    (repo / "Edit.java").write_text("class Edit { int changed; }")
    (repo / "Drop.java").unlink()
    (repo / "Add.java").write_text("class Add {}")

    log, held = index()

    assert set(held) == {"Keep.java", "Edit.java", "Add.java"}
    assert "changed" in held["Edit.java"]
    assert "Files unchanged: 1" in log


def test_run_with_no_changes_stops_early(index):
    index()
    log, _ = index()
    assert log[-1] == "✓ Index is up to date! No changes needed."


def test_progress_counts_every_file(index):
    seen = []
    index(progress_callback=lambda done, total: seen.append((done, total)))
    assert seen == [(1, 3), (2, 3), (3, 3)]


def test_blank_file_produces_no_chunks(repo):
    (repo / "Blank.java").write_text("  \n")
    result = inc.chunk_file(RepoFile("Blank.java", str(repo / "Blank.java"), "h"), 800, 200, True)
    assert result.chunks == [] and result.error is None


def test_unreadable_file_reports_the_reason(repo):
    result = inc.chunk_file(RepoFile("absent", str(repo / "absent"), "h"), 800, 200, True)
    assert result.chunks == []
    assert result.error.startswith("Error reading:")


def test_file_that_cannot_be_read_has_no_hash(tmp_path):
    assert inc.get_file_hash(str(tmp_path / "absent")) == ""


def test_interrupting_a_scan_stops_it(repo, monkeypatch):
    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(inc.hashlib, "sha256", interrupted)
    with pytest.raises(KeyboardInterrupt):
        inc.scan_repo(str(repo), {".java"}, set(), 500_000)
