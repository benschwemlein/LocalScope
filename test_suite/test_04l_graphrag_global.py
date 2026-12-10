"""
GraphRAG global search on broad questions, against the shipped answer path.

The shipped path (test_04j) finds files with the search agent and answers
from them in full. This answers the same broad questions the way Microsoft's
GraphRAG does (graph/communities.py): community summaries written at index
time, then map over every summary. Retrieval only: the files of the highest
scoring communities, top 10, scored against each question's evidence files.

    LCQ_GRAPH_CORPUS=/path/to/checkout \\
    LCQ_GRAPH_BANK=/path/to/broad-bank      (directory of YAML, category "broad")
    LCQ_GRAPH_CACHE=/path/to/graph_cache    (graph and summaries, built if missing)
    LCQ_GRAPH_OUT=/path/to/raw.json         (resumes)
    python3 -m pytest test_suite/test_04l_graphrag_global.py -v -s

Run test_04j with LCQ_BROAD_FILE_BUDGETS=10 for the baseline.
"""

import json
import os
import time

import pytest

from querying.agent_search import Repo
from test_04b_private_corpus_eval import corpus_index_exts
from test_04j_private_corpus_broad import load_broad_questions


def _env(name: str) -> str | None:
    value = os.environ.get(name, "")
    return os.path.expanduser(value) if value else None


def test_graphrag_global():
    corpus, bank, cache, out = (_env(n) for n in
                                ("LCQ_GRAPH_CORPUS", "LCQ_GRAPH_BANK", "LCQ_GRAPH_CACHE", "LCQ_GRAPH_OUT"))
    if not all((corpus, bank, cache, out)):
        pytest.skip("LCQ_GRAPH_CORPUS, _BANK, _CACHE and _OUT must all be set")

    from graph.agent_tools import build_code_graph
    from graph.communities import detect_communities, global_files, summarize_communities

    model = os.environ.get("LCQ_AGENT_MODEL", "qwen3.6:35b-a3b")
    exts = corpus_index_exts()
    files = sorted(f for f in Repo(corpus).files if os.path.splitext(f)[1].lower() in exts)
    graph, _ = build_code_graph(corpus, cache, log_fn=lambda _: None)

    t0 = time.monotonic()
    communities = detect_communities(graph, files)
    summaries = summarize_communities(corpus, communities, os.path.join(cache, "summaries.json"),
                                      model, log=lambda m: print(f"    {m}", flush=True))
    summary_seconds = sum(s["seconds"] for s in summaries)
    print(f"\n    {len(files)} files in {len(communities)} communities, "
          f"summaries took {summary_seconds / 60:.1f} min of model time", flush=True)

    raw = {"meta": {"model": model, "files": len(files), "communities": len(communities),
                    "summary_minutes": round(summary_seconds / 60, 1)}, "runs": {}}
    if os.path.exists(out):
        with open(out, encoding="utf-8") as fh:
            raw["runs"] = json.load(fh).get("runs", {})

    for q in load_broad_questions(bank):
        if q["id"] in raw["runs"]:
            continue
        raw["runs"][q["id"]] = global_files(q["question"], summaries, model, graph)
        r = raw["runs"][q["id"]]
        ev = set(q.get("evidence_files") or [])
        hit = len(ev & set(r["files"]))
        print(f"    {q['id']}: {r['helpful']} helpful summaries, {hit}/{len(ev)} evidence files "
              f"in top 10, {r['seconds']:.0f}s", flush=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(raw, fh, indent=1)

    secs = [r["seconds"] for r in raw["runs"].values()]
    print(f"\n=== GraphRAG global search: {len(secs)} questions, "
          f"{sum(secs) / len(secs):.0f}s per question ===")
