"""
Does a code graph help the search agent? Same agent with and without graph lookups.

Two arms, same questions, same model, same seed from the semantic index:

    agent           the shipped search agent (index seed, "trust" prompt,
                    grep / find / read / semantic_search)
    agent + graph   the same agent with a code graph built at index time
                    (graph/agent_tools.py): the first read of each file ends
                    with that file's callers, dependencies and
                    implementations, and the same lookups are tools. The
                    footer is there because the model, offered only the
                    tools, never called them.

For each question both arms run back to back, alternating which goes first,
so drift in the machine's speed falls evenly on both. Measured: P@5, R@10,
MRR, tool calls and seconds per question, and with LCQ_GRAPH_ANSWER=1 an
answer from each arm's files (top 10 read in full, 70,000 characters), saved
for blind grading. The graph build time is reported too.

    LCQ_GRAPH_CORPUS=/path/to/checkout \\
    LCQ_GRAPH_BANK=/path/to/bank            (a directory of YAML files or one JSON list)
    LCQ_GRAPH_INDEX_DIR=/path/to/index      (built if missing)
    LCQ_GRAPH_CACHE=/path/to/graph_cache    (built if missing)
    LCQ_GRAPH_OUT=/path/to/raw.json         (resumes: questions already in it are skipped)
    python3 -m pytest test_suite/test_04k_graph_tools.py -v -s

Optional:
    LCQ_GRAPH_EXCLUDE   comma-separated question ids to leave out
    LCQ_GRAPH_ANSWER=1  also answer from each arm's files
    LCQ_AGENT_MODEL     agent and answer model (default qwen3.6:35b-a3b)
"""

import json
import os
import time

import pytest

from querying.agent_search import Repo, run_agent
from test_04b_private_corpus_eval import TOP_K, build_index, load_retrieval_questions, per_question, score
from test_04g_private_corpus_hybrid_agent import make_semantic
from test_04h_public_repo_scale import _paired_p

ANSWER_BUDGET = 70_000
ANSWER_TEMPLATE = (
    "You are a senior engineer answering a question about the codebase.\n\n"
    "Question:\n<<BUG_TEXT>>\n\n"
    "Source files:\n<<SNIPPETS>>\n\n"
    "Answer in one or two paragraphs of plain prose, naming the specific "
    "classes, methods and file paths that matter. Be concrete and direct."
)
ARMS = ("agent", "graph")
GRAPH_TOOL_NAMES = {"callers", "dependencies", "implementations"}


def _env(name: str) -> str | None:
    value = os.environ.get(name, "")
    return os.path.expanduser(value) if value else None


def _load_bank(path: str) -> list[dict]:
    if os.path.isdir(path):
        return load_retrieval_questions(path)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _answer(question: str, repo_root: str, files: list[str]) -> dict:
    from querying.agent_answer import whole_files
    from querying.query_engine import _chat_with_context

    docs, metas, skipped = whole_files(repo_root, files, ANSWER_BUDGET)
    t0 = time.monotonic()
    text = _chat_with_context(question, docs, metas, ANSWER_TEMPLATE, log=lambda _: None)
    return {"answer": text, "seconds": round(time.monotonic() - t0, 1),
            "files_used": len(docs), "skipped": skipped}


def test_graph_tools():
    corpus, bank = _env("LCQ_GRAPH_CORPUS"), _env("LCQ_GRAPH_BANK")
    index_dir, cache, out = _env("LCQ_GRAPH_INDEX_DIR"), _env("LCQ_GRAPH_CACHE"), _env("LCQ_GRAPH_OUT")
    if not all((corpus, bank, index_dir, cache, out)):
        pytest.skip("LCQ_GRAPH_CORPUS, _BANK, _INDEX_DIR, _CACHE and _OUT must all be set")

    import config
    from graph.agent_tools import build_code_graph

    model = os.environ.get("LCQ_AGENT_MODEL", "qwen3.6:35b-a3b")
    config.RERANK_ENABLED, config.SECOND_ROUND = False, "off"
    config.CHAT_MODEL = model
    answering = os.environ.get("LCQ_GRAPH_ANSWER") == "1"

    excluded = {i.strip() for i in os.environ.get("LCQ_GRAPH_EXCLUDE", "").split(",") if i.strip()}
    questions = [q for q in _load_bank(bank) if q["id"] not in excluded]

    if not (os.path.isdir(index_dir) and os.listdir(index_dir)):
        build_index(corpus, index_dir)
    semantic = make_semantic(index_dir)
    graph, graph_stats = build_code_graph(corpus, cache, log_fn=lambda _: None)
    repo = Repo(corpus)

    raw = {"meta": {"model": model, "top_k": TOP_K, "graph": graph_stats}, "runs": {}}
    if os.path.exists(out):
        with open(out, encoding="utf-8") as fh:
            raw = json.load(fh)

    def save():
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(raw, fh, indent=1)

    for n, q in enumerate(questions):
        rows = raw["runs"].setdefault(q["id"], {})
        order = ARMS if n % 2 == 0 else ARMS[::-1]
        for arm in order:
            if arm in rows and (not answering or "answer" in rows[arm]):
                continue
            if arm not in rows:
                run = run_agent(q["question"], repo, model, top_k=TOP_K, semantic=semantic,
                                seed="trust", graph=graph if arm == "graph" else None,
                                log=lambda _: None)
                graph_calls = sum(1 for e in run.trace
                                  if e.get("event") == "tool" and e.get("tool") in GRAPH_TOOL_NAMES)
                footers = sum(1 for e in run.trace if e.get("graph_footer"))
                rows[arm] = {"files": run.files, "tool_calls": run.tool_calls,
                             "graph_calls": graph_calls, "footers": footers, "seconds": round(run.seconds, 1),
                             "submitted": run.submitted, "error": run.error}
                print(f"    {q['id']} {arm:<5} {run.tool_calls:>3} calls "
                      f"({graph_calls} graph, {footers} footers) {run.seconds:>5.0f}s", flush=True)
            if answering and "answer" not in rows[arm]:
                rows[arm]["answer"] = _answer(q["question"], corpus, rows[arm]["files"])
                print(f"    {q['id']} {arm:<5} answered in {rows[arm]['answer']['seconds']:.0f}s", flush=True)
            save()

    done = [q for q in questions if all(a in raw["runs"].get(q["id"], {}) for a in ARMS)]
    results = {arm: {q["id"]: raw["runs"][q["id"]][arm]["files"] for q in done} for arm in ARMS}

    def mean(arm, key):
        return sum(raw["runs"][q["id"]][arm][key] for q in done) / len(done)

    print(f"\n\n=== Graph tools for the search agent (n={len(done)}) ===")
    print(f"  graph built in {raw['meta']['graph']['file_graph_s'] + raw['meta']['graph']['method_graph_s']:.0f}s, "
          f"{raw['meta']['graph']['nodes']} files, {raw['meta']['graph']['edges']} file edges, "
          f"{raw['meta']['graph']['method_calls']} method calls\n")
    print(f"{'Arm':<16} {'P@5':>6} {'R@10':>6} {'MRR':>6} {'calls/q':>8} {'graph/q':>8} {'s/q':>6}")
    for arm in ARMS:
        s = score(done, results[arm])
        print(f"  {arm:<14} {s['p5']:>6.2f} {s['r10']:>6.2f} {s['mrr']:>6.2f} "
              f"{mean(arm, 'tool_calls'):>8.1f} {mean(arm, 'graph_calls'):>8.1f} {mean(arm, 'seconds'):>6.0f}")

    base, test = per_question(done, results["agent"]), per_question(done, results["graph"])
    print("\n  graph minus agent, per question:")
    for metric in ("p5", "r10", "mrr"):
        d = [test[q["id"]][metric] - base[q["id"]][metric] for q in done]
        print(f"    {metric:<8} {sum(d) / len(d):+.3f}  better {sum(x > 0 for x in d):>2}  "
              f"worse {sum(x < 0 for x in d):>2}  p={_paired_p(d):.3f}")
    for key in ("seconds", "tool_calls"):
        d = [raw["runs"][q["id"]]["graph"][key] - raw["runs"][q["id"]]["agent"][key] for q in done]
        print(f"    {key:<8} {sum(d) / len(d):+.1f}  lower {sum(x < 0 for x in d):>2}  "
              f"higher {sum(x > 0 for x in d):>2}  p={_paired_p(d):.3f}")
