"""
GraphRAG-style global search over a code graph.

Microsoft's GraphRAG (Edge et al. 2024, arXiv:2404.16130) answers questions
about a whole corpus in two stages:

  index time   cluster the graph into communities and have a model write a
               summary of each one
  query time   map: answer the question from each community summary on its
               own, with a 0-100 helpfulness score
               reduce: combine the most helpful partial answers into one

Here the graph is the code graph (graph/agent_tools.py): files are nodes,
and two files are linked if one calls, constructs, extends, references or
reaches the other over HTTP. Files the graph has no edges for (configuration,
SQL, docs, build files) are grouped with the community that owns most of
their directory, or by directory if none does, so every indexed file is
covered as GraphRAG covers every chunk. Communities come from networkx's
Louvain with a fixed seed, one level, split until each fits one summary call.
"""

import json
import os
import re
import time
from collections import Counter, defaultdict

import networkx as nx
import requests

import config

SUMMARY_INPUT_CHARS = 60_000   # source text per summary call, inside a 32k context
FILE_CHARS = 6_000             # cap per file within a summary call
MAX_COMMUNITY_FILES = 40
REDUCE_CHARS = 60_000

SUMMARY_PROMPT = """You are documenting part of a codebase for engineers who have never seen it.
Below are source files that are closely connected to each other.

{files}

Write a summary of this part of the codebase in at most 400 words: what it is
responsible for, the main classes and files and what each does, how they
connect to each other and to the rest of the system (endpoints, events,
database tables, configuration keys), and anything surprising or inconsistent,
such as code that contradicts its comments or documentation."""

MAP_PROMPT = """You are answering a question about a codebase using one summary of one part of it.

Question:
{question}

Summary of one part of the codebase:
{summary}

If this summary contains information that helps answer the question, write the
points it supports, naming classes and files. Then rate how helpful this summary
is for answering the question from 0 (no help) to 100 (answers it fully).
Reply with JSON only: {{"points": "...", "score": 0}}"""

REDUCE_PROMPT = """You are a senior engineer answering a question about the codebase.

Question:
{question}

Findings from summaries of different parts of the codebase, most helpful first:
{findings}

Answer in one to three paragraphs of plain prose, naming the specific
classes, methods and file paths that matter. Be concrete and direct."""


def _chat(prompt: str, model: str, num_predict: int = 1024) -> str:
    resp = requests.post(f"{config.OLLAMA_URL.rstrip('/')}/api/chat", json={
        "model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_ctx": 32768, "num_predict": num_predict},
    }, timeout=900)
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def detect_communities(code_graph, files: list[str], seed: int = 0) -> list[list[str]]:
    """Partition `files` into communities using the code graph's links."""
    g = nx.Graph()
    g.add_nodes_from(files)
    wanted = set(files)
    for src, targets in code_graph._out.items():
        for dst, why in targets.items():
            if src in wanted and dst in wanted and src != dst:
                w = g[src][dst]["weight"] + len(why) if g.has_edge(src, dst) else len(why)
                g.add_edge(src, dst, weight=w)
    for child, parents in code_graph._parents.items():
        for parent in parents:
            if child in wanted and parent in wanted:
                g.add_edge(child, parent, weight=g[child][parent]["weight"] + 1
                           if g.has_edge(child, parent) else 1)

    linked = g.subgraph([n for n in g if g.degree(n) > 0])
    groups = [sorted(c) for c in nx.community.louvain_communities(linked, weight="weight", seed=seed)]

    # Split oversized communities by running Louvain again inside them.
    final, todo = [], groups
    while todo:
        c = todo.pop()
        if len(c) <= MAX_COMMUNITY_FILES:
            final.append(c)
            continue
        parts = [sorted(p) for p in nx.community.louvain_communities(
            g.subgraph(c), weight="weight", seed=seed, resolution=2.0)]
        if len(parts) == 1:   # cannot split further: chunk by path order
            parts = [c[i:i + MAX_COMMUNITY_FILES] for i in range(0, len(c), MAX_COMMUNITY_FILES)]
        todo += parts

    # Unlinked files join the community that owns most of their directory.
    owner = {f: i for i, c in enumerate(final) for f in c}
    by_dir: dict[str, Counter] = defaultdict(Counter)
    for f, i in owner.items():
        by_dir[os.path.dirname(f)][i] += 1
    orphans_by_dir: dict[str, list[str]] = defaultdict(list)
    for f in files:
        if f in owner:
            continue
        counts = by_dir.get(os.path.dirname(f))
        if counts and len(final[counts.most_common(1)[0][0]]) < MAX_COMMUNITY_FILES:
            final[counts.most_common(1)[0][0]].append(f)
        else:
            orphans_by_dir[os.path.dirname(f)].append(f)
    for d, fs in sorted(orphans_by_dir.items()):
        for i in range(0, len(fs), MAX_COMMUNITY_FILES):
            final.append(fs[i:i + MAX_COMMUNITY_FILES])
    return [sorted(c) for c in final]


def summarize_communities(repo_root: str, communities: list[list[str]], out_path: str,
                          model: str, log=print) -> list[dict]:
    """One model-written summary per community, cached in out_path (resumable)."""
    done: list[dict] = []
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            done = json.load(fh)
    have = {tuple(d["files"]) for d in done}
    for n, files in enumerate(communities):
        if tuple(files) in have:
            continue
        parts, used = [], 0
        for rel in files:
            try:
                with open(os.path.join(repo_root, rel), encoding="utf-8", errors="replace") as fh:
                    text = fh.read()[:FILE_CHARS]
            except OSError:
                continue
            if used + len(text) > SUMMARY_INPUT_CHARS:
                parts.append(f"=== {rel} (not shown, over budget)")
                continue
            used += len(text)
            parts.append(f"=== {rel}\n{text}")
        t0 = time.monotonic()
        summary = _chat(SUMMARY_PROMPT.format(files="\n\n".join(parts)), model, num_predict=800)
        done.append({"files": files, "summary": summary, "seconds": round(time.monotonic() - t0, 1)})
        log(f"[communities] {len(done)}/{len(communities)} summarized ({len(files)} files, "
            f"{done[-1]['seconds']:.0f}s)")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(done, fh, indent=1)
    return done


def _parse_map(reply: str) -> tuple[str, int]:
    m = re.search(r"\{.*\}", reply, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return str(d.get("points", "")), int(d.get("score", 0))
        except (ValueError, TypeError):
            pass
    score = re.search(r'"score"\s*:\s*(\d+)', reply)
    return reply, int(score.group(1)) if score else 0


def global_files(question: str, summaries: list[dict], model: str, code_graph,
                 k: int = 10) -> dict:
    """Retrieval only: run the map step over every summary, then return the
    files of the highest scoring communities. Within a community, files with
    more graph connections come first."""
    t0 = time.monotonic()
    scored = []
    for s in summaries:
        _points, score = _parse_map(_chat(MAP_PROMPT.format(question=question, summary=s["summary"]),
                                          model, num_predict=600))
        scored.append((score, s["files"]))
    scored.sort(key=lambda p: -p[0])

    def degree(f: str) -> int:
        return len(code_graph._in.get(f, {})) + len(code_graph._out.get(f, {}))

    files: list[str] = []
    for score, members in scored:
        if score <= 0:
            break
        files.extend(sorted(members, key=lambda f: -degree(f)))
    return {"files": files[:k], "scores": [s for s, _ in scored],
            "helpful": sum(1 for s, _ in scored if s > 0),
            "seconds": round(time.monotonic() - t0, 1)}


def global_answer(question: str, summaries: list[dict], model: str) -> dict:
    """Map over every community summary, then reduce the helpful ones."""
    t0 = time.monotonic()
    partials = []
    for s in summaries:
        points, score = _parse_map(_chat(MAP_PROMPT.format(question=question, summary=s["summary"]),
                                         model, num_predict=600))
        if score > 0 and points.strip():
            partials.append({"score": score, "points": points, "files": s["files"]})
    partials.sort(key=lambda p: -p["score"])
    findings, used = [], 0
    for p in partials:
        block = f"[helpfulness {p['score']}]\n{p['points']}"
        if used + len(block) > REDUCE_CHARS:
            break
        used += len(block)
        findings.append(block)
    map_seconds = time.monotonic() - t0
    answer = _chat(REDUCE_PROMPT.format(question=question, findings="\n\n".join(findings)
                                        or "(no summary was relevant)"), model)
    return {"answer": answer, "partials": len(partials), "used": len(findings),
            "map_seconds": round(map_seconds, 1),
            "seconds": round(time.monotonic() - t0, 1)}
