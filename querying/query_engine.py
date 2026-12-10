import os
import json
import threading
from typing import Callable

import requests
import chromadb
from chromadb.config import Settings

import config  # note: import module, not constants
from errors import EmbeddingError, IndexUnavailableError, QueryCancelledError
from querying import agent_answer
from querying.results import AgentResult, ChunkMetadata, QueryResult
from querying.retrieval import LogFn, embed_text, retrieve_chunks


def _summarize_query(long_text: str, template: str, log: LogFn) -> str:
    if "<<BUG_TEXT>>" in template:
        user_content = template.replace("<<BUG_TEXT>>", long_text)
    else:
        user_content = template + "\n\nBug text:\n" + long_text

    url = f"{config.OLLAMA_URL.rstrip('/')}/api/chat"
    payload = {
        "model": config.CHAT_MODEL,
        "messages": [
            {"role": "user", "content": user_content},
        ],
        "stream": False,
        "options": {"temperature": 0.0},
    }

    try:
        resp = requests.post(url, json=payload)
    except requests.RequestException as e:
        log(f"[summarize_query] Error calling Ollama: {e}")
        return long_text

    if not resp.ok:
        log(f"[summarize_query] Ollama returned {resp.status_code}")
        log(f"[summarize_query] Body (first 400 chars): {resp.text[:400]!r}")
        return long_text

    try:
        data = resp.json()
    except ValueError as e:
        log(f"[summarize_query] Could not parse JSON: {e}")
        return long_text

    summary = data["message"]["content"].strip()
    log(f"[query_engine] Summarized question to {len(summary)} chars for embedding.")
    return summary


def _chat_with_context(
    question: str,
    docs: list[str],
    metas: list[ChunkMetadata],
    template: str,
    log: LogFn,
    token_callback: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    context_parts = []
    for i, (doc, meta) in enumerate(zip(docs, metas, strict=True), 1):
        path = meta.get("source", meta.get("path", "<unknown>"))
        chunk_idx = meta.get("chunk_index", "?")
        header = f"[Snippet {i} from {path} chunk {chunk_idx}]"
        context_parts.append(header + "\n" + doc)

    snippets_text = "\n\n".join(context_parts)

    prompt = template
    if "<<BUG_TEXT>>" in prompt:
        prompt = prompt.replace("<<BUG_TEXT>>", question)
    else:
        prompt = prompt + "\n\nBug description:\n" + question

    if "<<SNIPPETS>>" in prompt:
        prompt = prompt.replace("<<SNIPPETS>>", snippets_text)
    else:
        prompt = prompt + "\n\nRelevant snippets:\n" + snippets_text

    url = f"{config.OLLAMA_URL.rstrip('/')}/api/chat"
    payload = {
        "model": config.CHAT_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": token_callback is not None,
        # Pinned so whole-file context fits wherever Ollama's own default is
        # smaller (it scales the default with available memory).
        "options": {"temperature": 0.0, "num_ctx": 32768},
    }

    resp = requests.post(url, json=payload, stream=token_callback is not None)
    if not resp.ok:
        log(f"[chat_with_context] Ollama returned {resp.status_code}")
        log(f"[chat_with_context] Body (first 400 chars): {resp.text[:400]!r}")
        resp.raise_for_status()

    if token_callback is None:
        data = resp.json()
        return data["message"]["content"].strip()

    # Streaming: yield tokens to callback, check cancel between each
    full_text: list[str] = []
    try:
        for line in resp.iter_lines():
            if cancel_event and cancel_event.is_set():
                resp.close()
                return "".join(full_text)
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except ValueError:
                continue
            token = chunk.get("message", {}).get("content", "")
            if token:
                full_text.append(token)
                token_callback(token)
            if chunk.get("done"):
                break
    except Exception as e:
        log(f"[chat_with_context] Streaming error: {e}")

    return "".join(full_text)


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise QueryCancelledError("Cancelled.")


def _compute_relative_scores(distances: list[float]) -> list[float]:
    if not distances:
        return []

    min_d = min(distances)
    max_d = max(distances)

    if max_d == min_d:
        return [100.0 for _ in distances]

    scores: list[float] = []
    for d in distances:
        score = 100.0 * (max_d - d) / (max_d - min_d)
        if score < 0:
            score = 0.0
        if score > 100:
            score = 100.0
        scores.append(score)
    return scores


def run_query(
    bug_text: str,
    index_dir: str | None = None,
    repo_root: str | None = None,
    top_k: int = 12,
    max_chars: int = 4000,
    summarizer_template: str = "",
    chat_template: str = "",
    log: LogFn = print,
    cancel_event: threading.Event | None = None,
    token_callback: Callable[[str], None] | None = None,
    step_callback: Callable[[int, str], None] | None = None,
) -> QueryResult:
    """
    Run a query against the ChromaDB index using Ollama embeddings and chat.
    """
    index_dir = index_dir or config.DEFAULT_INDEX_DIR
    bug = bug_text.strip()
    if not bug:
        raise ValueError("Bug or question text is required.")

    try:
        client = chromadb.PersistentClient(
            path=index_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        collections = client.list_collections()
        if not collections:
            raise IndexUnavailableError(
                "No collections found in this index directory. "
                "You may need to build an index first."
            )

        if len(collections) > 1:
            log("[query_engine] Multiple collections found in this index directory.")
            log("[query_engine] Available collections:")
            for c in collections:
                log(f"  {c.name}")
            log(f"[query_engine] Using first collection: {collections[0].name}")
        else:
            log(f"[query_engine] Using collection: {collections[0].name}")

        # Get collection without embedding function since we do manual embedding
        collection = client.get_collection(collections[0].name)

    except Exception as e:
        raise IndexUnavailableError(f"Could not open collection from index directory: {e}") from e

    log(f"[query_engine] Using index directory: {index_dir}")
    log(f"[query_engine] Using embed model: {config.EMBED_MODEL}")
    log(f"[query_engine] Using chat model: {config.CHAT_MODEL}")
    log(f"[query_engine] Using Ollama URL: {config.OLLAMA_URL}")

    def _step(n: int, label: str) -> None:
        if step_callback:
            step_callback(n, label)

    query_for_embedding = bug
    if len(bug) > max_chars:
        _check_cancelled(cancel_event)
        log(f"[query_engine] Bug text is {len(bug)} chars, summarizing before embedding...")
        _step(1, "Summarizing...")
        query_for_embedding = _summarize_query(bug, summarizer_template, log)

    _check_cancelled(cancel_event)

    if config.ANSWER_MODE == "agent":
        if repo_root and os.path.isdir(repo_root):
            result = _agent_answer(bug, query_for_embedding, collection, repo_root,
                                   chat_template, log, cancel_event, token_callback, _step)
            if result is not None:
                return result
        else:
            log("[query_engine] Answer mode is 'agent' but no repository root is set; "
                "answering from index snippets instead.")

    _step(1 if len(bug) <= max_chars else 2, "Embedding...")
    to_embed = query_for_embedding
    if config.HYDE_MODE != "off":
        from querying.hyde import text_to_embed

        log(f"[query_engine] HyDE ({config.HYDE_MODE}): writing a hypothetical snippet...")
        to_embed = text_to_embed(query_for_embedding, log=log)
    log("[query_engine] Embedding query text...")
    q_embedding = embed_text(to_embed, log)
    if q_embedding is None:
        raise EmbeddingError("Failed to obtain embedding from Ollama.")

    _step(2, "Searching index...")
    log(f"[query_engine] Querying index for top {top_k} snippets...")

    docs, metas, dists = retrieve_chunks(
        collection, query_for_embedding, q_embedding, top_k, log
    )

    scores = _compute_relative_scores(dists)

    count = len(metas)
    log(f"Retrieved {count} snippet chunks.")

    log("Using snippets from:")
    for idx, (meta, dist, score) in enumerate(zip(metas, dists, scores, strict=True), start=1):
        # FIXED: Changed from "path" to "source" to match indexer metadata
        path = meta.get("source", meta.get("path", "<unknown>"))
        chunk_idx = meta.get("chunk_index", "?")
        log(
            f"  [{idx:02d}] {score:5.1f}%  {path} (chunk {chunk_idx}, distance {dist:.4f})"
        )

    best_score = max(scores) if scores else 0.0
    if best_score < 15.0:
        log("")
        log("[query_engine] WARNING: All retrieved snippets have very low relative scores.")
        log("[query_engine] The answer may rely mostly on the bug text and not on code context.")

    _step(3, "Searching index...")

    _check_cancelled(cancel_event)

    _step(3, "Generating answer...")
    log("")
    log("[query_engine] Asking LLM with retrieved context...")
    if token_callback:
        log("\n=== ANSWER ===\n")

    answer = _chat_with_context(
        bug, docs, metas, chat_template, log,
        token_callback=token_callback,
        cancel_event=cancel_event,
    )

    return {
        "answer": answer,
        "docs": docs,
        "metas": metas,
        "distances": dists,
        "scores": scores,
        "mode": "snippets",
    }


def _agent_answer(
    bug: str,
    question: str,
    collection: chromadb.Collection,
    repo_root: str,
    chat_template: str,
    log: LogFn,
    cancel_event: threading.Event | None,
    token_callback: Callable[[str], None] | None,
    step: Callable[[int, str], None],
) -> AgentResult | None:
    """Answer from whole files chosen by the search agent (see agent_answer.py).

    Returns None if the agent found nothing, so run_query can fall back to
    snippets. Files are listed in the agent's order; there is no similarity
    score, so scores are None.
    """
    step(2, "Searching (agent)...")
    log(f"[query_engine] Agent search with {config.AGENT_MODEL or config.CHAT_MODEL} "
        f"in {repo_root} ...")
    run = agent_answer.find_files(question, collection, repo_root, log)
    log(f"[query_engine] Agent chose {len(run.files)} files in {run.seconds:.0f}s, "
        f"{run.tool_calls} tool calls{' (no submit, used files it read)' if run.fallback else ''}.")
    counts: dict[str, int] = {}
    for e in run.trace:
        if e.get("event") == "tool":
            counts[e["tool"]] = counts.get(e["tool"], 0) + 1
    index_seed = sum(1 for e in run.trace if e.get("event") == "index" and e.get("source") == "seed")
    index_tool = sum(1 for e in run.trace if e.get("event") == "index" and e.get("source") == "tool")
    model_turns = sum(1 for e in run.trace if e.get("event") == "model")
    n_index = index_seed + index_tool
    log(f"[query_engine] Agent summary: {model_turns} model turns; index queried "
        f"{n_index} time{'' if n_index == 1 else 's'} ({index_seed} seed, {index_tool} semantic_search); "
        + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))

    _check_cancelled(cancel_event)
    if not run.files:
        log("[query_engine] Agent found no files; answering from index snippets instead.")
        return None

    docs, metas, skipped = agent_answer.whole_files(repo_root, run.files, config.AGENT_CONTEXT_CHARS)
    log("Answering from whole files:")
    for idx, meta in enumerate(metas, start=1):
        log(f"  [{idx:02d}] {meta['source']}")
    if skipped:
        log(f"  skipped (over the {config.AGENT_CONTEXT_CHARS:,} character budget or unreadable): "
            + ", ".join(skipped))

    step(3, "Generating answer...")
    log("")
    log("[query_engine] Asking LLM with whole files...")
    if token_callback:
        log("\n=== ANSWER ===\n")

    answer = _chat_with_context(
        bug, docs, metas, chat_template, log,
        token_callback=token_callback,
        cancel_event=cancel_event,
    )

    return {
        "answer": answer,
        "docs": docs,
        "metas": metas,
        "distances": [0.0] * len(metas),
        "scores": [None] * len(metas),
        "mode": "agent",
        "agent": {
            "files": run.files,
            "skipped": skipped,
            "tool_calls": run.tool_calls,
            "seconds": run.seconds,
            "fallback": run.fallback,
            "trace": run.trace,
        },
    }