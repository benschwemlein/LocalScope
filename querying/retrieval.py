"""
The retrieval stage: embed a question and find the closest chunks in the index.

Both answer paths use it. query_engine answers from the chunks themselves,
and agent_answer gives the search agent their files as a starting point.
"""

import time
from collections.abc import Sequence
from typing import cast

import chromadb
import requests

import config  # note: import module, not constants
from callbacks import LogFn
from errors import NoResultsError
from querying.results import ChunkMetadata, RetrievedChunk, RetrievedChunks


def embed_text(text: str, log: LogFn) -> list[float] | None:
    # /api/embed with truncate, not the older /api/embeddings: the older
    # endpoint fails outright when the text exceeds the model's context
    # (about 2000 characters for mxbai-embed-large), which a pasted bug
    # report easily does. Both return the same normalised vector otherwise.
    url = f"{config.OLLAMA_URL.rstrip('/')}/api/embed"
    payload = {"model": config.EMBED_MODEL, "input": text, "truncate": True}

    try:
        resp = requests.post(url, json=payload)
    except requests.RequestException as e:
        log(f"[embed_text] Error calling Ollama: {e}")
        return None

    if not resp.ok:
        log(f"[embed_text] Ollama returned {resp.status_code}")
        try:
            log(f"[embed_text] Body (first 400 chars): {resp.text[:400]!r}")
        except Exception:
            pass
        return None

    try:
        data = resp.json()
    except ValueError as e:
        log(f"[embed_text] Could not parse JSON from Ollama: {e}")
        return None

    embeddings = data.get("embeddings") or []
    if not embeddings:
        log(f"[embed_text] No 'embeddings' field in response: {data}")
        return None

    vector: list[float] = embeddings[0]
    return vector


def retrieve_chunks(
    collection: chromadb.Collection,
    question: str,
    q_embedding: list[float],
    top_k: int,
    log: LogFn = print,
) -> RetrievedChunks:
    """
    The retrieval stage of run_query: at most top_k chunks, one per file.

    Returns the chunks best first. Distances are always
    lower-is-better. Without reranking they are the embedding distances; with
    reranking they are negated cross-encoder scores, and with a second round
    they are fused rank positions, so callers ranking or normalising by
    distance behave the same in every case.
    """
    rerank = config.RERANK_ENABLED
    # Fetch more candidates than top_k so deduplication still yields top_k
    # files; reranking fetches wider still so it has something to reorder.
    pool = max(top_k * 3, config.RERANK_POOL) if rerank else top_k * 3

    query_embeddings: list[Sequence[float] | Sequence[int]] = [q_embedding]
    res = collection.query(
        query_embeddings=query_embeddings,
        n_results=pool,
        include=["documents", "metadatas", "distances"],
    )
    docs = (res.get("documents") or [[]])[0]
    metas = cast(list[ChunkMetadata], (res.get("metadatas") or [[]])[0])
    dists = (res.get("distances") or [[]])[0]

    if not docs:
        log("[query_engine] No relevant snippets found in the index.")
        raise NoResultsError("No relevant snippets found in the index.")

    if rerank:
        from querying.reranker import score_pairs

        start = time.monotonic()
        scores = score_pairs(question, docs)
        order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
        docs = [docs[i] for i in order]
        metas = [metas[i] for i in order]
        dists = [-scores[i] for i in order]
        log(f"[query_engine] Reranked {len(scores)} chunks with "
            f"{config.RERANK_MODEL} in {time.monotonic() - start:.2f}s")

    # Deduplicate by source file — keep only the best-scoring chunk per file.
    # This prevents one large file from flooding all top-k slots.
    seen_sources: set[str] = set()
    deduped: list[RetrievedChunk] = []
    for doc, meta, dist in zip(docs, metas, dists, strict=True):
        source = meta.get("source", "")
        if source not in seen_sources:
            seen_sources.add(source)
            deduped.append(RetrievedChunk(doc, meta, dist))
        if len(deduped) == top_k:
            break

    if config.SECOND_ROUND != "off":
        from querying.second_round import second_round

        start = time.monotonic()
        deduped, terms = second_round(
            collection, question, deduped, top_k, config.SECOND_ROUND, log
        )
        log(f"[query_engine] Second round ({config.SECOND_ROUND}) searched "
            f"{terms} in {time.monotonic() - start:.2f}s")

    return RetrievedChunks(
        [chunk.text for chunk in deduped],
        [chunk.metadata for chunk in deduped],
        [chunk.distance for chunk in deduped],
    )
