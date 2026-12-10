"""
Parallel incremental indexer - can update existing indexes without full rebuild.
Uses thread pool for parallel file processing.
"""

import hashlib
import os
import time
from collections.abc import Set
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import chromadb
from chromadb.api.types import Metadata
from chromadb.config import Settings

import config
from callbacks import LogFn, ProgressFn
from indexing.ast_chunker import chunk_text
from indexing.embedding import make_embedding_function
from indexing.indexer import (
    DEFAULT_INDEX_EXTS,
    chunk_file_intelligently,
    is_valid_chunk,
    sanitize_chunk,
    should_index_file,
)


@dataclass(frozen=True)
class RepoFile:
    """A file on disk that belongs in the index."""
    rel_path: str
    full_path: str
    content_hash: str


@dataclass(frozen=True)
class IndexPlan:
    """What has to change for the index to match the repository."""
    to_add: list[RepoFile]
    to_update: list[RepoFile]
    to_delete: list[str]

    @property
    def to_process(self) -> list[RepoFile]:
        return self.to_add + self.to_update

    @property
    def is_empty(self) -> bool:
        return not (self.to_add or self.to_update or self.to_delete)


@dataclass(frozen=True)
class Chunk:
    id: str
    document: str
    metadata: Metadata


@dataclass(frozen=True)
class ChunkedFile:
    """A file split into chunks, or the reason it could not be."""
    rel_path: str
    chunks: list[Chunk] = field(default_factory=list)
    rejected: int = 0
    error: str | None = None


def get_file_hash(filepath: str) -> str:
    """Get SHA256 hash of file contents."""
    try:
        with open(filepath, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return ""


def scan_repo(repo_root: str, index_exts: set[str], excluded_dirs: Set[str],
              max_file_bytes: int) -> dict[str, RepoFile]:
    """The indexable files under repo_root, by relative path."""
    found: dict[str, RepoFile] = {}
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in excluded_dirs]

        for fname in files:
            full_path = os.path.join(root, fname)
            if not should_index_file(full_path, index_exts):
                continue

            try:
                if os.path.getsize(full_path) > max_file_bytes:
                    continue
            except OSError:
                continue

            content_hash = get_file_hash(full_path)
            if content_hash:
                rel_path = os.path.relpath(full_path, repo_root)
                found[rel_path] = RepoFile(rel_path, full_path, content_hash)
    return found


def plan_changes(current: dict[str, RepoFile], indexed: dict[str, str]) -> IndexPlan:
    """Compare the files on disk with the hashes the index holds."""
    return IndexPlan(
        to_add=[f for f in current.values() if f.rel_path not in indexed],
        to_update=[f for f in current.values()
                   if f.rel_path in indexed and indexed[f.rel_path] != f.content_hash],
        to_delete=[rel_path for rel_path in indexed if rel_path not in current],
    )


def chunk_file(file: RepoFile, chars_per_chunk: int, chunk_overlap: int,
               use_ast_chunking: bool) -> ChunkedFile:
    """Read and split one file. Runs in a worker thread."""
    try:
        with open(file.full_path, "r", encoding="utf8", errors="ignore") as f:
            text = f.read()
    except Exception as e:
        return ChunkedFile(file.rel_path, error=f"Error reading: {e}")

    if not text.strip():
        return ChunkedFile(file.rel_path)

    try:
        if use_ast_chunking:
            pieces = chunk_file_intelligently(text, file.full_path, chars_per_chunk, chunk_overlap)
        else:
            pieces = chunk_text(text, chars_per_chunk, chunk_overlap)
    except Exception as e:
        return ChunkedFile(file.rel_path, error=f"Chunking error: {e}")

    chunks: list[Chunk] = []
    for idx, piece in enumerate(pieces):
        document = sanitize_chunk(f"// {file.rel_path}\n{piece}")
        is_valid, _reason = is_valid_chunk(document)
        if is_valid:
            chunks.append(Chunk(
                id=f"{file.rel_path}::chunk_{idx}",
                document=document,
                metadata={"source": file.rel_path, "chunk_index": idx, "file_hash": file.content_hash},
            ))
    return ChunkedFile(file.rel_path, chunks, rejected=len(pieces) - len(chunks))


def index_repo_incremental(
    repo_root: str,
    index_dir: str | None = None,
    collection_name: str | None = None,
    *,
    index_exts: set[str] | None = None,
    excluded_dirs: Set[str] | None = None,
    max_file_bytes: int = 500_000,
    chars_per_chunk: int = 800,  # 800 outperforms 1200 in semantic eval
    chunk_overlap: int = 200,
    use_ast_chunking: bool = True,
    skip_problematic_files: bool = True,
    force_full_reindex: bool = False,
    num_workers: int = 2,  # 2 is safe with mxbai-embed-large; 4 deadlocks Ollama
    verbose: bool = False,  # NEW: Show individual file progress
    progress_callback: ProgressFn | None = None,
    log: LogFn = print,
) -> None:
    """
    Index repository incrementally with parallel processing.

    Args:
        num_workers: Number of parallel worker threads (default 4, max 16)
    """
    # Limit workers to reasonable range
    num_workers = max(1, min(num_workers, 16))

    repo_root = os.path.abspath(repo_root)
    index_dir = index_dir or config.DEFAULT_INDEX_DIR
    collection_name = collection_name or config.DEFAULT_COLLECTION_NAME
    index_exts = index_exts or DEFAULT_INDEX_EXTS
    excluded_dirs = excluded_dirs or config.EXCLUDED_DIRS

    start_time = time.time()

    log(f"Incremental indexing: {repo_root}")
    log(f"Parallel workers: {num_workers}")
    log(f"Force full reindex: {force_full_reindex}")

    client = chromadb.PersistentClient(
        path=index_dir,
        settings=Settings(anonymized_telemetry=False),
    )

    embedding_function = make_embedding_function()

    # Full reindex: delete and recreate
    if force_full_reindex:
        log("Performing FULL reindex...")
        try:
            client.delete_collection(collection_name)
            log(f"Deleted existing collection: {collection_name}")
        except Exception:  # there may be no such collection yet
            pass

    # Get or create collection
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"description": "Code and documentation chunks"},
        embedding_function=embedding_function,
    )

    # What the index holds now: each file's hash and the ids of its chunks
    log("Loading existing index state...")
    existing = collection.get(include=['metadatas'])
    indexed_files: dict[str, str] = {}
    chunk_ids: dict[str, list[str]] = {}
    for chunk_id, meta in zip(existing['ids'], existing['metadatas'] or [], strict=True):
        source = str((meta or {}).get('source') or "")
        file_hash = (meta or {}).get('file_hash')
        if source and file_hash:
            indexed_files[source] = str(file_hash)
        chunk_ids.setdefault(source, []).append(chunk_id)

    log(f"Found {len(indexed_files)} already-indexed files")

    current_files = scan_repo(repo_root, index_exts, excluded_dirs, max_file_bytes)
    log(f"Found {len(current_files)} indexable files in repository")

    plan = plan_changes(current_files, indexed_files)

    log("")
    log(f"Files to add:    {len(plan.to_add)}")
    log(f"Files to update: {len(plan.to_update)}")
    log(f"Files to delete: {len(plan.to_delete)}")
    log(f"Files unchanged: {len(current_files) - len(plan.to_process)}")

    if plan.is_empty:
        log("")
        log("✓ Index is up to date! No changes needed.")
        return

    for rel_path in plan.to_delete:
        log(f"Removing: {rel_path}")
        ids = chunk_ids.get(rel_path)
        if ids:
            collection.delete(ids=ids)
            log(f"  Deleted {len(ids)} chunks")

    # Delete chunks from modified files (will re-add below)
    for file in plan.to_update:
        log(f"Updating: {file.rel_path}")
        ids = chunk_ids.get(file.rel_path)
        if ids:
            collection.delete(ids=ids)
            log(f"  Deleted {len(ids)} old chunks")

    total = len(plan.to_process)
    if not total:
        log("")
        log("DONE.")
        return

    log("")
    log(f"Processing {total} files with {num_workers} workers...")

    total_chunks_added = 0
    total_files_processed = 0
    total_failed = 0

    # Files are read and split in parallel. Only this thread touches the
    # collection and the counts.
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(chunk_file, file, chars_per_chunk, chunk_overlap, use_ast_chunking)
            for file in plan.to_process
        ]

        for future in as_completed(futures):
            result = future.result()

            if result.error is not None:
                total_failed += 1
                if verbose:
                    log(f"✗ {result.rel_path}: {result.error}")
                continue

            if not result.chunks:
                total_files_processed += 1
                if verbose:
                    log(f"○ {result.rel_path}: Empty/skipped")
                if progress_callback:
                    progress_callback(total_files_processed, total)
                continue

            try:
                collection.add(
                    ids=[c.id for c in result.chunks],
                    documents=[c.document for c in result.chunks],
                    metadatas=[c.metadata for c in result.chunks],
                )
                total_chunks_added += len(result.chunks)
                total_files_processed += 1
                total_failed += result.rejected

                if verbose:
                    log(f"✓ {result.rel_path}: {len(result.chunks)} chunks")
                elif total_files_processed % 10 == 0:
                    log(f"Progress: {total_files_processed}/{total} files, {total_chunks_added} chunks")

                if progress_callback:
                    progress_callback(total_files_processed, total)
            except Exception as e:
                total_failed += len(result.chunks)
                if verbose:
                    log(f"✗ {result.rel_path}: Failed to add chunks - {e}")

    elapsed_time = time.time() - start_time

    log("")
    log("DONE.")
    log(f"Files processed: {total_files_processed}")
    log(f"Chunks added: {total_chunks_added}")
    log(f"Chunks failed: {total_failed}")
    log(f"Time elapsed: {elapsed_time:.1f} seconds ({elapsed_time/60:.1f} minutes)")
