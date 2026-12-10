"""The shapes that pass between retrieval, the two answer paths and their callers."""

from typing import Any, Literal, NamedTuple, TypedDict


class ChunkMetadata(TypedDict, total=False):
    """What the index stores beside each chunk of text."""
    source: str             # file path relative to the repository root
    path: str               # the same, in indexes built by early versions
    chunk_index: int | str  # "whole file" when the text is a file read in full
    file_hash: str


class RetrievedChunk(NamedTuple):
    text: str
    metadata: ChunkMetadata
    distance: float         # lower is better


class RetrievedChunks(NamedTuple):
    """Parallel lists, best first."""
    docs: list[str]
    metas: list[ChunkMetadata]
    distances: list[float]


class _Answer(TypedDict):
    answer: str
    docs: list[str]
    metas: list[ChunkMetadata]
    distances: list[float]


class SnippetsResult(_Answer):
    mode: Literal["snippets"]
    scores: list[float]     # 0 to 100, relative to the other chunks returned


class AgentDetails(TypedDict):
    files: list[str]
    skipped: list[str]
    tool_calls: int
    seconds: float
    fallback: bool
    trace: list[dict[str, Any]]


class AgentResult(_Answer):
    mode: Literal["agent"]
    scores: list[None]      # the agent ranks files but does not score them
    agent: AgentDetails


QueryResult = SnippetsResult | AgentResult
