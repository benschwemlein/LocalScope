"""
The errors LocalScope raises.

LocalScopeError is the root, so a caller can tell a failure reported by
LocalScope from a bug in it. It is a RuntimeError because that is what these
failures were before they had types of their own.
"""


class LocalScopeError(RuntimeError):
    """A failure LocalScope detected and can explain."""


class IndexUnavailableError(LocalScopeError):
    """The index directory holds no index that can be opened."""


class EmbeddingError(LocalScopeError):
    """Ollama did not return an embedding for the question."""


class NoResultsError(LocalScopeError):
    """The index has nothing to answer from."""


class QueryCancelledError(LocalScopeError):
    """The query stopped because its cancel event was set."""
