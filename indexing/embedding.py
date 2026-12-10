"""
The embedding function the indexers hand to ChromaDB.

Some embedding models are trained with an instruction on the document side
as well as the query side (for example jina-code-embeddings expects
"Candidate code snippet:\\n" before every passage). Without it they embed
documents in a different space from the one they were trained to search.
config.EMBED_DOC_PREFIX supplies it; the default is no prefix, which is what
most models expect.

The prefix changes only what is embedded, never the stored document text.
"""

from typing import Any, cast

import chromadb.utils.embedding_functions as embedding_functions
from chromadb.api.types import Documents, Embeddable, EmbeddingFunction, Embeddings

import config


class _PrefixedOllamaEmbeddingFunction(embedding_functions.OllamaEmbeddingFunction):
    def __init__(self, prefix: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._prefix = prefix

    def __call__(self, input: Documents) -> Embeddings:
        return super().__call__([self._prefix + doc for doc in input])


def make_embedding_function() -> EmbeddingFunction[Embeddable]:
    url, model = config.OLLAMA_URL, config.EMBED_MODEL
    function: embedding_functions.OllamaEmbeddingFunction
    if config.EMBED_DOC_PREFIX:
        function = _PrefixedOllamaEmbeddingFunction(config.EMBED_DOC_PREFIX, url=url, model_name=model)
    else:
        function = embedding_functions.OllamaEmbeddingFunction(url=url, model_name=model)
    # chromadb declares that a collection's function must accept images as well
    # as text, which its own text-only functions do not.
    return cast(EmbeddingFunction[Embeddable], function)
