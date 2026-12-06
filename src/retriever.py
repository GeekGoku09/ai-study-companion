import faiss
import json
import logging
import os
from collections import OrderedDict
import numpy as np
from openai import OpenAI
from typing import List, Optional

from .exceptions import VectorIndexError
from .schemas import DocumentChunk

logger = logging.getLogger(__name__)

class Retriever:
    """
    Handles embedding generation, vector indexing with FAISS, and similarity search.
    Supports batching embeddings to avoid API payload limits and supports index persistence.
    """
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "text-embedding-3-small",
        batch_size: int = 100,
        dimension: int = 1536,
        timeout: float = 30.0,
        query_cache_size: int = 128,
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key is required for Retriever")

        self.client = OpenAI(api_key=self.api_key, timeout=timeout)
        self.model = model
        self.batch_size = max(1, batch_size)
        self.index: Optional[faiss.Index] = None
        self.chunks: List[DocumentChunk] = []
        self.dimension = dimension
        self.query_cache_size = max(0, query_cache_size)
        self._query_cache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()

    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generates embeddings for a list of texts using OpenAI with batching.
        Handles empty texts list gracefully.
        """
        if not texts:
            return []

        all_embeddings: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            response = self.client.embeddings.create(
                input=batch,
                model=self.model
            )
            # Ensure embeddings are stored in order
            batch_embeddings = [data.embedding for data in response.data]
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    def _get_query_embedding(self, query: str) -> np.ndarray:
        """Return a normalized query vector, keeping only a bounded LRU cache."""
        cache_key = (self.model, query)
        cached = self._query_cache.get(cache_key)
        if cached is not None:
            self._query_cache.move_to_end(cache_key)
            return cached

        embeddings = self._get_embeddings([query])
        if not embeddings:
            raise VectorIndexError("The embedding service returned no vector for the query.")

        vector = np.asarray([embeddings[0]], dtype=np.float32)
        faiss.normalize_L2(vector)
        if self.query_cache_size:
            self._query_cache[cache_key] = vector
            self._query_cache.move_to_end(cache_key)
            while len(self._query_cache) > self.query_cache_size:
                self._query_cache.popitem(last=False)
        return vector

    def build_index(self, chunks: List[DocumentChunk]) -> None:
        """Builds a FAISS index from the provided document chunks."""
        if not chunks:
            logger.warning("No chunks provided to build_index. Index will remain empty.")
            self.chunks = []
            self.index = faiss.IndexFlatIP(self.dimension)
            return

        self.chunks = list(chunks)
        texts = [chunk.content for chunk in self.chunks]
        embeddings = self._get_embeddings(texts)

        # Build float32 arrays directly to avoid an intermediate float64 allocation.
        embeddings_np = np.asarray(embeddings, dtype=np.float32)
        self.dimension = embeddings_np.shape[1]

        faiss.normalize_L2(embeddings_np)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings_np)
        logger.info("Successfully indexed %d chunks (dimension=%d)", len(self.chunks), self.dimension)

        for chunk, emb in zip(self.chunks, embeddings):
            chunk.embedding = emb

    def retrieve(self, query: str, k: int = 5) -> List[DocumentChunk]:
        """
        Retrieves top-k most relevant chunks for a given query.
        Returns empty list if index is not built or empty.
        """
        if not query.strip():
            return []

        if self.index is None:
            raise VectorIndexError("Index has not been built. Call build_index first.")

        if not self.chunks or self.index.ntotal == 0:
            return []

        # Bound k to available chunks
        k_actual = min(max(1, k), len(self.chunks))

        query_embedding_np = self._get_query_embedding(query)

        distances, indices = self.index.search(query_embedding_np, k_actual)

        retrieved_chunks: List[DocumentChunk] = []
        for idx in indices[0]:
            if idx != -1 and 0 <= idx < len(self.chunks):
                retrieved_chunks.append(self.chunks[idx])

        return retrieved_chunks

    def save_index(self, index_path: str) -> None:
        """Persist the FAISS index and chunk metadata to a file path or directory."""
        if self.index is None:
            raise VectorIndexError("No index to save.")
        index_file, chunks_file = self._index_paths(index_path)
        index_dir = os.path.dirname(index_file)
        if index_dir:
            os.makedirs(index_dir, exist_ok=True)
        faiss.write_index(self.index, index_file)
        with open(chunks_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model": self.model,
                    "dimension": self.dimension,
                    "chunks": [chunk.model_dump() for chunk in self.chunks],
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    @staticmethod
    def _index_paths(path: str) -> tuple[str, str]:
        if os.path.isdir(path) or not os.path.splitext(path)[1]:
            return os.path.join(path, "index.faiss"), os.path.join(path, "chunks.json")
        return path, f"{path}.chunks.json"

    def load_index(self, index_path: str, chunks: Optional[List[DocumentChunk]] = None) -> None:
        """Load an index and its chunks, or associate caller-supplied chunks with the index."""
        index_file, chunks_file = self._index_paths(index_path)
        if not os.path.exists(index_file):
            raise FileNotFoundError(f"FAISS index file not found at: {index_file}")
        self.index = faiss.read_index(index_file)
        if chunks is None:
            if not os.path.exists(chunks_file):
                raise FileNotFoundError(f"Chunk metadata file not found at: {chunks_file}")
            with open(chunks_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.model = data.get("model", self.model)
            self.chunks = [DocumentChunk(**item) for item in data.get("chunks", [])]
        else:
            self.chunks = list(chunks)
        self.dimension = self.index.d
        if self.index.ntotal != len(self.chunks):
            raise VectorIndexError(
                f"Index contains {self.index.ntotal} vectors but {len(self.chunks)} chunks were loaded."
            )
