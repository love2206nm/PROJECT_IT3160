"""
Hybrid Indexer for O*NET RAG Engine.
Combines Sparse BM25Okapi (exact keyword/tool match) and Dense FAISS (semantic embedding)
using a bundled local Quantized INT8 ONNX all-MiniLM-L6-v2 embedder (zero PyTorch, zero external API).
"""

from pathlib import Path
import re
from typing import List, Dict, Any, Optional, Set
import numpy as np
import joblib

try:
    import faiss
except ImportError:
    faiss = None

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

from source.model.LLM_model.rag.local_onnx_embedder import LocalOnnxEmbedder
from source.infrastructure.config import settings
from source.infrastructure.logger import get_logger

logger = get_logger(__name__)


def simple_tokenize(text: str) -> List[str]:
    """
    Tokenizer tailored for tech resumes and job descriptions.
    Preserves specialized tokens like C++, C#, .NET, Python-3, and removes punctuation.
    """
    text = text.lower()
    text = text.replace("c++", "cpp").replace("c#", "csharp").replace(".net", "dotnet")
    tokens = re.findall(r"\b[a-zA-Z0-9_\-\./]+\b", text)
    return tokens


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Applies L2 unit-norm normalization for Cosine similarity via FAISS IndexFlatIP."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HybridIndexer:
    """
    Manages both Sparse (BM25) and Dense (FAISS) indices over the 2,601 micro-chunks.
    Uses bundled local ONNX dense embeddings for 100% offline, low-RAM execution.
    """

    def __init__(
        self,
        embedding_model_name: Optional[str] = None,
        index_dir: Optional[Path] = None,
        dimension: Optional[int] = None,
        embedder_dir: Optional[Path] = None,
    ) -> None:
        self.embedding_model_name = (
            embedding_model_name or settings.RAG_EMBEDDING_MODEL
        )
        self.index_dir = index_dir or settings.FAISS_INDEX_DIR
        self.embedder_dir = embedder_dir or settings.RAG_EMBEDDER_DIR
        self.dimension = dimension or settings.RAG_EMBEDDING_DIM

        self.embedder: Optional[LocalOnnxEmbedder] = None
        self.faiss_index: Optional[Any] = None
        self.bm25_index: Optional[Any] = None

        self.chunk_ids: List[str] = []
        self.chunk_id_to_idx: Dict[str, int] = {}
        self.is_indexed: bool = False
        self._dense_compatible: bool = True

    def _get_embedder(self) -> Optional[LocalOnnxEmbedder]:
        """Lazy-loads local ONNX embedder on demand."""
        if self.embedder is None:
            try:
                self.embedder = LocalOnnxEmbedder(model_dir=self.embedder_dir)
            except Exception as e:
                logger.warning("Could not initialize LocalOnnxEmbedder (%s).", e)
                self.embedder = None
        return self.embedder

    def build_index(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Builds both BM25 and FAISS dense indices over the provided chunks
        using the local ONNX embedder (100% offline).
        """
        if not chunks:
            raise ValueError("Cannot build index on empty chunk list.")

        logger.info("Building Hybrid Index for %d micro-chunks...", len(chunks))

        self.chunk_ids = [c["chunk_id"] for c in chunks]
        self.chunk_id_to_idx = {cid: idx for idx, cid in enumerate(self.chunk_ids)}
        corpus_texts = [c["content"] for c in chunks]

        # 1. Build Sparse BM25 Index
        if BM25Okapi is None:
            raise ImportError("rank-bm25 is required. Install with 'pip install rank-bm25'.")

        tokenized_corpus = [simple_tokenize(text) for text in corpus_texts]
        self.bm25_index = BM25Okapi(tokenized_corpus)
        logger.info("Sparse BM25Okapi index built successfully.")

        # 2. Build Dense FAISS Index via Local ONNX Embedder
        if faiss is None:
            raise ImportError("faiss-cpu is required. Install with 'pip install faiss-cpu'.")

        embedder = self._get_embedder()
        if embedder is None:
            raise RuntimeError("LocalOnnxEmbedder is unavailable for building FAISS index.")

        logger.info("Generating 384-dim ONNX dense embeddings for %d chunks...", len(corpus_texts))
        embeddings_np = embedder.encode(corpus_texts, batch_size=32)
        if embeddings_np.ndim != 2 or embeddings_np.shape[0] != len(chunks):
            raise RuntimeError(
                f"Unexpected embedding matrix shape {embeddings_np.shape} for {len(chunks)} chunks."
            )
        normalized_embeddings = l2_normalize(embeddings_np)

        actual_dim = normalized_embeddings.shape[1]
        self.dimension = actual_dim
        self.faiss_index = faiss.IndexFlatIP(actual_dim)
        self.faiss_index.add(normalized_embeddings)
        self._dense_compatible = True

        logger.info(
            "Dense FAISS IndexFlatIP (dim=%d, count=%d) built successfully.",
            actual_dim,
            self.faiss_index.ntotal,
        )

        self.is_indexed = True

    def save_index(self, target_dir: Optional[Path] = None) -> None:
        """Serializes FAISS index and BM25 metadata to disk."""
        if not self.is_indexed or self.faiss_index is None:
            raise RuntimeError("Cannot save uninitialized or empty index.")

        out_dir = target_dir or self.index_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        faiss_file = out_dir / "dense_faiss.index"
        meta_file = out_dir / "hybrid_meta.joblib"

        logger.info("Saving FAISS index to '%s'...", faiss_file)
        faiss.write_index(self.faiss_index, str(faiss_file))

        metadata_payload = {
            "bm25_index": self.bm25_index,
            "chunk_ids": self.chunk_ids,
            "embedding_model_name": self.embedding_model_name,
            "dimension": self.dimension,
        }
        logger.info("Saving BM25 and chunk metadata to '%s'...", meta_file)
        joblib.dump(metadata_payload, meta_file)

        logger.info("Hybrid Index serialized successfully to '%s'.", out_dir)

    def load_index(self, source_dir: Optional[Path] = None) -> None:
        """Loads FAISS index and BM25 metadata from disk."""
        src_dir = source_dir or self.index_dir
        faiss_file = src_dir / "dense_faiss.index"
        meta_file = src_dir / "hybrid_meta.joblib"

        if not (faiss_file.exists() and meta_file.exists()):
            raise FileNotFoundError(
                f"Index files not found in '{src_dir}'. "
                "Run CLI 'python -m source.services.cli.build_rag_index_cli' first."
            )

        logger.info("Loading FAISS dense index from '%s'...", faiss_file)
        self.faiss_index = faiss.read_index(str(faiss_file))

        logger.info("Loading BM25 index and metadata from '%s'...", meta_file)
        payload = joblib.load(meta_file)
        self.bm25_index = payload["bm25_index"]
        self.chunk_ids = payload["chunk_ids"]
        self.chunk_id_to_idx = {cid: idx for idx, cid in enumerate(self.chunk_ids)}
        self.embedding_model_name = payload.get("embedding_model_name") or settings.RAG_EMBEDDING_MODEL
        self.dimension = payload.get("dimension", self.faiss_index.d)
        self._dense_compatible = self.faiss_index.d == settings.RAG_EMBEDDING_DIM

        self.is_indexed = True
        logger.info(
            "Hybrid Index loaded successfully (%d chunks, FAISS total=%d, dim=%d, dense_compatible=%s).",
            len(self.chunk_ids),
            self.faiss_index.ntotal,
            self.dimension,
            self._dense_compatible,
        )

    def search_sparse(
        self, query: str, allowed_chunk_ids: Optional[Set[str]] = None
    ) -> Dict[str, float]:
        """Queries BM25 index and returns {chunk_id: score} dict for allowed chunks."""
        if self.bm25_index is None:
            raise RuntimeError("BM25 index not initialized.")

        query_tokens = simple_tokenize(query)
        if not query_tokens:
            return {}

        scores = self.bm25_index.get_scores(query_tokens)
        results: Dict[str, float] = {}

        for idx, score in enumerate(scores):
            cid = self.chunk_ids[idx]
            if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                continue
            if score > 0.0:
                results[cid] = float(score)

        return results

    def search_dense(
        self, query: str, allowed_chunk_ids: Optional[Set[str]] = None, top_k: int = 50
    ) -> Dict[str, float]:
        """Queries FAISS dense index via local ONNX embedder and returns {chunk_id: cosine_sim} dict."""
        if not getattr(self, "_dense_compatible", True):
            return {}

        if self.faiss_index is None:
            raise RuntimeError("FAISS index not initialized.")

        embedder = self._get_embedder()
        if embedder is None:
            return {}

        query_vec = embedder.encode([query])
        if query_vec.shape[1] != self.faiss_index.d:
            logger.warning(
                "Query vector dim %d does not match FAISS dim %d. Skipping dense search.",
                query_vec.shape[1],
                self.faiss_index.d,
            )
            return {}

        search_k = min(len(self.chunk_ids), max(top_k * 3, 100))
        sims, indices = self.faiss_index.search(query_vec, search_k)

        results: Dict[str, float] = {}
        for sim, idx in zip(sims[0], indices[0]):
            if idx < 0 or idx >= len(self.chunk_ids):
                continue
            cid = self.chunk_ids[idx]
            if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                continue
            results[cid] = float(sim)

        return results
