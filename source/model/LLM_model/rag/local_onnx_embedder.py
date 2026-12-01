"""
Lightweight Local ONNX Dense Embedder for O*NET RAG Engine.
Uses onnxruntime + HuggingFace tokenizers (zero PyTorch dependency)
with quantized INT8 all-MiniLM-L6-v2 bundled in models/embedder/.
"""

from pathlib import Path
from typing import List, Optional
import numpy as np

from source.infrastructure.config import settings
from source.infrastructure.logger import get_logger

logger = get_logger(__name__)


class LocalOnnxEmbedder:
    """
    Offline, zero-PyTorch ONNX sentence embedder producing 384-dim L2-normalized vectors.
    Designed for low-RAM deployments (e.g., Render 512MB) with zero external API calls.
    """

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        model_filename: str = "model_quantized.onnx",
        max_length: int = 256,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else settings.RAG_EMBEDDER_DIR
        self.model_path = self.model_dir / model_filename
        self.tokenizer_path = self.model_dir / "tokenizer.json"
        self.max_length = max_length

        self._session = None
        self._tokenizer = None
        self._input_names: List[str] = []

    def _ensure_loaded(self) -> None:
        """Lazy-loads ONNX Runtime session and fast Rust tokenizer on first use."""
        if self._session is not None and self._tokenizer is not None:
            return

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Local ONNX embedder model not found at '{self.model_path}'."
            )
        if not self.tokenizer_path.exists():
            raise FileNotFoundError(
                f"Local tokenizer not found at '{self.tokenizer_path}'."
            )

        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        logger.info("Loading local ONNX embedder from '%s'...", self.model_path)
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = [inp.name for inp in self._session.get_inputs()]

        tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        tokenizer.enable_truncation(max_length=self.max_length)
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self._tokenizer = tokenizer

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Encodes a list of texts into L2-normalized float32 embeddings of shape (N, 384).
        """
        if not texts:
            return np.zeros((0, settings.RAG_EMBEDDING_DIM), dtype=np.float32)

        self._ensure_loaded()
        all_vecs: List[np.ndarray] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encodings = self._tokenizer.encode_batch(batch)

            input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
            attention_mask = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)

            feeds = {}
            if "input_ids" in self._input_names:
                feeds["input_ids"] = input_ids
            if "attention_mask" in self._input_names:
                feeds["attention_mask"] = attention_mask
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.array([enc.type_ids for enc in encodings], dtype=np.int64)

            outputs = self._session.run(None, feeds)
            token_embeddings = outputs[0]  # (batch, seq_len, hidden_dim)

            # Mean pooling weighted by attention mask
            mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
            sum_embeddings = np.sum(token_embeddings * mask_expanded, axis=1)
            sum_mask = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
            pooled = (sum_embeddings / sum_mask).astype(np.float32)

            # L2 Normalize
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            normalized = (pooled / norms).astype(np.float32)
            all_vecs.append(normalized)

        return np.vstack(all_vecs)
