"""
Embedding Service
=================
Generates semantic vector embeddings from text using sentence-transformers.

Model: all-MiniLM-L6-v2
    - Produces 384-dimensional vectors
    - Loaded once (thread-safe singleton) and cached locally
    - Uses local_files_only fast path first to avoid network stalls
    - Falls back to direct Transformers AutoModel + mean pooling if
      sentence_transformers top-level trainer imports fail
"""

import logging
import os
import threading
import time
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class _TransformersMiniLMFallback:
    """Lightweight AutoModel + mean-pooling wrapper matching SentenceTransformer.encode()."""

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModel, AutoTokenizer

        hf_id = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(hf_id, local_files_only=True)
            self.model = AutoModel.from_pretrained(hf_id, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(hf_id)
            self.model = AutoModel.from_pretrained(hf_id)
        self.model.eval()
        self._torch = torch

    def encode(
        self,
        inputs,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ):
        single = isinstance(inputs, str)
        texts = [inputs] if single else list(inputs)
        all_vecs = []

        with self._torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                outputs = self.model(**encoded)
                token_embeddings = outputs.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
                summed = self._torch.sum(token_embeddings * mask, dim=1)
                counts = self._torch.clamp(mask.sum(dim=1), min=1e-9)
                pooled = summed / counts
                if normalize_embeddings:
                    pooled = self._torch.nn.functional.normalize(pooled, p=2, dim=1)
                all_vecs.append(pooled.cpu().numpy())

        stacked = np.vstack(all_vecs)
        return stacked[0] if single else stacked


class EmbeddingService:
    """Thread-safe lazy/prewarmed Sentence-BERT embedding service (384-dim)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._backend_used: str = "unloaded"
        self._lock = threading.Lock()
        self._loading_status: str = "idle"  # idle | loading | ready | error
        self._load_duration_seconds: Optional[float] = None
        self._last_error: Optional[str] = None
        self.vector_dimension = 384

    def prewarm_async(self) -> None:
        """Start loading SBERT in a background daemon thread at server startup."""
        if self._model is not None or self._loading_status == "loading":
            return

        def _worker():
            try:
                self._load_model()
            except Exception as exc:
                logger.warning("Background SBERT prewarm failed: %s", exc)

        t = threading.Thread(target=_worker, name="sbert-prewarm", daemon=True)
        t.start()

    def _load_model(self):
        """Load all-MiniLM-L6-v2 once with clear progress logs and local cache priority."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            self._loading_status = "loading"
            self._last_error = None
            t0 = time.perf_counter()

            # Prevent Windows tokenizer deadlocks, HF telemetry stalls & advisory spam
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

            model = None
            backend_used = "sentence_transformers"

            try:
                print(f"[SBERT 1/3] Importing PyTorch & SentenceTransformer ({self.model_name})...", flush=True)
                logger.info("Importing sentence_transformers for model '%s'...", self.model_name)
                try:
                    from sentence_transformers import SentenceTransformer

                    print(f"[SBERT 2/3] Loading '{self.model_name}' (checking local cache first)...", flush=True)
                    try:
                        model = SentenceTransformer(
                            self.model_name,
                            device="cpu",
                            local_files_only=True,
                        )
                        logger.info("Loaded '%s' from local HuggingFace cache.", self.model_name)
                    except Exception as cache_exc:
                        print(
                            f"[SBERT 2/3] Local cache miss ({type(cache_exc).__name__}); downloading & caching '{self.model_name}'...",
                            flush=True,
                        )
                        logger.info("Local cache miss for '%s'; downloading from HuggingFace Hub...", self.model_name)
                        model = SentenceTransformer(
                            self.model_name,
                            device="cpu",
                            local_files_only=False,
                        )
                except Exception as sbert_exc:
                    print(
                        f"[SBERT 2/3] SentenceTransformer import/load issue ({sbert_exc}); using direct Transformers AutoModel loader...",
                        flush=True,
                    )
                    logger.warning("SentenceTransformer failed (%s); falling back to Transformers AutoModel.", sbert_exc)
                    model = _TransformersMiniLMFallback(self.model_name)
                    backend_used = "transformers_automodel"

                print("[SBERT 3/3] Verifying 384-dimensional embedding output...", flush=True)
                test_embedding = model.encode("test", convert_to_numpy=True, normalize_embeddings=True)
                actual_dim = int(len(test_embedding))
                if actual_dim != 384:
                    raise RuntimeError(f"Expected 384-dim embedding for '{self.model_name}', got {actual_dim}")

                self.vector_dimension = actual_dim
                self._model = model
                self._backend_used = backend_used
                self._loading_status = "ready"
                self._load_duration_seconds = round(time.perf_counter() - t0, 2)
                print(
                    f"[SBERT READY] '{self.model_name}' loaded via {backend_used} ({actual_dim}-dim) in {self._load_duration_seconds}s.",
                    flush=True,
                )
                logger.info(
                    "SBERT model '%s' ready via %s (%d-dim) in %.2fs",
                    self.model_name,
                    backend_used,
                    actual_dim,
                    self._load_duration_seconds,
                )
            except Exception as e:
                self._loading_status = "error"
                self._last_error = str(e)
                logger.error("Failed to load embedding model '%s': %s", self.model_name, e)
                raise RuntimeError(f"Failed to load embedding model '{self.model_name}': {e}") from e

            return self._model

    def generate_embedding(self, text: str) -> Optional[List[float]]:
        """Generate a 384-dimensional unit semantic embedding for a single text."""
        if not text or not text.strip():
            logger.warning("Empty text provided for embedding generation")
            return None

        try:
            model = self._load_model()
            if len(text) > 1500:
                text = text[:1500]
                logger.info("Text truncated to 1500 chars for embedding")

            embedding = model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return embedding.tolist()
        except Exception as e:
            logger.error("Embedding generation failed: %s", e)
            raise RuntimeError(f"Failed to generate embedding: {e}") from e

    def generate_embeddings(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Generate 384-dimensional embeddings for multiple texts in a single batch."""
        if not texts:
            return []

        valid_indices = []
        valid_texts = []
        for i, text in enumerate(texts):
            if text and text.strip():
                truncated = text[:1500] if len(text) > 1500 else text
                valid_texts.append(truncated)
                valid_indices.append(i)

        if not valid_texts:
            return [None] * len(texts)

        try:
            model = self._load_model()
            embeddings = model.encode(
                valid_texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                batch_size=32,
                show_progress_bar=False,
            )
            results: List[Optional[List[float]]] = [None] * len(texts)
            for idx, embedding in zip(valid_indices, embeddings):
                results[idx] = embedding.tolist()

            logger.info("Generated %d embeddings in batch", len(valid_texts))
            return results
        except Exception as e:
            logger.error("Batch embedding generation failed: %s", e)
            raise RuntimeError(f"Failed to generate batch embeddings: {e}") from e

    @staticmethod
    def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        """Calculate cosine similarity between two embedding vectors."""
        a = np.array(vec_a, dtype=np.float32)
        b = np.array(vec_b, dtype=np.float32)

        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        similarity = float(dot_product / (norm_a * norm_b))
        return max(-1.0, min(1.0, similarity))

    def get_model_info(self) -> dict:
        """Return live status and metadata for the SBERT embedding model."""
        return {
            "model_name": self.model_name,
            "vector_dimension": self.vector_dimension,
            "model_loaded": self._model is not None,
            "backend_used": self._backend_used,
            "loading_status": self._loading_status,
            "load_duration_seconds": self._load_duration_seconds,
            "last_error": self._last_error,
            "description": (
                "Sentence-BERT model that converts text into 384-dimensional "
                "semantic vectors. Cached locally and loaded once."
            ),
            "input": "Any text (sentence, paragraph, or document up to ~256 tokens)",
            "output": f"Vector of {self.vector_dimension} floating-point numbers",
            "similarity_metric": "Cosine similarity (range: -1 to 1)",
        }


embedding_service = EmbeddingService()
