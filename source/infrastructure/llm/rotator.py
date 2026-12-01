"""
Key & Model Rotator for Google Gemini API.
Provides:
- Thread-safe Multi-Key Pool with automatic 429 / ResourceExhausted cooldown.
- Batch and single Embedding generation (with outputDimensionality support).
- Automatic Model Cascading fallback for text generation / chat.
- Streaming chunk normalizer.
"""

import time
import json
import ssl
import threading
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional, Generator, Union

from source.infrastructure.config import settings
from source.infrastructure.logger import get_logger

logger = get_logger(__name__)


def extract_content_text(content: Any) -> str:
    """Normalizes response content from strings or LangChain chunk blocks into clean text."""
    if hasattr(content, "content"):
        content = content.content

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content) if content is not None else ""


class KeyAndModelRotator:
    """
    Manages API keys and model fallbacks for Google Gemini services.
    Ensures zero downtime by rotating keys on 429 and falling back across model tiers.
    """

    def __init__(
        self,
        api_keys: Optional[List[str]] = None,
        fallback_models: Optional[List[str]] = None,
        cooldown_seconds: float = 60.0,
    ) -> None:
        self.api_keys: List[str] = api_keys or settings.all_gemini_keys
        if not self.api_keys and settings.GEMINI_API_KEY:
            self.api_keys = [settings.GEMINI_API_KEY]

        self.fallback_models: List[str] = fallback_models or settings.GEMINI_FALLBACK_MODELS
        self.cooldown_seconds: float = cooldown_seconds

        # Track key cooldowns: {api_key: cooldown_until_timestamp}
        self._key_cooldowns: Dict[str, float] = {k: 0.0 for k in self.api_keys}
        self._current_key_idx: int = 0
        self._lock = threading.Lock()
        self._ssl_ctx = ssl.create_default_context()

        logger.info(
            "KeyAndModelRotator initialized with %d API keys and %d fallback models.",
            len(self.api_keys),
            len(self.fallback_models),
        )

    def get_active_key(self) -> str:
        """Retrieves next non-cooldown API key using round-robin."""
        with self._lock:
            if not self.api_keys:
                raise RuntimeError("No Gemini API keys configured. Set GEMINI_API_KEYS in .env.")

            now = time.time()
            total_keys = len(self.api_keys)

            # 1. Search for available non-cooling key
            for offset in range(total_keys):
                idx = (self._current_key_idx + offset) % total_keys
                k = self.api_keys[idx]
                if self._key_cooldowns.get(k, 0.0) <= now:
                    self._current_key_idx = (idx + 1) % total_keys
                    return k

            # 2. If all keys are in cooldown, identify the soonest key
            soonest_key = min(self.api_keys, key=lambda k: self._key_cooldowns.get(k, 0.0))
            wait_time = max(0.0, self._key_cooldowns.get(soonest_key, 0.0) - now)

        if wait_time > 0:
            logger.info(
                "All %d Gemini API keys in cooldown. Waiting %.1fs for key recovery...",
                total_keys,
                wait_time,
            )
            time.sleep(wait_time + 0.5)

        return soonest_key

    def mark_key_rate_limited(self, key: str, reason: str = "Rate Limit 429") -> None:
        """Puts a specific key into temporary cooldown."""
        with self._lock:
            cooldown_until = time.time() + self.cooldown_seconds
            self._key_cooldowns[key] = cooldown_until
            masked_key = key[:6] + "..." + key[-4:] if len(key) > 10 else "***"
            logger.warning(
                "Gemini API key [%s] hit %s. Placed in cooldown for %.0f seconds.",
                masked_key,
                reason,
                self.cooldown_seconds,
            )

    # ==========================================================================
    # Gemini Embeddings API (REST)
    # ==========================================================================

    def embed_text(
        self,
        text: str,
        model_name: Optional[str] = None,
        dimension: Optional[int] = None,
    ) -> List[float]:
        """Generates embedding for a single text chunk with automatic key rotation."""
        res = self.batch_embed_texts([text], model_name=model_name, dimension=dimension)
        return res[0] if res else []

    def batch_embed_texts(
        self,
        texts: List[str],
        model_name: Optional[str] = None,
        dimension: Optional[int] = None,
        batch_size: int = 20,
    ) -> List[List[float]]:
        """
        Embeds a list of texts using Gemini batchEmbedContents with automatic key rotation on 429.
        Handles text batching up to batch_size items per call (safe under 30k TPM).
        """
        if not texts:
            return []

        model = model_name or settings.RAG_EMBEDDING_MODEL
        if not model.startswith("models/"):
            model = f"models/{model}"

        dim = dimension or settings.RAG_EMBEDDING_DIM
        all_embeddings: List[List[float]] = []

        total_batches = (len(texts) + batch_size - 1) // batch_size
        logger.info("Batch embedding %d texts in %d batches (batch_size=%d)...", len(texts), total_batches, batch_size)

        # Split into batches of up to batch_size
        for batch_idx, i in enumerate(range(0, len(texts), batch_size), 1):
            chunk_slice = texts[i : i + batch_size]
            embeddings = self._execute_batch_embed_with_retry(
                chunk_slice, model=model, dimension=dim
            )
            all_embeddings.extend(embeddings)

            if batch_idx < total_batches:
                time.sleep(0.3)

        return all_embeddings

    def _execute_batch_embed_with_retry(
        self,
        batch_texts: List[str],
        model: str,
        dimension: int,
        max_attempts: int = 4,
    ) -> List[List[float]]:
        """Executes a single batch embed request with failover across API keys."""
        requests_payload = [
            {
                "model": model,
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": dimension,
            }
            for t in batch_texts
        ]
        body = json.dumps({"requests": requests_payload}).encode("utf-8")

        for attempt in range(max_attempts):
            api_key = self.get_active_key()
            url = f"https://generativelanguage.googleapis.com/v1beta/{model}:batchEmbedContents?key={api_key}"
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            try:
                with urllib.request.urlopen(req, context=self._ssl_ctx, timeout=30.0) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    raw_embeds = resp_data.get("embeddings", [])
                    return [item.get("values", []) for item in raw_embeds]
            except urllib.error.HTTPError as http_err:
                if http_err.code == 429:
                    self.mark_key_rate_limited(api_key, f"HTTP 429 {http_err.reason}")
                    time.sleep(0.5)
                    continue
                elif http_err.code == 400:
                    err_msg = http_err.read().decode("utf-8", errors="ignore")
                    if "API_KEY_INVALID" in err_msg:
                        self.mark_key_rate_limited(api_key, "Invalid API Key")
                        time.sleep(0.5)
                        continue
                    logger.error("Gemini Batch Embed HTTP 400 error: %s", err_msg)
                    raise
                else:
                    err_msg = http_err.read().decode("utf-8", errors="ignore")
                    logger.error(
                        "Gemini Batch Embed HTTP %d error: %s", http_err.code, err_msg
                    )
                    raise
            except Exception as e:
                logger.warning("Gemini Batch Embed request error (attempt %d): %s", attempt + 1, e)
                if attempt == max_attempts - 1:
                    raise
                time.sleep(1.0)

        raise RuntimeError("Exceeded maximum retry attempts for Gemini Batch Embeddings.")

    # ==========================================================================
    # LangChain Chat Model Factory with Multi-Key & Model Cascading
    # ==========================================================================

    def _build_google_chat(
        self,
        model_name: str,
        api_key: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> Any:
        from langchain_google_genai import ChatGoogleGenerativeAI

        clean_name = model_name[len("models/") :] if model_name.startswith("models/") else model_name
        return ChatGoogleGenerativeAI(
            model=clean_name,
            google_api_key=api_key,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

    def create_chat_llm(
        self,
        preferred_model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        streaming: bool = True,
    ) -> Any:
        """
        Creates a resilient LangChain chat proxy backed by KeyAndModelRotator.
        Automatically rotates Gemini API keys on 429/quota exhaustion and cascades across fallback models.
        """
        return ResilientChatLLM(
            rotator=self,
            preferred_model=preferred_model or settings.FAST_LLM_MODEL,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def execute_with_fallback(
        self,
        call_fn: Any,
        preferred_model: Optional[str] = None,
        max_retries: int = 3,
    ) -> Any:
        """
        Executes a LangChain invocation with automatic key rotation and model cascading.
        If preferred_model returns 429 or quota error on all keys, cascades to fallback models.
        """
        base_model = preferred_model or settings.FAST_LLM_MODEL
        models_to_try = [base_model] + [m for m in self.fallback_models if m != base_model]

        last_error = None
        for model in models_to_try:
            m_clean = model[len("models/") :] if model.startswith("models/") else model
            for attempt in range(max_retries):
                key = self.get_active_key()
                try:
                    return call_fn(model=m_clean, key=key)
                except Exception as e:
                    err_str = str(e).lower()
                    if any(tok in err_str for tok in ["429", "quota", "resource_exhausted", "rate limit", "api_key_invalid"]):
                        self.mark_key_rate_limited(key, f"RateLimit/Invalid on {m_clean}")
                        last_error = e
                        continue
                    else:
                        logger.warning("Execution error with model '%s': %s", m_clean, e)
                        last_error = e
                        break  # Non-rate-limit error: proceed to next model

        logger.error("All fallback models and API keys exhausted. Last error: %s", last_error)
        raise last_error or RuntimeError("All Gemini models/keys exhausted.")


class _ResilientStructuredRunnable:
    """Wraps with_structured_output() so .invoke() inherits key rotation & model cascading."""

    def __init__(self, parent: "ResilientChatLLM", schema: Any, **kwargs: Any) -> None:
        self._parent = parent
        self._schema = schema
        self._kwargs = kwargs

    def invoke(self, messages: Any, **invoke_kwargs: Any) -> Any:
        def _call(model: str, key: str) -> Any:
            llm = self._parent.rotator._build_google_chat(
                model_name=model,
                api_key=key,
                temperature=self._parent.temperature,
                max_tokens=self._parent.max_tokens,
            )
            structured = llm.with_structured_output(self._schema, **self._kwargs)
            return structured.invoke(messages, **invoke_kwargs)

        return self._parent.rotator.execute_with_fallback(
            _call,
            preferred_model=self._parent.preferred_model,
            max_retries=max(2, len(self._parent.rotator.api_keys)),
        )


class ResilientChatLLM:
    """
    Lightweight proxy compatible with LangChain chat interface (.invoke, .stream, .with_structured_output).
    Provides transparent multi-key rotation and fallback model cascading on quota / 429 errors.
    """

    def __init__(
        self,
        rotator: KeyAndModelRotator,
        preferred_model: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> None:
        self.rotator = rotator
        self.preferred_model = preferred_model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _ResilientStructuredRunnable:
        return _ResilientStructuredRunnable(self, schema, **kwargs)

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        def _call(model: str, key: str) -> Any:
            llm = self.rotator._build_google_chat(
                model_name=model,
                api_key=key,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return llm.invoke(messages, **kwargs)

        return self.rotator.execute_with_fallback(
            _call,
            preferred_model=self.preferred_model,
            max_retries=max(2, len(self.rotator.api_keys)),
        )

    def stream(self, messages: Any, **kwargs: Any) -> Generator[Any, None, None]:
        models_to_try = [self.preferred_model] + [
            m for m in self.rotator.fallback_models if m != self.preferred_model
        ]
        max_retries = max(2, len(self.rotator.api_keys))
        last_error = None

        for model in models_to_try:
            m_clean = model[len("models/") :] if model.startswith("models/") else model
            for _ in range(max_retries):
                key = self.rotator.get_active_key()
                yielded_any = False
                try:
                    llm = self.rotator._build_google_chat(
                        model_name=m_clean,
                        api_key=key,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                    )
                    for chunk in llm.stream(messages, **kwargs):
                        yielded_any = True
                        yield chunk
                    return
                except Exception as e:
                    if yielded_any:
                        raise
                    err_str = str(e).lower()
                    if any(tok in err_str for tok in ["429", "quota", "resource_exhausted", "rate limit", "api_key_invalid"]):
                        self.rotator.mark_key_rate_limited(key, f"Stream RateLimit on {m_clean}")
                        last_error = e
                        continue
                    logger.warning("Stream execution error with model '%s': %s", m_clean, e)
                    last_error = e
                    break

        raise last_error or RuntimeError("All Gemini models/keys exhausted during streaming.")


# Singleton Rotator Instance
global_rotator = KeyAndModelRotator()
