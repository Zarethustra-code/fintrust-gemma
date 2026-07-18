"""Gemma 4 provider abstraction — mock / local / api backends.

One interface, three interchangeable implementations, selected by ``GEMMA_BACKEND``:

* ``MockGemmaBackend`` (default) — fully offline and deterministic. It does not
  call any model; it parses the *structured* demo/test documents by rule and
  templates the narrative from supplied facts. This is what powers the tests and
  the zero-setup demo. Every output it produces is clearly attributable to the
  ``mock`` backend, so it is never mistaken for a real model result.
* ``LocalGemmaBackend`` — a local Hugging Face / Transformers Gemma checkpoint
  (needs the optional deps + a downloaded model; see requirements-gemma.txt).
* ``ApiGemmaBackend`` — an external inference endpoint (OpenAI-compatible chat or a
  generic completion API) configured via ``GEMMA_API_URL`` / ``GEMMA_API_KEY``.

The two model-backed backends build prompts in ``gemma.prompts`` and parse the
reply defensively; the caller (``gemma.extractor``) then validates the result
against the Pydantic schemas, so malformed model output can never corrupt a report.

All backends return *raw candidate* dicts/strings; validation is the extractor's
job. Backends never raise on model/parse failure — they degrade to empty results.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from abc import ABC, abstractmethod
from typing import Optional

from config import (
    gemma_api_key,
    gemma_api_url,
    gemma_backend,
    gemma_model_id,
    gemma_timeout_seconds,
)
from gemma import prompts
from gemma.mock_extraction import (
    mock_classify,
    mock_cross_document,
    mock_extract,
    mock_narrative,
)

logger = logging.getLogger("fintrust.gemma")


def extract_json(text: str) -> Optional[dict]:
    """Best-effort extraction of a JSON object from a model reply (never raises)."""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


class GemmaBackend(ABC):
    """Common contract for all Gemma backends."""

    name: str = "base"

    @property
    def available(self) -> bool:  # pragma: no cover - overridden
        return False

    @abstractmethod
    def extract(self, filename: str, text: str) -> dict:
        """Return a raw (unvalidated) extraction dict for one document."""

    @abstractmethod
    def classify(self, filename: str, text: str) -> str:
        """Return a document-type string."""

    @abstractmethod
    def cross_document(self, per_doc_facts: list[dict]) -> list[dict]:
        """Return raw cross-document finding dicts."""

    @abstractmethod
    def narrate(self, facts: dict) -> Optional[str]:
        """Return an analyst narrative string, or None if unavailable."""


class MockGemmaBackend(GemmaBackend):
    """Deterministic, offline backend. Rule-based; loads no model.

    Clearly synthetic: it parses structured documents and templates the narrative.
    Suitable for tests and the reliable offline demo. NOT a substitute for the real
    Gemma model on unstructured, real-world documents.
    """

    name = "mock"

    @property
    def available(self) -> bool:
        return True

    def extract(self, filename: str, text: str) -> dict:
        return mock_extract(filename, text)

    def classify(self, filename: str, text: str) -> str:
        return mock_classify(filename, text)

    def cross_document(self, per_doc_facts: list[dict]) -> list[dict]:
        return mock_cross_document(per_doc_facts)

    def narrate(self, facts: dict) -> Optional[str]:
        return mock_narrative(facts)


class _LLMGemmaBackend(GemmaBackend):
    """Shared logic for model-backed backends (local + api).

    Subclasses implement :meth:`_generate`. Everything else — prompt building,
    JSON extraction, graceful degradation — lives here.
    """

    def _generate(self, prompt: str, system: str, max_new_tokens: int) -> Optional[str]:
        raise NotImplementedError

    def extract(self, filename: str, text: str) -> dict:
        prompt = prompts.build_extraction_prompt(filename, text)
        reply = self._safe_generate(prompt, prompts.EXTRACTION_SYSTEM, 1024)
        data = extract_json(reply or "")
        if data is None:
            logger.warning("Gemma extraction returned no parseable JSON for %s.", filename)
            return {}
        return data

    def classify(self, filename: str, text: str) -> str:
        prompt = prompts.build_classification_prompt(filename, text)
        reply = self._safe_generate(prompt, prompts.EXTRACTION_SYSTEM, 64)
        data = extract_json(reply or "")
        if isinstance(data, dict) and data.get("document_type"):
            return str(data["document_type"])
        # Fall back to the deterministic classifier rather than guessing.
        return mock_classify(filename, text)

    def cross_document(self, per_doc_facts: list[dict]) -> list[dict]:
        prompt = prompts.build_cross_document_prompt(per_doc_facts)
        reply = self._safe_generate(prompt, prompts.EXTRACTION_SYSTEM, 512)
        data = extract_json(reply or "")
        if isinstance(data, dict) and isinstance(data.get("findings"), list):
            return data["findings"]
        return []

    def narrate(self, facts: dict) -> Optional[str]:
        prompt = prompts.build_narrative_prompt(facts)
        return self._safe_generate(prompt, prompts.NARRATIVE_SYSTEM, 256)

    def _safe_generate(self, prompt: str, system: str, max_new_tokens: int) -> Optional[str]:
        try:
            return self._generate(prompt, system, max_new_tokens)
        except Exception as exc:  # never let a backend failure crash a request
            logger.warning("Gemma %s backend generation failed: %s", self.name, exc)
            return None


class LocalGemmaBackend(_LLMGemmaBackend):
    """Local Transformers Gemma checkpoint (lazy-loaded, greedy decoding)."""

    name = "local"

    def __init__(self, model_id: Optional[str] = None) -> None:
        self.model_id = model_id or gemma_model_id()
        self._pipe = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._load_failed = False

    @property
    def available(self) -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except Exception:
            return False
        return not self._load_failed

    def _get_pipe(self):
        if self._pipe is not None or self._load_failed:
            return self._pipe
        with self._load_lock:
            if self._pipe is None and not self._load_failed:
                try:
                    from transformers import pipeline

                    logger.info("Loading local Gemma model '%s' (first use)…", self.model_id)
                    self._pipe = pipeline(
                        "text-generation", model=self.model_id, device_map="auto"
                    )
                except Exception as exc:
                    logger.error("Failed to load local Gemma model: %s", exc)
                    self._load_failed = True
                    self._pipe = None
        return self._pipe

    def _generate(self, prompt: str, system: str, max_new_tokens: int) -> Optional[str]:
        pipe = self._get_pipe()
        if pipe is None:
            return None
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        with self._infer_lock:
            output = pipe(
                messages,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # greedy -> deterministic
                return_full_text=False,
            )
        if not output:
            return None
        generated = output[0].get("generated_text")
        if isinstance(generated, list):  # chat format -> list of message dicts
            return generated[-1].get("content", "") if generated else ""
        return str(generated or "")


class ApiGemmaBackend(_LLMGemmaBackend):
    """External Gemma inference endpoint (OpenAI-compatible chat or generic)."""

    name = "api"

    def __init__(self, url: Optional[str] = None, api_key: Optional[str] = None) -> None:
        self.url = url or gemma_api_url()
        self.api_key = api_key or gemma_api_key()
        self.model_id = gemma_model_id()

    @property
    def available(self) -> bool:
        return bool(self.url)

    def _generate(self, prompt: str, system: str, max_new_tokens: int) -> Optional[str]:
        if not self.url:
            return None
        import requests

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        # OpenAI-compatible chat payload (works with vLLM / TGI OpenAI routes and
        # most hosted Gemma endpoints). A raw endpoint can adapt via a proxy.
        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_new_tokens,
            "temperature": 0.0,
        }
        resp = requests.post(
            self.url, headers=headers, json=payload, timeout=gemma_timeout_seconds()
        )
        resp.raise_for_status()
        data = resp.json()
        # Try the common shapes without assuming one.
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            pass
        for key in ("text", "output", "generated_text", "response"):
            if isinstance(data.get(key), str):
                return data[key]
        return None


# --------------------------------------------------------------------------- #
# Factory — one cached instance per backend.
# --------------------------------------------------------------------------- #
_CLIENTS: dict[str, GemmaBackend] = {}
_CLIENTS_LOCK = threading.Lock()


def get_gemma_client() -> GemmaBackend:
    """Return the configured Gemma backend (cached per backend name)."""
    backend = gemma_backend()
    client = _CLIENTS.get(backend)
    if client is None:
        with _CLIENTS_LOCK:
            client = _CLIENTS.get(backend)
            if client is None:
                if backend == "local":
                    client = LocalGemmaBackend()
                elif backend == "api":
                    client = ApiGemmaBackend()
                else:
                    client = MockGemmaBackend()
                _CLIENTS[backend] = client
    return client


def reset_gemma_clients() -> None:
    """Drop cached clients (tests only, so a backend switch takes effect)."""
    with _CLIENTS_LOCK:
        _CLIENTS.clear()
