"""Gemma 4 integration: provider abstraction, extraction, and analyst narrative."""

from gemma.client import (
    ApiGemmaBackend,
    GemmaBackend,
    LocalGemmaBackend,
    MockGemmaBackend,
    get_gemma_client,
    reset_gemma_clients,
)
from gemma.extractor import ExtractionOutput, extract_all
from gemma.narrative import build_narrative_facts, generate_narrative

__all__ = [
    "GemmaBackend",
    "MockGemmaBackend",
    "LocalGemmaBackend",
    "ApiGemmaBackend",
    "get_gemma_client",
    "reset_gemma_clients",
    "ExtractionOutput",
    "extract_all",
    "build_narrative_facts",
    "generate_narrative",
]
