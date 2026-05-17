"""
Generation layer — talks to a locally running Ollama instance.

Supports:
  - Streaming responses (yields tokens as they arrive).
  - Non-streaming (returns full text at once).
  - Model health-check / auto-pull.
"""

from __future__ import annotations
import re

import json
import logging
import urllib.error
import urllib.request
from typing import Generator, List, Optional

from prompts import SOP_GENERATION_TEMPLATE, TONE_MODIFIERS
from vectorstore import VectorStore

logger = logging.getLogger(__name__)

# Default Ollama endpoint
_OLLAMA_BASE = "http://localhost:11434"

# Recommended models (user must have at least one pulled locally)
RECOMMENDED_MODELS = [
    "llama3",
    "llama3:8b",
    "llama3.1",
    "llama3.1:8b",
    "mistral",
    "mistral:7b",
    "phi3",
    "gemma2",
]


# ── Ollama HTTP helpers ───────────────────────────────────────────────────────

def _post_json(endpoint: str, payload: dict, timeout: int = 300):
    """Low-level POST to Ollama; returns the raw urllib response object."""
    url = f"{_OLLAMA_BASE}{endpoint}"
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout)


def _get_json(endpoint: str, timeout: int = 10) -> dict:
    url = f"{_OLLAMA_BASE}{endpoint}"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


# ── Model management ──────────────────────────────────────────────────────────

def ollama_is_running() -> bool:
    """Return True if the Ollama daemon is reachable."""
    try:
        _get_json("/api/tags")
        return True
    except Exception:
        return False


def list_local_models() -> List[str]:
    """Return names of models already pulled locally."""
    try:
        data = _get_json("/api/tags")
        return [m["name"] for m in data.get("models", [])]
    except Exception as exc:
        logger.warning("Could not list Ollama models: %s", exc)
        return []


def pull_model(model_name: str) -> Generator[str, None, None]:
    """
    Pull a model from the Ollama registry.
    Yields status strings so the caller can show progress.
    """
    try:
        resp = _post_json("/api/pull", {"name": model_name}, timeout=600)
        for line in resp:
            obj = json.loads(line.decode())
            status = obj.get("status", "")
            yield status
    except Exception as exc:
        yield f"Error pulling model: {exc}"


# ── Core generation ───────────────────────────────────────────────────────────


def _parse_file_references(user_prompt: str):
    """
    Extract [use: filename.pdf] tags from the prompt.
    Returns (cleaned_prompt, list_of_filenames)
    """
    pattern = r'\[use:\s*([^\]]+)\]'
    matches = re.findall(pattern, user_prompt, re.IGNORECASE)
    filenames = [m.strip() for m in matches]
    cleaned = re.sub(pattern, '', user_prompt, flags=re.IGNORECASE).strip()
    return cleaned, filenames


def _build_prompt(
    user_prompt: str,
    retrieved_chunks: List[dict],
    tone: str = "storytelling",
) -> str:
    tone_modifier = TONE_MODIFIERS.get(tone, TONE_MODIFIERS["storytelling"])

    if retrieved_chunks:
        chunk_block = "\n\n---\n\n".join(
            f"[Source: {c['source']}]\n{c['text']}"
            for c in retrieved_chunks
        )
    else:
        chunk_block = (
            "No reference examples available. "
            "Generate high-quality writing based on the user request alone."
        )

    return SOP_GENERATION_TEMPLATE.format(
        retrieved_chunks=chunk_block,
        user_prompt=user_prompt,
        tone_modifier=tone_modifier,
    )


def generate_sop_stream(
    user_prompt: str,
    store: VectorStore,
    model: str = "llama3",
    top_k: int = 5,
    tone: str = "storytelling",
    temperature: float = 0.75,
) -> Generator[str, None, None]:
    # Parse any [use: filename.pdf] tags
    cleaned_prompt, file_refs = _parse_file_references(user_prompt)

    # Build retrieval filter if specific files were requested
    where_filter = None
    if file_refs:
        if len(file_refs) == 1:
            where_filter = {"filename": {"$eq": file_refs[0]}}
        else:
            where_filter = {"filename": {"$in": file_refs}}
        logger.info("Filtering retrieval to files: %s", file_refs)

    # Retrieve
    chunks = store.retrieve(cleaned_prompt, top_k=top_k, where=where_filter)

    # Fall back to unfiltered if the file filter returned nothing
    if not chunks and file_refs:
        logger.warning(
            "File filter returned no chunks, falling back to full search.")
        chunks = store.retrieve(cleaned_prompt, top_k=top_k)

    logger.info("Retrieved %d chunks for generation.", len(chunks))

    prompt = _build_prompt(cleaned_prompt, chunks, tone=tone)

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": 2048,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
        },
    }

    try:
        resp = _post_json("/api/generate", payload, timeout=300)
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            token = obj.get("response", "")
            if token:
                token = token.replace("—", ",").replace("–", ",")
                yield token

            if obj.get("done", False):
                break

    except urllib.error.URLError as exc:
        raise ConnectionError(
            f"Cannot reach Ollama at {_OLLAMA_BASE}. "
            "Make sure Ollama is running. "
            f"Detail: {exc}"
        )


def generate_sop(
    user_prompt: str,
    store: VectorStore,
    model: str = "llama3",
    top_k: int = 5,
    tone: str = "storytelling",
    temperature: float = 0.75,
) -> str:
    """
    Non-streaming wrapper — returns the complete SOP as a single string.
    Useful for testing or batch generation.
    """
    parts = []
    for token in generate_sop_stream(
        user_prompt=user_prompt,
        store=store,
        model=model,
        top_k=top_k,
        tone=tone,
        temperature=temperature,
    ):
        parts.append(token)
    return "".join(parts)


def get_retrieved_chunks(
    query: str,
    store: VectorStore,
    top_k: int = 5,
) -> List[dict]:
    """Expose retrieval separately (useful for the 'show retrieved context' UI panel)."""
    return store.retrieve(query, top_k=top_k)
