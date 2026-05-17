"""
Generation layer — talks to a locally running Ollama instance.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from typing import Generator, List, Optional

from prompts import SOP_GENERATION_TEMPLATE, TONE_MODIFIERS, EDIT_TEMPLATE
from vectorstore import VectorStore

logger = logging.getLogger(__name__)

_OLLAMA_BASE = "http://localhost:11434"

RECOMMENDED_MODELS = [
    "llama3", "llama3:8b", "llama3.1", "llama3.1:8b",
    "mistral", "mistral:7b", "phi3", "gemma2",
]


# ── HTTP helpers ──────────────────────────────────────────────────────────────

def _post_json(endpoint: str, payload: dict, timeout: int = 300):
    url  = f"{_OLLAMA_BASE}{endpoint}"
    data = json.dumps(payload).encode()
    req  = urllib.request.Request(
        url, data=data,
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
    try:
        _get_json("/api/tags")
        return True
    except Exception:
        return False


def list_local_models() -> List[str]:
    try:
        data = _get_json("/api/tags")
        return [m["name"] for m in data.get("models", [])]
    except Exception as exc:
        logger.warning("Could not list Ollama models: %s", exc)
        return []


def pull_model(model_name: str) -> Generator[str, None, None]:
    try:
        resp = _post_json("/api/pull", {"name": model_name}, timeout=600)
        for line in resp:
            obj    = json.loads(line.decode())
            status = obj.get("status", "")
            yield status
    except Exception as exc:
        yield f"Error pulling model: {exc}"


# ── File reference parsing ────────────────────────────────────────────────────

def _parse_file_references(user_prompt: str):
    """
    Extract [use: filename.pdf] tags from the prompt.
    Returns (cleaned_prompt, list_of_filenames).
    """
    pattern  = r'\[use:\s*([^\]]+)\]'
    matches  = re.findall(pattern, user_prompt, re.IGNORECASE)
    filenames = [m.strip() for m in matches]
    cleaned  = re.sub(pattern, '', user_prompt, flags=re.IGNORECASE).strip()
    return cleaned, filenames


# ── Prompt builder ────────────────────────────────────────────────────────────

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


# ── Main streaming generation ─────────────────────────────────────────────────

def generate_sop_stream(
    user_prompt: str,
    store: VectorStore,
    model: str = "llama3",
    top_k: int = 5,
    tone: str = "storytelling",
    temperature: float = 0.75,
) -> Generator[str, None, None]:
    # Parse [use: file.pdf] tags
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
        logger.warning("File filter returned no chunks, falling back to full search.")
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


# ── Non-streaming wrapper ─────────────────────────────────────────────────────

def generate_sop(
    user_prompt: str,
    store: VectorStore,
    model: str = "llama3",
    top_k: int = 5,
    tone: str = "storytelling",
    temperature: float = 0.75,
) -> str:
    return "".join(generate_sop_stream(
        user_prompt=user_prompt,
        store=store,
        model=model,
        top_k=top_k,
        tone=tone,
        temperature=temperature,
    ))


# ── Edit / refinement ─────────────────────────────────────────────────────────

def edit_sop_stream(
    previous_output: str,
    user_feedback: str,
    model: str = "llama3",
    temperature: float = 0.5,
) -> Generator[str, None, None]:
    """
    Edit an existing draft based on user feedback.
    Lower temperature for conservative, targeted edits.
    """
    prompt = EDIT_TEMPLATE.format(
        previous_output=previous_output,
        user_feedback=user_feedback,
    )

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
            f"Detail: {exc}"
        )


# ── Retrieval helper ──────────────────────────────────────────────────────────

def get_retrieved_chunks(
    query: str,
    store: VectorStore,
    top_k: int = 5,
) -> List[dict]:
    return store.retrieve(query, top_k=top_k)