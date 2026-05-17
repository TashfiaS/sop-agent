"""
Document ingestion pipeline.

Responsibilities:
  - Accept uploaded file objects (Streamlit UploadedFile or plain file paths).
  - Extract raw text from .txt and .pdf files.
  - Clean and chunk the text.
  - Return a list of (chunk_text, metadata) tuples ready for embedding.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Union

from utils import clean_text, chunk_text, source_label

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    text: str
    source: str          # human-readable source label
    filename: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


# ── PDF text extraction ───────────────────────────────────────────────────────

def _extract_pdf_text(data: bytes) -> str:
    """Extract text from PDF bytes using PyMuPDF (fitz) or pdfplumber fallback."""
    # Try PyMuPDF first (faster, better layout)
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=data, filetype="pdf")
        pages = []
        for page in doc:
            pages.append(page.get_text("text"))
        doc.close()
        return "\n\n".join(pages)
    except ImportError:
        pass

    # Fallback: pdfplumber
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = []
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    pages.append(t)
        return "\n\n".join(pages)
    except ImportError:
        pass

    # Last resort: pypdf
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                pages.append(t)
        return "\n\n".join(pages)
    except ImportError:
        raise ImportError(
            "No PDF library found. Install one of: "
            "PyMuPDF (`pip install pymupdf`), "
            "pdfplumber (`pip install pdfplumber`), "
            "or pypdf (`pip install pypdf`)."
        )


# ── Text extraction dispatcher ────────────────────────────────────────────────

def extract_text(filename: str, data: bytes) -> str:
    """Return raw text from file bytes based on extension."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf_text(data)
    elif ext in {".txt", ".md", ".text"}:
        # Try common encodings
        for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
            try:
                return data.decode(enc)
            except (UnicodeDecodeError, ValueError):
                continue
        raise ValueError(f"Cannot decode text file '{filename}' with known encodings.")
    else:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: .txt, .md, .pdf"
        )


# ── Main ingestion function ───────────────────────────────────────────────────

def ingest_files(
    files: List[Union[Tuple[str, bytes], "UploadedFile"]],  # noqa: F821
    chunk_size: int = 400,
    overlap: int = 60,
) -> List[DocumentChunk]:
    """
    Process a list of files and return DocumentChunk objects.

    *files* can be:
      - Streamlit UploadedFile objects  (have .name and .read())
      - Tuples of (filename: str, data: bytes)
    """
    all_chunks: List[DocumentChunk] = []

    for file_obj in files:
        # ── Normalise input ───────────────────────────────────────────────────
        if isinstance(file_obj, tuple):
            filename, data = file_obj
        else:
            # Streamlit UploadedFile
            filename = file_obj.name
            data = file_obj.read()

        logger.info("Ingesting '%s' (%d bytes)", filename, len(data))

        # ── Extract ───────────────────────────────────────────────────────────
        try:
            raw_text = extract_text(filename, data)
        except Exception as exc:
            logger.error("Failed to extract text from '%s': %s", filename, exc)
            raise

        # ── Clean ────────────────────────────────────────────────────────────
        cleaned = clean_text(raw_text)
        if not cleaned:
            logger.warning("'%s' produced no usable text after cleaning.", filename)
            continue

        # ── Chunk ────────────────────────────────────────────────────────────
        chunks = chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)
        logger.info("'%s' → %d chunks", filename, len(chunks))

        for idx, chunk_text_val in enumerate(chunks):
            all_chunks.append(
                DocumentChunk(
                    text=chunk_text_val,
                    source=source_label(filename, idx),
                    filename=filename,
                    chunk_index=idx,
                    metadata={
                        "filename": filename,
                        "chunk_index": idx,
                        "total_chunks": len(chunks),
                        "word_count": len(chunk_text_val.split()),
                    },
                )
            )

    logger.info("Total chunks produced: %d", len(all_chunks))
    return all_chunks


# ── Convenience: ingest from local paths ─────────────────────────────────────

def ingest_from_paths(paths: List[Union[str, Path]], **kwargs) -> List[DocumentChunk]:
    """Ingest files given as filesystem paths (useful for testing)."""
    file_tuples = []
    for p in paths:
        p = Path(p)
        file_tuples.append((p.name, p.read_bytes()))
    return ingest_files(file_tuples, **kwargs)
