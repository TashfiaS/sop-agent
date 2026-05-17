"""
Utility helpers: text cleaning, token-aware chunking, PDF export, and misc.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import List


# ── Text cleaning ─────────────────────────────────────────────────────────────

def clean_text(raw: str) -> str:
    """Normalise unicode, remove junk characters, collapse whitespace."""
    # Normalise unicode (é → é, etc.)
    text = unicodedata.normalize("NFKC", raw)
    # Remove null bytes and control characters (keep \n and \t)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse runs of spaces / tabs to single space
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse more than 2 consecutive newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── Token-aware chunking ──────────────────────────────────────────────────────

def _word_count(text: str) -> int:
    return len(text.split())


def chunk_text(
    text: str,
    chunk_size: int = 400,
    overlap: int = 60,
) -> List[str]:
    """
    Split *text* into overlapping chunks of approximately *chunk_size* words.

    Strategy:
      1. Split on paragraph boundaries first.
      2. If a paragraph is longer than chunk_size, split it on sentences.
      3. Accumulate paragraphs/sentences into a window; when the window exceeds
         chunk_size, flush it and start the next chunk with the last *overlap*
         words carried over.
    """
    if not text.strip():
        return []

    # Split into paragraphs
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    # Further split large paragraphs on sentence boundaries
    segments: List[str] = []
    for para in paragraphs:
        if _word_count(para) <= chunk_size:
            segments.append(para)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            segments.extend(s.strip() for s in sentences if s.strip())

    chunks: List[str] = []
    current_words: List[str] = []

    for segment in segments:
        seg_words = segment.split()
        if _word_count(" ".join(current_words)) + len(seg_words) > chunk_size and current_words:
            chunks.append(" ".join(current_words))
            # keep tail for overlap
            current_words = current_words[-overlap:] if overlap else []
        current_words.extend(seg_words)

    if current_words:
        chunks.append(" ".join(current_words))

    # Filter out tiny chunks (< 20 words) — usually headers / noise
    chunks = [c for c in chunks if _word_count(c) >= 20]
    return chunks


# ── Source label ─────────────────────────────────────────────────────────────

def source_label(filename: str, chunk_index: int) -> str:
    stem = Path(filename).stem[:40]          # truncate long filenames
    return f"{stem}_chunk{chunk_index:03d}"


# ── PDF export ────────────────────────────────────────────────────────────────

def export_sop_to_pdf(sop_text: str, output_path: str = "generated_sop.pdf") -> str:
    """
    Convert *sop_text* (Markdown-ish) to a PDF using reportlab.
    Returns the path to the written PDF.
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            HRFlowable,
        )
        from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
    except ImportError:
        raise ImportError(
            "reportlab is required for PDF export. "
            "Install it with: pip install reportlab"
        )

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=2.5 * cm,
        leftMargin=2.5 * cm,
        topMargin=2.5 * cm,
        bottomMargin=2.5 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SOPTitle",
        parent=styles["Heading1"],
        fontSize=16,
        spaceAfter=6,
        textColor=colors.HexColor("#1a1a2e"),
        fontName="Helvetica-Bold",
    )
    heading_style = ParagraphStyle(
        "SOPHeading",
        parent=styles["Heading2"],
        fontSize=12,
        spaceBefore=14,
        spaceAfter=4,
        textColor=colors.HexColor("#16213e"),
        fontName="Helvetica-Bold",
    )
    body_style = ParagraphStyle(
        "SOPBody",
        parent=styles["BodyText"],
        fontSize=11,
        leading=18,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
        fontName="Helvetica",
    )

    story = []
    story.append(Paragraph("Statement of Purpose", title_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cccccc")))
    story.append(Spacer(1, 0.4 * cm))

    # Parse the markdown-ish text
    lines = sop_text.split("\n")
    for line in lines:
        line = line.strip()
        if not line:
            story.append(Spacer(1, 0.2 * cm))
            continue

        # Detect bold headers like **Introduction**
        if re.match(r"^\*\*(.+?)\*\*\s*$", line):
            header_text = re.sub(r"^\*\*(.+?)\*\*\s*$", r"\1", line)
            story.append(Paragraph(header_text, heading_style))
        else:
            # Strip remaining markdown bold/italic for body paragraphs
            clean = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
            clean = re.sub(r"\*(.+?)\*", r"\1", clean)
            story.append(Paragraph(clean, body_style))

    doc.build(story)
    return output_path


# ── Misc helpers ──────────────────────────────────────────────────────────────

def truncate_display(text: str, max_chars: int = 300) -> str:
    """Return a truncated preview string for display purposes."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " …"


def count_words(text: str) -> int:
    return len(text.split())
