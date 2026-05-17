"""
SOP Generation Agent — Streamlit UI
=====================================
Run with:  streamlit run app.py
"""

from __future__ import annotations
from utils import export_sop_to_pdf, count_words
from generator import (
    ollama_is_running,
    list_local_models,
    generate_sop_stream,
    get_retrieved_chunks,
    RECOMMENDED_MODELS,
)
from vectorstore import get_or_create_store, list_collections, VectorStore
from ingest import ingest_files

import logging
import os
import tempfile
import time
from pathlib import Path

import streamlit as st

# ── Configure logging early ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── Local imports ─────────────────────────────────────────────────────────────

# ── Streamlit page config ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="SOP Generation Agent",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Global typography ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Header ── */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        color: white;
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(15,52,96,0.3);
    }
    .main-header h1 { font-size: 2rem; font-weight: 700; margin: 0 0 0.3rem 0; }
    .main-header p  { opacity: 0.85; font-size: 0.95rem; margin: 0; }

    /* ── Status pills ── */
    .status-ok   { background:#d1fae5; color:#065f46; border-radius:999px;
                   padding:0.2rem 0.75rem; font-size:0.8rem; font-weight:600; }
    .status-err  { background:#fee2e2; color:#991b1b; border-radius:999px;
                   padding:0.2rem 0.75rem; font-size:0.8rem; font-weight:600; }

    /* ── Cards ── */
    .card {
        background: var(--background-color, #ffffff);
        border: 1px solid rgba(0,0,0,0.08);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }

    /* ── SOP output area ── */
    .sop-output {
        background: linear-gradient(to bottom, #fafbff, #f5f7ff);
        border: 1px solid #dde3f0;
        border-radius: 12px;
        padding: 2rem;
        line-height: 1.8;
        font-size: 0.97rem;
        white-space: pre-wrap;
    }

    /* ── Chunk cards ── */
    .chunk-card {
        background: #f8fafc;
        border-left: 4px solid #0f3460;
        padding: 0.8rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.75rem;
        font-size: 0.85rem;
    }
    .chunk-meta { color: #64748b; font-size: 0.75rem; margin-bottom: 0.3rem; }

    /* ── Sidebar tweaks ── */
    [data-testid="stSidebar"] { background: #f8fafc; }

    /* ── Buttons ── */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Session-state initialisation ──────────────────────────────────────────────

def _init_state():
    defaults = {
        "generated_sop": "",
        "retrieved_chunks": [],
        "style_name": "default",
        "indexed_files": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_store(style_name: str) -> VectorStore:
    return get_or_create_store(style_name)


def _refresh_store():
    pass


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Settings")

    # ── Ollama status ──
    st.markdown("### 🤖 Ollama")
    if ollama_is_running():
        st.markdown('<span class="status-ok">✓ Running</span>',
                    unsafe_allow_html=True)
        available_models = list_local_models()
        if available_models:
            selected_model = st.selectbox("Model", available_models, index=0)
        else:
            st.warning("No models pulled yet. Pull one below.")
            pull_name = st.text_input("Model to pull", value="llama3")
            if st.button("⬇️ Pull model"):
                with st.spinner(f"Pulling {pull_name} …"):
                    progress = st.empty()
                    for status in __import__("generator").pull_model(pull_name):
                        progress.text(status)
                st.success("Model pulled! Refresh the page.")
            selected_model = pull_name
    else:
        st.markdown(
            '<span class="status-err">✗ Not running</span>', unsafe_allow_html=True
        )
        st.info(
            "Start Ollama with:\n```bash\nollama serve\n```\n"
            "Then pull a model:\n```bash\nollama pull llama3\n```"
        )
        selected_model = "llama3"

    st.markdown("---")

    # ── Writing-style collection ──
    st.markdown("### 🎨 Writing Style")
    st.caption("Each style is a separate vector collection.")
    style_name = st.text_input(
        "Style name",
        value=st.session_state["style_name"],
        placeholder="e.g. storytelling, concise, formal",
    )
    if style_name != st.session_state["style_name"]:
        st.session_state["style_name"] = style_name
        _refresh_store()

    st.markdown("---")

    # ── Generation parameters ──
    st.markdown("### 🎛️ Generation")
    tone = st.selectbox("Tone", ["storytelling", "formal", "concise"], index=0)
    top_k = st.slider("Retrieved chunks (top-k)", 3, 10, 5)
    temperature = st.slider("Temperature", 0.1, 1.0, 0.75, 0.05)

    st.markdown("---")

    # ── Store info ──
    store = _get_store(st.session_state["style_name"])
    st.markdown("### 📊 Index Stats")
    st.metric("Chunks indexed", store.count)
    sources = store.list_sources()
    if sources:
        st.caption("Indexed files:")
        for s in sources:
            st.markdown(f"- `{s}`")
    else:
        st.caption("No files indexed yet.")

    if st.button("🗑️ Clear index", use_container_width=True):
        store.clear()
        st.session_state["indexed_files"] = []
        st.success("Index cleared.")
        st.rerun()


# ── Main layout ───────────────────────────────────────────────────────────────

st.markdown(
    """
    <div class="main-header">
        <h1>📝 SOP Generation Agent</h1>
        <p>Learn writing style from your SOPs → Generate new ones with RAG + local LLM</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_ingest, tab_generate, tab_chunks = st.tabs(
    ["📁 Ingest SOPs", "✍️ Generate SOP", "🔍 View Chunks"]
)


# ════════════════════════════════════════════════════════════════════════════
# Tab 1 — Ingest
# ════════════════════════════════════════════════════════════════════════════

with tab_ingest:
    st.markdown("### Upload your SOP reference documents")
    st.caption(
        "Supported formats: `.txt`, `.pdf` | "
        "Upload multiple files to build a richer style model."
    )

    col_upload, col_info = st.columns([2, 1])

    with col_upload:
        uploaded_files = st.file_uploader(
            "Drop SOP files here",
            type=["txt", "pdf"],
            accept_multiple_files=True,
            help="The more SOPs you upload, the better the style learning.",
        )

        if uploaded_files:
            st.markdown(f"**{len(uploaded_files)} file(s) selected:**")
            for f in uploaded_files:
                sz = len(f.read())
                f.seek(0)
                st.markdown(f"- `{f.name}` — {sz/1024:.1f} KB")

        chunk_size = st.number_input(
            "Chunk size (words)", min_value=100, max_value=800, value=400, step=50
        )
        overlap = st.number_input(
            "Overlap (words)", min_value=0, max_value=200, value=60, step=10
        )

        if st.button("🔄 Index SOPs", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one SOP file first.")
            else:
                progress_bar = st.progress(0, text="Reading files …")
                status_text = st.empty()

                try:
                    # Reset file pointers
                    for f in uploaded_files:
                        f.seek(0)

                    # Ingest
                    status_text.text("📖 Extracting and chunking text …")
                    chunks = ingest_files(
                        uploaded_files,
                        chunk_size=int(chunk_size),
                        overlap=int(overlap),
                    )
                    progress_bar.progress(50, text="Embedding chunks …")

                    # Store
                    status_text.text(f"🧠 Embedding {len(chunks)} chunks …")
                    store = _get_store(st.session_state["style_name"])
                    added = store.add_chunks(chunks)
                    progress_bar.progress(100, text="Done!")

                    st.session_state["indexed_files"] = store.list_sources()
                    st.success(
                        f"✅ Indexed **{added}** chunks from **{len(uploaded_files)}** file(s) "
                        f"into collection **'{st.session_state['style_name']}'**."
                    )
                    time.sleep(0.5)
                    st.rerun()

                except Exception as exc:
                    progress_bar.empty()
                    st.error(f"❌ Ingestion failed: {exc}")
                    logger.exception("Ingestion error")

    with col_info:
        st.markdown(
            """
            <div class="card">
            <b>💡 Tips for best results</b><br><br>
            • Upload 3–10 SOPs for richer style learning<br>
            • Mix SOPs from different fields if writing for multiple programs<br>
            • Create separate <em>style names</em> per writing voice<br>
            • Chunk size 300–500 words works best<br>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="card">
            <b>📂 Recommended file structure</b><br><br>
            <code>my_sop_1.pdf</code> — your existing SOP<br>
            <code>sample_sop.txt</code> — any good SOP<br>
            <br>
            The system learns style, <em>not</em> content.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ════════════════════════════════════════════════════════════════════════════
# Tab 2 — Generate
# ════════════════════════════════════════════════════════════════════════════

with tab_generate:
    st.markdown("### Generate a new SOP")

    store = _get_store(st.session_state["style_name"])

    if store.count == 0:
        st.info(
            "ℹ️ No SOPs indexed yet. Go to **📁 Ingest SOPs** to upload reference documents.\n\n"
            "You can still generate a SOP without references — the LLM will use its own knowledge."
        )

    # ── Request form ──────────────────────────────────────────────────────────
    st.markdown("#### Your SOP request")
    st.caption(
        "Describe the program, university, background, and any specific points you want covered."
    )

    user_prompt = st.text_area(
        "SOP request",
        height=160,
        placeholder=(
            "Examples:\n\n"
            "Write an SOP for Masters in CS at Carnegie Mellon.\n\n"
            "── Use my documents ──\n"
            "[use: x_uni.pdf] Use my X uni story about the rejection and connect it to my academic journey.\n\n"
            "── Scholarship application (2026) ──\n"
            "Write answers for a scholarship application with 4 questions.\n"
            "Each answer must be under 200 words, in full sentences.\n\n"
            "Q1 - Tell us about yourself\n"
            "Q2 - What are your aspirations?\n"
            "Q3 - How will your degree help your goals?\n"
            "Q4 - What will you do after graduation?\n\n"
            "Tone: genuine, passionate, empowering.\n"
        ),
        label_visibility="collapsed",
    )

    col_gen1, col_gen2, col_gen3 = st.columns(3)
    with col_gen1:
        university = st.text_input(
            "🏛️ University (optional)", placeholder="e.g. Stanford")
    with col_gen2:
        program = st.text_input("📚 Program (optional)",
                                placeholder="e.g. MS Computer Science")
    with col_gen3:
        applicant_name = st.text_input(
            "👤 Your name (optional)", placeholder="e.g. Alex Johnson")

    # Enrich prompt with structured fields
    enriched_prompt = user_prompt
    extras = []
    if university:
        extras.append(f"Target university: {university}")
    if program:
        extras.append(f"Target program: {program}")
    if applicant_name:
        extras.append(f"Applicant name: {applicant_name}")
    if extras:
        enriched_prompt = "\n".join(extras) + "\n\n" + user_prompt

    if st.button("✨ Generate SOP", type="primary", use_container_width=True):
        if not enriched_prompt.strip():
            st.warning(
                "Please enter a description of the SOP you want to generate.")
        elif not ollama_is_running():
            st.error(
                "Ollama is not running. Start it with `ollama serve` in your terminal."
            )
        else:
            # Show retrieved context first
            with st.spinner("🔍 Retrieving relevant style examples …"):
                chunks = get_retrieved_chunks(
                    enriched_prompt, store, top_k=top_k)
                st.session_state["retrieved_chunks"] = chunks

            # Stream generation
            st.markdown("#### 📄 Generated SOP")
            st.caption(
                f"Model: `{selected_model}` | Tone: `{tone}` | "
                f"Chunks used: `{len(chunks)}` | Temp: `{temperature}`"
            )

            sop_placeholder = st.empty()
            full_sop = ""

            try:
                with st.spinner("🤖 Generating SOP — this may take 30–90 seconds …"):
                    for token in generate_sop_stream(
                        user_prompt=enriched_prompt,
                        store=store,
                        model=selected_model,
                        top_k=top_k,
                        tone=tone,
                        temperature=temperature,
                    ):
                        token = token.replace("—", ",").replace("–", ",")
                        full_sop += token
                    
                        sop_placeholder.markdown(
                            f'<div class="sop-output">{full_sop}▌</div>',
                            unsafe_allow_html=True,
                        )

                # Final render without cursor
                sop_placeholder.markdown(
                    f'<div class="sop-output">{full_sop}</div>',
                    unsafe_allow_html=True,
                )
                st.session_state["generated_sop"] = full_sop
                st.success(
                    f"✅ SOP generated! Word count: **{count_words(full_sop)}** words."
                )

            except ConnectionError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Generation failed: {exc}")
                logger.exception("Generation error")

    # ── Display stored SOP & export ───────────────────────────────────────────
    if st.session_state["generated_sop"]:
        sop_text = st.session_state["generated_sop"]

        st.markdown("---")
        st.markdown("#### 💾 Export")

        col_copy, col_pdf, col_clear = st.columns(3)

        with col_copy:
            st.download_button(
                "⬇️ Download as .txt",
                data=sop_text,
                file_name="generated_sop.txt",
                mime="text/plain",
                use_container_width=True,
            )

        with col_pdf:
            if st.button("📄 Export as PDF", use_container_width=True):
                try:
                    with tempfile.NamedTemporaryFile(
                        suffix=".pdf", delete=False
                    ) as tmp:
                        pdf_path = tmp.name
                    export_sop_to_pdf(sop_text, output_path=pdf_path)
                    with open(pdf_path, "rb") as f:
                        pdf_bytes = f.read()
                    st.download_button(
                        "⬇️ Download PDF",
                        data=pdf_bytes,
                        file_name="generated_sop.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                except ImportError:
                    st.warning(
                        "Install reportlab for PDF export:\n```\npip install reportlab\n```"
                    )
                except Exception as exc:
                    st.error(f"PDF export failed: {exc}")

        with col_clear:
            if st.button("🗑️ Clear output", use_container_width=True):
                st.session_state["generated_sop"] = ""
                st.session_state["retrieved_chunks"] = []
                st.rerun()

        # Re-display saved SOP
        st.markdown("#### 📄 Last Generated SOP")
        st.markdown(
            f'<div class="sop-output">{sop_text}</div>',
            unsafe_allow_html=True,
        )


# ════════════════════════════════════════════════════════════════════════════
# Tab 3 — Retrieved Chunks Inspector
# ════════════════════════════════════════════════════════════════════════════

with tab_chunks:
    st.markdown("### 🔍 Retrieved Context Inspector")
    st.caption(
        "See exactly which SOP passages were used as style references for the last generation."
    )

    chunks = st.session_state.get("retrieved_chunks", [])

    if not chunks:
        st.info(
            "Generate a SOP first — the retrieved reference chunks will appear here."
        )
    else:
        st.success(
            f"**{len(chunks)}** chunks retrieved for the last generation.")
        for i, chunk in enumerate(chunks, 1):
            dist = chunk.get("distance", 0)
            similarity = max(0.0, 1.0 - dist)  # cosine distance → similarity
            meta = chunk.get("metadata", {})

            with st.expander(
                f"Chunk {i} — `{chunk.get('source', 'unknown')}` "
                f"| similarity: {similarity:.3f}",
                expanded=(i == 1),
            ):
                st.markdown(
                    f'<div class="chunk-meta">'
                    f"📄 File: <b>{meta.get('filename', '?')}</b> | "
                    f"Chunk #{meta.get('chunk_index', '?')} of {meta.get('total_chunks', '?')} | "
                    f"Words: {meta.get('word_count', '?')}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="chunk-card">{chunk["text"]}</div>',
                    unsafe_allow_html=True,
                )

    st.markdown("---")
    st.markdown("### 🔎 Manual Retrieval Test")
    test_query = st.text_input(
        "Test query",
        placeholder="Type anything to see which chunks are retrieved …",
    )
    test_k = st.slider("k", 1, 10, 5, key="test_k")

    if test_query and st.button("Retrieve", key="manual_retrieve"):
        store = _get_store(st.session_state["style_name"])
        if store.count == 0:
            st.warning("No chunks indexed yet.")
        else:
            results = store.retrieve(test_query, top_k=test_k)
            st.success(f"Retrieved {len(results)} chunks.")
            for i, c in enumerate(results, 1):
                sim = max(0.0, 1.0 - c.get("distance", 0))
                with st.expander(f"Result {i} | sim={sim:.3f} | {c.get('source', '?')}"):
                    st.write(c["text"])
