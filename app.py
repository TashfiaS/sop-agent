"""
SOP Generation Agent — Streamlit UI
=====================================
Run with:  python -m streamlit run app.py
"""

from __future__ import annotations

import logging
import re
import os
import tempfile
import time
from pathlib import Path

import streamlit as st

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

from ingest import ingest_files
from vectorstore import get_or_create_store, VectorStore
from generator import (
    ollama_is_running,
    list_local_models,
    generate_sop_stream,
    edit_sop_stream,
    get_retrieved_chunks,
    RECOMMENDED_MODELS,
)
from utils import export_sop_to_pdf, count_words

st.set_page_config(
    page_title="SOP Generation Agent",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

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

    .status-ok  { background:#d1fae5; color:#065f46; border-radius:999px;
                  padding:0.2rem 0.75rem; font-size:0.8rem; font-weight:600; }
    .status-err { background:#fee2e2; color:#991b1b; border-radius:999px;
                  padding:0.2rem 0.75rem; font-size:0.8rem; font-weight:600; }

    .card {
        background: transparent;
        border: 1px solid rgba(128,128,128,0.2);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        color: inherit;
    }
    @media (prefers-color-scheme: light) {
        .card { background:#ffffff; border-color:rgba(0,0,0,0.08);
                box-shadow:0 2px 8px rgba(0,0,0,0.06); }
    }
    @media (prefers-color-scheme: dark) {
        .card { background:rgba(255,255,255,0.05); border-color:rgba(255,255,255,0.1); }
    }

    .sop-output {
        background: transparent;
        border: 1px solid rgba(128,128,128,0.3);
        border-radius: 12px;
        padding: 2rem;
        line-height: 1.8;
        font-size: 0.97rem;
        white-space: pre-wrap;
        color: inherit;
    }
    @media (prefers-color-scheme: light) {
        .sop-output { background:#f8fafc; border-color:#dde3f0; color:#1a1a2e; }
    }
    @media (prefers-color-scheme: dark) {
        .sop-output { background:rgba(255,255,255,0.05);
                      border-color:rgba(255,255,255,0.15); color:#f0f0f0; }
    }

    .chunk-card {
        background: transparent;
        border-left: 4px solid #0f3460;
        padding: 0.8rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.75rem;
        font-size: 0.85rem;
        color: inherit;
    }
    @media (prefers-color-scheme: light) {
        .chunk-card { background:#f8fafc; color:#1a1a2e; }
    }
    @media (prefers-color-scheme: dark) {
        .chunk-card { background:rgba(255,255,255,0.05); color:#f0f0f0; }
    }

    .chunk-meta { color:#64748b; font-size:0.75rem; margin-bottom:0.3rem; }
    [data-testid="stSidebar"] { background:#f8fafc; }
    .stButton > button { border-radius:8px; font-weight:600; transition:all 0.2s; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_state():
    defaults = {
        "generated_sop": "",
        "retrieved_chunks": [],
        "style_name": "default",
        "indexed_files": [],
        "profile_name": "Tashfia Sikder",
        "profile_country": "Bangladesh",
        "profile_undergrad": "BSc in Information and Communication Engineering",
        "profile_degree": "Masters in Management Analytics",
        "profile_university": "University of Toronto (incoming Fall 2026)",
        "profile_work": "Graduate Data Scientist at Pathao",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


def _get_store(style_name: str) -> VectorStore:
    return get_or_create_store(style_name)


def _refresh_store():
    pass


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Settings")

    st.markdown("### 🤖 Ollama")
    if ollama_is_running():
        st.markdown('<span class="status-ok">✓ Running</span>', unsafe_allow_html=True)
        available_models = list_local_models()
        if available_models:
            selected_model = st.selectbox("Model", available_models, index=0)
        else:
            st.warning("No models pulled yet.")
            pull_name = st.text_input("Model to pull", value="llama3")
            if st.button("⬇️ Pull model"):
                with st.spinner(f"Pulling {pull_name} …"):
                    progress = st.empty()
                    for status in __import__("generator").pull_model(pull_name):
                        progress.text(status)
                st.success("Model pulled! Refresh the page.")
            selected_model = pull_name
    else:
        st.markdown('<span class="status-err">✗ Not running</span>', unsafe_allow_html=True)
        st.info("Start Ollama:\n```bash\nbrew services start ollama\n```")
        selected_model = "llama3"

    st.markdown("---")

    st.markdown("### 👤 Your Profile")
    st.caption("Auto-injected into every prompt.")
    with st.expander("Edit profile"):
        p_name       = st.text_input("Full name",            value=st.session_state["profile_name"])
        p_country    = st.text_input("Country",              value=st.session_state["profile_country"])
        p_undergrad  = st.text_input("Undergraduate degree", value=st.session_state["profile_undergrad"])
        p_degree     = st.text_input("Current degree",       value=st.session_state["profile_degree"])
        p_university = st.text_input("University",           value=st.session_state["profile_university"])
        p_work       = st.text_input("Work",                 value=st.session_state["profile_work"])
        if st.button("💾 Save profile", use_container_width=True):
            st.session_state["profile_name"]       = p_name
            st.session_state["profile_country"]    = p_country
            st.session_state["profile_undergrad"]  = p_undergrad
            st.session_state["profile_degree"]     = p_degree
            st.session_state["profile_university"] = p_university
            st.session_state["profile_work"]       = p_work
            st.success("Profile saved!")

    st.markdown("---")

    st.markdown("### 🎨 Writing Style")
    st.caption("Each style name is a separate collection.")
    style_name = st.text_input(
        "Style name",
        value=st.session_state["style_name"],
        placeholder="e.g. default, formal, concise",
    )
    if style_name != st.session_state["style_name"]:
        st.session_state["style_name"] = style_name
        _refresh_store()

    st.markdown("---")

    st.markdown("### 🎛️ Generation")
    tone        = st.selectbox("Tone", ["storytelling", "formal", "concise"], index=0)
    top_k       = st.slider("Retrieved chunks (top-k)", 3, 10, 5)
    temperature = st.slider("Temperature", 0.1, 1.0, 0.75, 0.05)

    st.markdown("---")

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


# ── Main ──────────────────────────────────────────────────────────────────────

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


# ── Tab 1: Ingest ─────────────────────────────────────────────────────────────

with tab_ingest:
    st.markdown("### Upload your SOP reference documents")
    st.caption("Supported: `.txt`, `.pdf` — upload multiple files for richer style learning.")

    col_upload, col_info = st.columns([2, 1])

    with col_upload:
        uploaded_files = st.file_uploader(
            "Drop SOP files here",
            type=["txt", "pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            st.markdown(f"**{len(uploaded_files)} file(s) selected:**")
            for f in uploaded_files:
                sz = len(f.read())
                f.seek(0)
                st.markdown(f"- `{f.name}` — {sz/1024:.1f} KB")

        chunk_size = st.number_input("Chunk size (words)", 100, 800, 400, 50)
        overlap    = st.number_input("Overlap (words)",      0, 200,  60, 10)

        if st.button("🔄 Index SOPs", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one file first.")
            else:
                progress_bar = st.progress(0, text="Reading files …")
                status_text  = st.empty()
                try:
                    for f in uploaded_files:
                        f.seek(0)
                    status_text.text("📖 Extracting and chunking text …")
                    chunks = ingest_files(
                        uploaded_files,
                        chunk_size=int(chunk_size),
                        overlap=int(overlap),
                    )
                    progress_bar.progress(50, text="Embedding chunks …")
                    status_text.text(f"🧠 Embedding {len(chunks)} chunks …")
                    store  = _get_store(st.session_state["style_name"])
                    added  = store.add_chunks(chunks)
                    progress_bar.progress(100, text="Done!")
                    st.session_state["indexed_files"] = store.list_sources()
                    st.success(
                        f"✅ Indexed **{added}** chunks from **{len(uploaded_files)}** "
                        f"file(s) into collection **'{st.session_state['style_name']}'**."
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
            <b>💡 Tips</b><br><br>
            • Upload 3–10 SOPs for rich style learning<br>
            • PDF and TXT both work fine<br>
            • Re-index only when adding new files<br>
            • Your index persists across restarts<br>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="card">
            <b>📌 Target a specific file</b><br><br>
            Add <code>[use: filename.pdf]</code> in your prompt to pull
            style chunks only from that file.<br><br>
            <code>[use: usc.pdf] Use my club rejection story.</code>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ── Tab 2: Generate ───────────────────────────────────────────────────────────

with tab_generate:
    st.markdown("### Generate")

    store = _get_store(st.session_state["style_name"])

    if store.count == 0:
        st.info(
            "No SOPs indexed yet. Go to **📁 Ingest SOPs** first.\n\n"
            "Without indexed SOPs the model will not know your writing style or details."
        )

    st.markdown("#### Your request")
    st.caption(
        "Describe what you need. State word counts directly in your prompt. "
        "Use `[use: filename.pdf]` to pull from a specific file."
    )

    user_prompt = st.text_area(
        "Request",
        height=180,
        placeholder=(
            "Examples:\n\n"
            "Write an SOP for Masters in CS at Carnegie Mellon, 800 words.\n\n"
            "Answer these 4 scholarship questions, each exactly 200 words:\n"
            "Q27 - Tell us about yourself\n"
            "Q28 - What are your aspirations as a woman?\n\n"
            "[use: usc.pdf] Write about the club rejection story, 300 words.\n"
            "Connect it to becoming a data scientist in a male-dominated field."
        ),
        label_visibility="collapsed",
    )

    col_gen1, col_gen2, col_gen3 = st.columns(3)
    with col_gen1:
        university = st.text_input("🏛️ University (optional)", placeholder="e.g. Stanford")
    with col_gen2:
        program = st.text_input("📚 Program (optional)", placeholder="e.g. MS Computer Science")
    with col_gen3:
        applicant_name = st.text_input("👤 Name override (optional)", placeholder="leave blank to use profile")

    if st.button("✨ Generate", type="primary", use_container_width=True):
        if not user_prompt.strip():
            st.warning("Please enter a request first.")
        elif not ollama_is_running():
            st.error("Ollama is not running. Start it with `brew services start ollama`.")
        else:
            # Build profile block
            profile_lines = []
            name_to_use = applicant_name or st.session_state.get("profile_name", "")
            if name_to_use:
                profile_lines.append(f"- Name: {name_to_use}")
            if st.session_state.get("profile_country"):
                profile_lines.append(f"- From: {st.session_state['profile_country']}")
            if st.session_state.get("profile_undergrad"):
                profile_lines.append(f"- Undergraduate degree: {st.session_state['profile_undergrad']}")
            degree_str = st.session_state.get("profile_degree", "")
            uni_str    = university or st.session_state.get("profile_university", "")
            if degree_str and uni_str:
                profile_lines.append(f"- Current degree: {degree_str} at {uni_str}")
            elif degree_str:
                profile_lines.append(f"- Current degree: {degree_str}")
            if program:
                profile_lines.append(f"- Target program: {program}")
            if st.session_state.get("profile_work"):
                profile_lines.append(f"- Work: {st.session_state['profile_work']}")

            if profile_lines:
                profile_block   = (
                    "APPLICANT PROFILE (use these exact details, never use placeholders):\n"
                    + "\n".join(profile_lines)
                )
                enriched_prompt = profile_block + "\n\n" + user_prompt
            else:
                enriched_prompt = user_prompt

            # Retrieve
            with st.spinner("🔍 Retrieving style examples …"):
                chunks = get_retrieved_chunks(enriched_prompt, store, top_k=top_k)
                st.session_state["retrieved_chunks"] = chunks

            # Stream
            st.markdown("#### 📄 Generated output")
            st.caption(
                f"Model: `{selected_model}` | Tone: `{tone}` | "
                f"Chunks used: `{len(chunks)}` | Temp: `{temperature}`"
            )

            sop_placeholder = st.empty()
            full_sop = ""

            try:
                with st.spinner("🤖 Generating — this may take 30–90 seconds …"):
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

                # Strip fake word counts
                cleaned_sop = re.sub(
                    r'\(word count:?\s*\d+\)', '', full_sop, flags=re.IGNORECASE
                ).strip()

                sop_placeholder.markdown(
                    f'<div class="sop-output">{cleaned_sop}</div>',
                    unsafe_allow_html=True,
                )
                st.session_state["generated_sop"] = cleaned_sop

                # Real word count
                total_words = count_words(cleaned_sop)
                st.success(f"✅ Done! Total word count: **{total_words}** words.")

                q_sections = re.findall(
                    r'(Q\d+[^:\n]*:?[^\n]*\n.*?)(?=Q\d+|$)',
                    cleaned_sop,
                    flags=re.DOTALL | re.IGNORECASE,
                )
                if q_sections:
                    st.markdown("**Actual word count per answer:**")
                    cols = st.columns(len(q_sections))
                    for i, section in enumerate(q_sections):
                        wc    = count_words(section.strip())
                        label = section.strip().split('\n')[0][:25]
                        with cols[i]:
                            st.info(f"{label}\n\n**{wc} words**")

            except ConnectionError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Generation failed: {exc}")
                logger.exception("Generation error")

    # Edit mode
    if st.session_state["generated_sop"]:
        st.markdown("---")
        st.markdown("#### ✏️ Edit the output")
        st.caption("Describe only what you want changed. Everything else stays the same.")

        user_feedback = st.text_area(
            "What should be changed?",
            height=100,
            placeholder=(
                "Examples:\n"
                "• Make Q2 more personal and less generic\n"
                "• Q27 is only 120 words, expand it to 200 words\n"
                "• Remove the mention of XGBoost, replace with my NLP project\n"
                "• The conclusion feels weak, make it more confident"
            ),
            key="edit_feedback",
        )

        if st.button("✏️ Apply edits", type="secondary", use_container_width=True):
            if not user_feedback.strip():
                st.warning("Describe what you want changed.")
            elif not ollama_is_running():
                st.error("Ollama is not running.")
            else:
                edit_placeholder = st.empty()
                edited_sop = ""
                try:
                    with st.spinner("Applying edits …"):
                        for token in edit_sop_stream(
                            previous_output=st.session_state["generated_sop"],
                            user_feedback=user_feedback,
                            model=selected_model,
                            temperature=0.5,
                        ):
                            edited_sop += token
                            edit_placeholder.markdown(
                                f'<div class="sop-output">{edited_sop}▌</div>',
                                unsafe_allow_html=True,
                            )

                    edited_sop = re.sub(
                        r'\(word count:?\s*\d+\)', '', edited_sop, flags=re.IGNORECASE
                    ).strip()

                    edit_placeholder.markdown(
                        f'<div class="sop-output">{edited_sop}</div>',
                        unsafe_allow_html=True,
                    )
                    st.session_state["generated_sop"] = edited_sop

                    total_words = count_words(edited_sop)
                    st.success(f"Edits applied. Total word count: **{total_words}** words.")

                    q_sections = re.findall(
                        r'(Q\d+[^:\n]*:?[^\n]*\n.*?)(?=Q\d+|$)',
                        edited_sop,
                        flags=re.DOTALL | re.IGNORECASE,
                    )
                    if q_sections:
                        st.markdown("**Actual word count per answer:**")
                        cols = st.columns(len(q_sections))
                        for i, section in enumerate(q_sections):
                            wc    = count_words(section.strip())
                            label = section.strip().split('\n')[0][:25]
                            with cols[i]:
                                st.info(f"{label}\n\n**{wc} words**")

                except Exception as exc:
                    st.error(f"Edit failed: {exc}")

        # Export
        st.markdown("---")
        st.markdown("#### 💾 Export")
        sop_text = st.session_state["generated_sop"]

        col_txt, col_pdf, col_clear = st.columns(3)

        with col_txt:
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
                    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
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
                    st.warning("Run `pip install reportlab` to enable PDF export.")
                except Exception as exc:
                    st.error(f"PDF export failed: {exc}")

        with col_clear:
            if st.button("🗑️ Clear output", use_container_width=True):
                st.session_state["generated_sop"] = ""
                st.session_state["retrieved_chunks"] = []
                st.rerun()

        st.markdown("#### 📄 Current output")
        st.markdown(
            f'<div class="sop-output">{sop_text}</div>',
            unsafe_allow_html=True,
        )


# ── Tab 3: Chunks ─────────────────────────────────────────────────────────────

with tab_chunks:
    st.markdown("### 🔍 Retrieved Context Inspector")
    st.caption("Passages from your SOPs used as style reference for the last generation.")

    chunks = st.session_state.get("retrieved_chunks", [])

    if not chunks:
        st.info("Generate something first — retrieved chunks will appear here.")
    else:
        st.success(f"**{len(chunks)}** chunks used in the last generation.")
        for i, chunk in enumerate(chunks, 1):
            dist       = chunk.get("distance", 0)
            similarity = max(0.0, 1.0 - dist)
            meta       = chunk.get("metadata", {})
            with st.expander(
                f"Chunk {i} — `{chunk.get('source', 'unknown')}` | similarity: {similarity:.3f}",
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
    st.markdown("### 🔎 Manual retrieval test")
    test_query = st.text_input("Query", placeholder="Type anything to test retrieval …")
    test_k     = st.slider("k", 1, 10, 5, key="test_k")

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