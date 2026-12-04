"""
app.py
======
Streamlit UI for the Zero-Hallucination Webpage & Doc Q&A App.

Architecture:
    * BM25 retrieval decides whether a question is answerable at all.
    * Only when BM25 confidence passes does Gemini generate a grounded answer.
    * If BM25 refuses, Gemini is NEVER called — the zero-hallucination
      guardrail is architectural, not a prompt instruction.

Developer-mode checkbox exposes the guardrail thresholds for calibration
and demo purposes. Normal users see locked-in defaults.

Run:
    streamlit run app.py
"""
from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from ingestion import ingest_file, extract_from_url
from retrieval import (
    BM25Index,
    build_chunks,
    retrieve,
    generate_with_gemini,
)

# Load .env once at startup
load_dotenv()

st.set_page_config(
    page_title="Zero-Hallucination Q&A",
    page_icon="🔍",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Locked-in guardrail defaults (calibrated against test_data/test_matrix.md)
# ---------------------------------------------------------------------------
DEFAULT_HIGH_TH = 1.0
DEFAULT_LOW_TH = 0.15
DEFAULT_COVERAGE = 0.6


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "index" not in st.session_state:
    st.session_state.index = None
if "source_label" not in st.session_state:
    st.session_state.source_label = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0


def _load_source(units, label: str) -> None:
    chunks = build_chunks(units)
    if not chunks:
        st.error("The source contained no usable text after chunking.")
        return
    st.session_state.index = BM25Index(chunks)
    st.session_state.source_label = label
    st.session_state.chunk_count = len(chunks)
    st.session_state.messages = []


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🔍 Zero-Hallucination Q&A")
    st.caption(
        "Ask questions about a webpage or document. Answers are grounded in "
        "your source, and the app declines to guess when the answer isn't there."
    )

    # API status indicator
    if os.getenv("GEMINI_API_KEY"):
        st.success("Gemini API key detected.", icon="✅")
    else:
        st.error(
            "GEMINI_API_KEY not set. Add it to .env before asking questions.",
            icon="⚠️",
        )

    st.subheader("Add a source")
    url_tab, file_tab = st.tabs(["🌐 Web page", "📄 Document"])

    with url_tab:
        url_input = st.text_input(
            "Public webpage URL",
            placeholder="https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
            help="The page must be publicly accessible.",
        )
        load_url_btn = st.button(
            "Fetch & load URL", type="primary", use_container_width=True
        )

    with file_tab:
        uploaded = st.file_uploader("Upload a .txt or .pdf file", type=["txt", "pdf"])
        load_file_btn = st.button(
            "Load uploaded file", type="primary", use_container_width=True
        )

    st.divider()

    st.subheader("Current source")
    if st.session_state.index is not None:
        st.success(
            f"**{st.session_state.source_label}**\n\n"
            f"{st.session_state.chunk_count} chunks indexed",
            icon="📚",
        )
    else:
        st.info("No source loaded yet.", icon="ℹ️")

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # ---------------------------------------------------------------
    # Guardrail thresholds — hidden behind Developer mode by default.
    # A real user should NOT be able to weaken the refusal rules.
    # ---------------------------------------------------------------
    with st.expander("⚙️ Advanced settings"):
        dev_mode = st.checkbox(
            "Developer mode — expose threshold tuning",
            value=False,
            help="Only used when calibrating retrieval on a new corpus.",
        )

        if dev_mode:
            high_th = st.slider(
                "Retrieval confidence required before asking Gemini",
                min_value=0.5,
                max_value=5.0,
                value=DEFAULT_HIGH_TH,
                step=0.1,
                help="Below this BM25 score, the app refuses without calling Gemini.",
            )
            low_th = st.slider(
                "Low-confidence BM25 threshold",
                min_value=0.0,
                max_value=1.0,
                value=DEFAULT_LOW_TH,
                step=0.05,
                help="Below this score, refuse immediately.",
            )
            coverage = st.slider(
                "Min query-term coverage (mid band)",
                min_value=0.0,
                max_value=1.0,
                value=DEFAULT_COVERAGE,
                step=0.1,
                help="Fraction of question content-words that must appear in the chunk.",
            )
            st.caption(
                f"Active: high={high_th:.2f} · low={low_th:.2f} · coverage={coverage:.0%}"
            )
        else:
            # Locked-in defaults — calibrated on the test matrix.
            high_th = DEFAULT_HIGH_TH
            low_th = DEFAULT_LOW_TH
            coverage = DEFAULT_COVERAGE


# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------
st.header("Ask a question")
st.caption("Get answers drawn from your own source, with the supporting text to check.")


# ---------------------------------------------------------------------------
# Load actions
# ---------------------------------------------------------------------------
if load_url_btn:
    with st.spinner("Fetching and extracting page…"):
        result = extract_from_url(url_input)
    if result.ok:
        _load_source(result.units, result.units[0].source)
        st.success("URL loaded and indexed.", icon="✅")
    else:
        st.error(result.error)

if load_file_btn:
    if uploaded is None:
        st.sidebar.error("Upload a .txt or .pdf file first.")
    else:
        with st.spinner("Extracting document text…"):
            result = ingest_file(uploaded.read(), uploaded.name)
        if result.ok:
            _load_source(result.units, uploaded.name)
            st.success("Document loaded and indexed.", icon="✅")
        else:
            st.error(result.error)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if st.session_state.index is None:
    with st.container(border=True):
        st.subheader("👋 Get started")
        st.markdown(
            "1. **Add a source** in the sidebar: a public web page, "
            "or a .txt / .pdf file.\n"
            "2. **Load it** using the button below your input.\n"
            "3. **Ask a question** in the chat box that appears."
        )
    st.stop()

st.info(f"Answering from: **{st.session_state.source_label}**", icon="📌")

# Replay chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("snippet"):
            with st.expander("📄 Show exact source snippet"):
                st.code(msg["snippet"], language="text")
                loc = msg.get("source") or ""
                if msg.get("page"):
                    loc = f"{loc} — page {msg['page']}"
                st.caption(f"Source: {loc}")
        if msg.get("debug"):
            with st.expander("🔎 Why did the system decide this?"):
                st.text(msg["debug"])

# New question
prompt = st.chat_input("Ask a question about the loaded source…")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # -----------------------------------------------------------------------
    # Step 1 — BM25 guardrail decides whether Gemini is even allowed to run.
    # -----------------------------------------------------------------------
    result = retrieve(
        st.session_state.index,
        prompt,
        high_threshold=high_th,
        low_threshold=low_th,
        min_term_coverage=coverage,
    )

    debug_lines = [
        f"BM25 reason: {result.threshold_reason}",
        f"Top BM25 score: {result.score:.3f}",
        f"Active thresholds: high={high_th:.2f} · low={low_th:.2f} · "
        f"coverage={coverage:.0%}",
    ]
    if result.top_chunks:
        debug_lines.append("Top candidates:")
        for ch, sc in result.top_chunks:
            loc = ch.source if not ch.page else f"{ch.source} p.{ch.page}"
            preview = ch.text[:140].replace("\n", " ")
            debug_lines.append(f"  [{sc:.3f}] {loc}: {preview}…")
    debug_text = "\n".join(debug_lines)

    with st.chat_message("assistant"):
        # -------------------------------------------------------------------
        # Case A — guardrail fired: refuse, do NOT call Gemini.
        # -------------------------------------------------------------------
        if not result.found:
            st.warning("Not found in the provided source.", icon="🚫")
            st.caption("Try rephrasing with terms that appear in your source.")
            with st.expander("🔎 Why did the system refuse?"):
                st.text(debug_text)
            st.session_state.messages.append({
                "role": "assistant",
                "content": "**Not found in the provided source.**",
                "debug": debug_text,
            })

        # -------------------------------------------------------------------
        # Case B — retrieval passed: let Gemini generate a grounded answer.
        # -------------------------------------------------------------------
        else:
            with st.spinner("Gemini is reading the retrieved context…"):
                try:
                    gemini = generate_with_gemini(
                        query=prompt,
                        context_chunks=[ch for ch, _ in result.top_chunks],
                    )
                    answer_md = (
                        f"**Answer (Gemini, grounded in the source):**\n\n"
                        f"{gemini.text}"
                    )
                except Exception as exc:
                    st.error(f"Gemini call failed: {exc}", icon="⚠️")
                    answer_md = None

            if answer_md:
                st.markdown(answer_md)

                # If Gemini itself said "Not found", surface that honestly.
                if gemini.text.lower().startswith("not found"):
                    st.warning(
                        "Gemini also determined the answer is not present "
                        "in the retrieved context.",
                        icon="🚫",
                    )
                else:
                    with st.expander("📄 Show exact source snippet(s)"):
                        for ch, sc in result.top_chunks:
                            loc = ch.source or ""
                            if ch.page:
                                loc = f"{loc} — page {ch.page}"
                            st.code(ch.text, language="text")
                            st.caption(f"Source: {loc} | BM25 score: {sc:.3f}")

                with st.expander("🔎 Why did the system decide this?"):
                    st.text(debug_text)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer_md,
                    "snippet": result.snippet,
                    "source": result.source,
                    "page": result.page,
                    "debug": debug_text,
                })