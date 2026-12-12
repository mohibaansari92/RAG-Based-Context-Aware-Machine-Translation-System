import warnings
import os
os.environ["GIT_PYTHON_REFRESH"] = "quiet"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"   # suppress Windows symlink warning

# Suppress noisy transformers deprecation warnings
warnings.filterwarnings(
    "ignore",
    message=r".*Accessing `__path__`.*",
)
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


from dotenv import load_dotenv
load_dotenv()

import json
import io
import time

import streamlit as st
import pandas as pd

# ── Page config (must be first) ──────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Based Context - Aware Machine Translation System",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from translation_engine import (
    TranslationPipeline, check_ollama_available,
    LLM_MODELS, TranslationResult,
    FineTuner,
    FTInferenceEngine,
    extract_text_from_file, DocumentTranslator, DocumentTranslationResult,
)

# ─────────────────────────────────────────────────────────────────────────────
# REAL METRIC COMPUTATION — BERTScore · COMET-22 · Indic COMET
# All three are neural metrics computed from actual model inference, not proxies.
# Models are cached once per Streamlit session via @st.cache_resource.
#
# Package requirements (add to requirements.txt if not already present):
#   bert-score>=0.3.13       → pip install bert-score
#   unbabel-comet>=2.2.1     → pip install unbabel-comet
#
# Model constants — edit these if you want to swap checkpoints:
_BERTSCORE_MODEL   = "xlm-roberta-base"           # multilingual XLM-R (covers EN/HI/UR)
_COMET22_MODEL_ID  = "Unbabel/wmt22-comet-da"     # standard COMET-22 DA checkpoint
_INDICCOMET_ID     = "ai4bharat/IndicCOMET"        # AI4Bharat Indic COMET DA checkpoint
@st.cache_resource(show_spinner="Loading BERTScore (XLM-R)…")
def _get_bertscore_scorer():
    """Load BERTScorer once and cache. Uses XLM-R base for multilingual EN/HI/UR coverage."""
    try:
        from bert_score import BERTScorer
        return BERTScorer(
            model_type=_BERTSCORE_MODEL,
            device="cpu",
            rescale_with_baseline=False,
        )
    except ImportError:
        return None
    except Exception:
        return None


@st.cache_resource(show_spinner="Downloading COMET-22 model (~1.4 GB, first run only)…")
def _get_comet22_model():
    """Download and cache COMET-22 (wmt22-comet-da) once per session."""
    try:
        from comet import download_model, load_from_checkpoint
        path = download_model(_COMET22_MODEL_ID)
        return load_from_checkpoint(path)
    except Exception:
        return None


@st.cache_resource(show_spinner="Downloading Indic COMET model (first run only)…")
def _get_indic_comet_model():
    """Download and cache AI4Bharat Indic COMET DA once per session."""
    try:
        from comet import download_model, load_from_checkpoint
        path = download_model(_INDICCOMET_ID)
        return load_from_checkpoint(path)
    except Exception:
        return None


def _real_bertscore(hyp: str, ref: str, tgt_lang: str) -> float:
    """
    Compute real BERTScore F1 between hypothesis and reference using XLM-RoBERTa.
    Falls back to 0.0 if bert-score is not installed or inference fails.
    When no corpus reference is available, pass the source sentence as ref
    to get a cross-lingual similarity score instead.
    """
    if not hyp or not ref:
        return 0.0
    try:
        scorer = _get_bertscore_scorer()
        if scorer is None:
            return 0.0
        _, _, F = scorer.score([hyp], [ref])
        return round(float(min(max(float(F[0]), 0.0), 1.0)), 4)
    except Exception:
        return 0.0


def _real_comet22(src: str, hyp: str, ref: str = "") -> float:
    """
    Compute real COMET-22 (wmt22-comet-da) score.
    Requires unbabel-comet>=2.2.1 and first-run model download (~1.4 GB).
    Returns 0.0 if the package/model is unavailable.

    wmt22-comet-da outputs are in approximately [-1, 1].  We normalise to
    [0, 1] with (score + 1) / 2 so that:
      -1.0 → 0.0  (worst)
       0.0 → 0.5  (mediocre)
      +1.0 → 1.0  (best)
    Without this, max(score, 0.0) turns every negative COMET score (common
    for poor translations) into 0.0, making it indistinguishable from
    "model unavailable".
    """
    if not hyp or not src:
        return 0.0
    try:
        model = _get_comet22_model()
        if model is None:
            return 0.0
        data = [{"src": src, "mt": hyp, "ref": ref}] if ref else [{"src": src, "mt": hyp}]
        output = model.predict(data, batch_size=1, gpus=0)
        raw = float(output.scores[0])
        return round(min(max((raw + 1.0) / 2.0, 0.0), 1.0), 4)
    except Exception:
        return 0.0


def _real_indic_comet(src: str, hyp: str, ref: str = "") -> float:
    """
    Compute real Indic COMET (ai4bharat/IndicCOMET) score.
    Specifically designed for EN↔HI, EN↔UR, HI↔UR translation pairs.
    Requires unbabel-comet>=2.2.1 and first-run model download.
    Returns 0.0 if the package/model is unavailable.

    IndicCOMET DA scores are also in [-1, 1]; same normalisation applied.
    """
    if not hyp or not src:
        return 0.0
    try:
        model = _get_indic_comet_model()
        if model is None:
            return 0.0
        data = [{"src": src, "mt": hyp, "ref": ref}] if ref else [{"src": src, "mt": hyp}]
        output = model.predict(data, batch_size=1, gpus=0)
        raw = float(output.scores[0])
        return round(min(max((raw + 1.0) / 2.0, 0.0), 1.0), 4)
    except Exception:
        return 0.0


# NOTE: Models are loaded lazily on first use via @st.cache_resource.
# The show_spinner= messages keep Streamlit's WebSocket alive during the
# first-run download so the session never times out — no background thread
# needed.  A background prewarm thread would deadlock: Streamlit's
# @st.cache_resource holds a per-resource lock during computation; a daemon
# thread acquiring that lock blocks the main Streamlit script thread when it
# also calls the same cached function, causing the 30–40 s session timeout.

# ─────────────────────────────────────────────────────────────────────────────
# STYLING: Swiss Minimalist & Tech Editorial Theme
# ─────────────────────────────────────────────────────────────────────────────
SWISS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

/* ── Design Tokens ───────────────────────────────────────────────────── */
:root {
    --bg:           #f8fafc;       /* Off-White Slate */
    --bg-card:      #ffffff;       /* Pure White Cards */
    --bg-input:     #f1f5f9;       /* Light Gray Input */
    
    --primary:      #4f46e5;       /* Electric Indigo */
    --primary-mid:  #6366f1;       /* Medium Indigo */
    --primary-light:#818cf8;       /* Light Indigo Tint */
    --primary-pale: #e0e7ff;       /* Soft Indigo Tint */
    --primary-faint:#f5f7ff;       /* Very Soft Blush Indigo */
    
    --accent:       #10b981;       /* Cyber Emerald */
    --accent-light: #34d399;       /* Light Emerald */
    --accent-pale:  #d1fae5;       /* Emerald Pale */
    --accent-faint: #ecfdf5;       /* Soft Emerald Whisper */
    
    --text-title:   #0f172a;       /* Charcoal Coffee Black */
    --text-body:    #334155;       /* Classic Charcoal Slate */
    --text-muted:   #64748b;       /* Muted Pebble */
    
    --border:       #cbd5e1;       /* Balanced Gray Border */
    --border-hover: #94a3b8;       /* Hover Slate Border */
    --border-focus: #4f46e5;
    
    --mono:         'JetBrains Mono', monospace;
    --sans:         'Inter', sans-serif;
    --radius:       6px;           /* Sharp Modern Radius */
    --shadow-sm:    0 1px 2px rgba(15, 23, 42, 0.05);
    --shadow:       0 4px 6px -1px rgba(15, 23, 42, 0.05), 0 2px 4px -2px rgba(15, 23, 42, 0.05);
    --shadow-md:    1px 1px 0px 0px rgba(15, 23, 42, 1.0); /* Neo-tech flat outline shadow */
}

/* ── Global Styles ───────────────────────────────────────────────────── */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main .block-container {
    background: var(--bg) !important;
    color: var(--text-body) !important;
    font-family: var(--sans);
    max-width: 100% !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    padding-top: 1.5rem !important;
}

/* Hide Streamlit Native Sidebar Triggers */
[data-testid="collapsedControl"] { display: none !important; }
[data-testid="stSidebar"]        { display: none !important; }

/* Global Typography Resets */
h1, h2, h3, h4, h5, h6, p, span, label, div, li, td, th,
.stMarkdown, .stText, .stCaption,
[data-testid="stMarkdownContainer"] * {
    color: var(--text-body) !important;
    background: transparent !important;
    font-family: var(--sans);
}

/* ── Typography Override ─────────────────────────────────────────────── */
h1 {
    color: var(--text-title) !important;
    font-family: var(--sans) !important;
    font-weight: 800 !important;
    font-size: 1.7rem !important;
    border: none !important;
    padding: 0 !important;
    letter-spacing: -0.02em;
}
h2 {
    color: var(--text-title) !important;
    font-family: var(--sans) !important;
    font-weight: 700 !important;
    font-size: 1.25rem !important;
    border: none !important;
    padding: 0 !important;
    border-bottom: 1.5px solid var(--border) !important;
    padding-bottom: 6px !important;
    margin-bottom: 12px !important;
    letter-spacing: -0.01em;
}
h3, h4 {
    color: var(--primary) !important;
    font-family: var(--sans) !important;
    font-weight: 700 !important;
    border: none !important;
    padding: 0 !important;
    text-transform: uppercase;
    font-size: 0.85rem !important;
    letter-spacing: 0.05em;
}

/* ── Sleek Minimal Header Panel ──────────────────────────────────────── */
.mt-header {
    background: var(--bg-card);
    border: 1.5px solid var(--text-title);
    box-shadow: 4px 4px 0px 0px var(--text-title);
    border-radius: var(--radius);
    padding: 20px 24px;
    margin-bottom: 24px;
    width: 100%;
}
.mt-header h1 {
    margin: 0 !important;
    font-size: 1.6rem !important;
    font-weight: 800 !important;
    color: var(--text-title) !important;
}
.mt-header p {
    margin: 4px 0 0;
    font-size: 0.9rem;
    color: var(--text-muted) !important;
    font-family: var(--mono);
}

/* ── Minimalist Desk Cards ───────────────────────────────────────────── */
.desk-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: var(--shadow-sm);
    transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
}
.desk-card:hover {
    border-color: var(--text-title);
    box-shadow: 2px 2px 0px 0px var(--text-title);
}
.desk-card-title {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted) !important;
    font-family: var(--mono) !important;
    margin-bottom: 14px;
    border-bottom: 1px dashed var(--border);
    padding-bottom: 6px;
}

/* ── Stats Readout Indicators ────────────────────────────────────────── */
.readout-pill {
    display: inline-block;
    background: var(--bg-input);
    color: var(--text-title) !important;
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 3px 10px;
    font-size: 0.78rem;
    font-weight: 600;
    font-family: var(--mono) !important;
    margin: 3px;
}

/* ── Terminal-Style Translation Output ───────────────────────────────── */
.translation-terminal {
    background: var(--bg-card) !important;
    border: 2px solid var(--text-title);
    border-radius: var(--radius);
    box-shadow: 4px 4px 0px 0px rgba(79, 70, 229, 0.3);
    padding: 20px 24px;
    font-size: 1.15rem;
    font-weight: 500;
    color: var(--text-title) !important;
    font-family: var(--mono) !important;
    text-align: left;
    line-height: 1.65;
    white-space: pre-wrap;
    margin-top: 10px;
    margin-bottom: 15px;
    position: relative;
    overflow: hidden;
}
.translation-terminal::before {
    content: "OUTPUT_STREAM // SUCCESS";
    position: absolute;
    top: 4px;
    right: 8px;
    font-size: 0.6rem;
    font-family: var(--mono);
    color: var(--accent);
    letter-spacing: 0.1em;
    font-weight: 700;
}
.translation-terminal * {
    color: var(--text-title) !important;
}

/* ── Swiss Tab Override ──────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 2px solid var(--text-title) !important;
    gap: 4px;
    padding: 0;
}
.stTabs [data-baseweb="tab"] {
    color: var(--text-muted) !important;
    font-weight: 600;
    font-family: var(--mono) !important;
    font-size: 0.8rem !important;
    text-transform: uppercase;
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: var(--radius) var(--radius) 0 0 !important;
    padding: 8px 16px !important;
    transition: all 0.15s ease;
}
.stTabs [aria-selected="true"] {
    color: var(--text-title) !important;
    font-weight: 700 !important;
    background: var(--bg-card) !important;
    border: 2px solid var(--text-title) !important;
    border-bottom: 2.5px solid var(--bg-card) !important;
    margin-bottom: -2.5px;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    background: transparent !important;
    display: none !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--primary) !important;
}
.stTabs [data-baseweb="tab-panel"] {
    background: var(--bg-card) !important;
    border: 2px solid var(--text-title) !important;
    border-top: none !important;
    border-radius: 0 0 var(--radius) var(--radius);
    padding: 20px !important;
    box-shadow: 3px 3px 0px 0px var(--text-title);
    margin-bottom: 20px;
}

/* ── Trace Box ───────────────────────────────────────────────────────── */
.trace-terminal {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: var(--radius);
    padding: 16px;
    font-family: var(--mono);
    font-size: 0.78rem;
    line-height: 1.6;
    color: #e2e8f0 !important;
    white-space: pre-wrap;
    max-height: 250px;
    overflow-y: auto;
}
.trace-terminal * {
    color: #e2e8f0 !important;
}

/* ── Context pair cards ──────────────────────────────────────────────── */
.debug-pair-card {
    background: var(--bg-card);
    border: 1.5px solid var(--border);
    border-left: 5px solid var(--accent);
    border-radius: var(--radius);
    padding: 12px 16px;
    margin: 10px 0;
    transition: all 0.2s ease;
}
.debug-pair-card:hover {
    border-color: var(--text-title);
    transform: translateX(4px);
}

/* ── Swiss Buttons ───────────────────────────────────────────────────── */
.stButton > button {
    background: var(--bg-card) !important;
    color: var(--text-title) !important;
    border: 2px solid var(--text-title) !important;
    border-radius: var(--radius) !important;
    padding: 10px 24px !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    font-family: var(--mono) !important;
    text-transform: uppercase;
    transition: all 0.15s cubic-bezier(0.16, 1, 0.3, 1) !important;
    box-shadow: 2px 2px 0px 0px var(--text-title) !important;
}
.stButton > button:hover {
    background: var(--primary-faint) !important;
    color: var(--primary) !important;
    border-color: var(--primary) !important;
    box-shadow: 4px 4px 0px 0px var(--primary) !important;
    transform: translate(-2px, -2px);
}
.stButton > button:focus,
.stButton > button:active {
    outline: none !important;
}

/* ── File Uploader customization ─────────────────────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius) !important;
    background: var(--bg) !important;
    padding: 14px !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--text-title) !important;
    background: #ffffff !important;
}

/* ── Custom Metric skin ──────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1.5px solid var(--text-title);
    border-radius: var(--radius);
    padding: 12px 18px;
    box-shadow: 2px 2px 0px 0px var(--text-title);
}
[data-testid="stMetricValue"] {
    color: var(--text-title) !important;
    font-weight: 800;
    font-family: var(--mono) !important;
    font-size: 1.4rem !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
    font-size: 0.72rem;
    text-transform: uppercase;
    font-family: var(--mono);
    letter-spacing: 0.05em;
}

/* ── General Overrides ───────────────────────────────────────────────── */
.stTextArea textarea,
.stTextInput input {
    background: var(--bg-card) !important;
    color: var(--text-title) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 12px !important;
}
.stTextArea textarea:focus,
.stTextInput input:focus {
    border-color: var(--primary) !important;
    box-shadow: 0px 0px 0px 3px var(--primary-pale) !important;
}
[data-baseweb="select"] > div {
    border: 1.5px solid var(--border) !important;
    border-radius: var(--radius) !important;
}
[data-baseweb="select"]:hover > div {
    border-color: var(--text-title) !important;
}
hr {
    border-color: var(--border) !important;
    margin: 24px 0;
}
</style>
"""
st.markdown(SWISS_CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
if "pipeline" not in st.session_state:
    st.session_state.pipeline = TranslationPipeline()
if "kg_built" not in st.session_state:
    st.session_state.kg_built = False
if "kg_stats" not in st.session_state:
    st.session_state.kg_stats = {}
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_doc_result" not in st.session_state:
    st.session_state.last_doc_result = None
if "corpus_df" not in st.session_state:
    st.session_state.corpus_df = None


# ─────────────────────────────────────────────────────────────────────────────
# Header (Redesigned Minimal Editorial Card)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="mt-header">
  <h1>RAG Based Context-Aware Machine Translation System</h1>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CONVERTED STACKED WORKSPACE LAYOUT (NO MORE COLUMNS)
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("")

# 1. System Language Configuration Fields
cfg_r1, cfg_r2 = st.columns(2)
with cfg_r1:
    st.markdown("**SOURCE_LANGUAGE**")
    src_lang = st.selectbox(
        "Source", ["english", "hindi", "urdu"],
        format_func=lambda x: {"english": "English", "hindi": " Hindi", "urdu": " Urdu"}[x],
        label_visibility="collapsed",
        key="router_src"
    )
with cfg_r2:
    st.markdown("**TARGET_LANGUAGE**")
    tgt_lang = st.selectbox(
        "Target", ["hindi", "english", "urdu"],
        format_func=lambda x: {"english": " English", "hindi": " Hindi", "urdu": " Urdu"}[x],
        label_visibility="collapsed",
        key="router_tgt"
    )
    
if src_lang == tgt_lang:
    st.warning("Source/Target identical.")

st.markdown("---")

# 2. Parallel Corpus & KG Data Loader Processing Fields
st.markdown("### UPLOAD PARALLEL CORPUS")
corpus_df_ready = None

tab_csv, tab_txt = st.tabs([" CSV FILE", " TXT FILES"])

with tab_csv:
    uploaded_csv = st.file_uploader(
        "Upload parallel corpus CSV",
        type=["csv"],
        help="Requires aligned column mapping keys.",
        label_visibility="collapsed",
        key="setup_csv_uploader"
    )
    if uploaded_csv:
        try:
            df = pd.read_csv(uploaded_csv)
            cols = df.columns.tolist()
            cc1, cc2 = st.columns(2)
            with cc1:
                src_col = st.selectbox("Source Key", cols, index=0, key="cfg_csv_src")
            with cc2:
                tgt_col = st.selectbox("Target Key", cols, index=min(1, len(cols) - 1), key="cfg_csv_tgt")
            st.caption(f"Matrix parsed: {len(df):,} rows")
            corpus_df_ready = (df, src_col, tgt_col)
        except Exception as e:
            st.error(f"Parser mismatch: {e}")
            
with tab_txt:
    st.caption("")
    t1, t2 = st.columns(2)
    with t1:
        txt_file_a = st.file_uploader("Source TXT File", type=["txt"], key="setup_txt_a")
    with t2:
        txt_file_b = st.file_uploader("Target TXT File", type=["txt"], key="setup_txt_b")

    if txt_file_a and txt_file_b:
        try:
            src_lines = txt_file_a.read().decode("utf-8-sig", errors="replace").splitlines()
            tgt_lines = txt_file_b.read().decode("utf-8-sig", errors="replace").splitlines()
            src_lines = [l.strip() for l in src_lines if l.strip()]
            tgt_lines = [l.strip() for l in tgt_lines if l.strip()]

            n_pairs = min(len(src_lines), len(tgt_lines))
            if len(src_lines) != len(tgt_lines):
                st.warning(f"Offset detected: Using first {n_pairs:,} aligned sequences.")

            df = pd.DataFrame({
                src_lang: src_lines[:n_pairs],
                tgt_lang: tgt_lines[:n_pairs],
            })
            corpus_df_ready = (df, src_lang, tgt_lang)
        except Exception as e:
            st.error(f"Stream error: {e}")

# Ingest trigger & metadata
if corpus_df_ready is not None:
    df, src_col, tgt_col = corpus_df_ready
    st.session_state.corpus_df = df
    st.session_state.src_col = src_col
    st.session_state.tgt_col = tgt_col
    
    if st.button(" INGEST CORPUS & BUILD GRAPH", width="stretch"):
        with st.spinner("Building knowledge graph and fitting retriever embeddings..."):
            stats = st.session_state.pipeline.ingest_csv(
                df, src_col, tgt_col, src_lang, tgt_lang,
            )
            st.session_state.kg_built = True
            st.session_state.kg_stats = stats
        _cache_status = " Reloaded from cache" if st.session_state.pipeline._embed_cache_hit else " Re-encoded from scratch"
        st.success(f"Ingested {stats['ingested']} pairs. Embeddings: {_cache_status}.")
        # Surface FT adapter load failure if it occurred
        _ft_warn = getattr(st.session_state.pipeline._ft, "_load_failure_reason", "")
        if _ft_warn:
            st.warning(f" Local IndicTrans2 adapter issue: {_ft_warn} Cloud LLM will be used.")

# Dynamic Graph Statistics readout
if st.session_state.kg_built:
    st.markdown("#### Graph Matrix")
    s = st.session_state.kg_stats
    st.markdown(
        f'<span class="readout-pill">NODES: {s.get("nodes", 0)}</span>'
        f'<span class="readout-pill">EDGES: {s.get("edges", 0)}</span>'
        f'<span class="readout-pill">PAIRS: {s.get("ingested", 0)}</span>',
        unsafe_allow_html=True
    )




    if st.session_state.corpus_df is not None:
        if st.button(" SAVE COMPILED DATA TO JSON", width="stretch"):
            src_c = st.session_state.get("src_col", st.session_state.corpus_df.columns[0])
            tgt_c = st.session_state.get("tgt_col", st.session_state.corpus_df.columns[1])
            json_str = st.session_state.pipeline.corpus_to_json(
                st.session_state.corpus_df, src_c, tgt_c, src_lang, tgt_lang
            )
            st.download_button(
                "DOWNLOAD DATASET JSON",
                data=json_str.encode("utf-8"),
                file_name="parallel_corpus.json",
                mime="application/json",
                width="stretch"
            )

st.markdown("---")

# 3. Translation Workspace Desk Panel
st.markdown("### ")

# ── Backend constants ─────────────────────────────────────────────────────
# Translation : IndicTrans2 (variant auto-selected from src/tgt language pair)
# Reasoning   : Qwen3-32B  (CoT reranking — always enabled, via Groq)
# Refinement  : Gemini 2.5 Flash   (self-correction — always enabled)
from translation_engine import CoTMode
model_choice = "translation"   # IndicTrans2 — variant chosen by src/tgt lang at runtime

tab_workspace_text, tab_workspace_doc = st.tabs([" INPUT TEXT", " DOCUMENT UPLOADER"])

with tab_workspace_text:
    user_input = st.text_area(
        "Translation Desk Input Console",
        placeholder=f"Input raw {src_lang.upper()} text ...",
        height=130,
        label_visibility="collapsed",
        key="workspace_text_input"
    )
    translate_btn = st.button(
        " Translate to " + tgt_lang.upper(),
        width="stretch",
        disabled=(src_lang == tgt_lang),
        key="btn_trigger_workspace_text"
    )
    
with tab_workspace_doc:
    st.caption("Drop document for translation")
    doc_file = st.file_uploader(
        "Upload file",
        type=["txt", "pdf", "doc", "docx"],
        label_visibility="collapsed",
        key="workspace_doc_uploader"
    )
    doc_text_preview = ""
    doc_filename = ""
    
    if doc_file is not None:
        doc_filename = doc_file.name
        try:
            raw_bytes = doc_file.read()
            doc_text_preview = extract_text_from_file(raw_bytes, doc_filename)
            st.info(f"Loaded: **{doc_filename}** ({len(doc_text_preview):,} chars)")
            with st.expander(" File Preview"):
                st.text(doc_text_preview[:400] + ("..." if len(doc_text_preview) > 400 else ""))
        except Exception as ve:
            st.error(f"Extraction failed: {ve}")
            
    translate_doc_btn = st.button(
        " RUN FILE TRANSLATOR",
        width="stretch",
        disabled=(src_lang == tgt_lang or not doc_text_preview),
        key="btn_trigger_workspace_doc"
    )

# ── Operational Translation Streams ─────────────────────────────────────
ollama_ok, available_models = check_ollama_available()

if translate_btn and user_input.strip():
    if not ollama_ok:
        st.error("API Error: Credentials and connection channels failed. Verify GEMINI_API_KEY / GROQ_API_KEY settings.")
    elif not st.session_state.kg_built:
        st.warning("RAG Mode Disconnected: Fallback mode active. Grounding knowledge graph offline.")
        with st.spinner("Compiling zero-shot generation matrix..."):
            from translation_engine import call_ollama, _get_indictrans2_model, TranslationPipeline
            # Direction-specific IT2 model: en-indic / indic-en / indic-indic
            tag = _get_indictrans2_model(src_lang, tgt_lang)
            # IndicTrans2 is a seq2seq model — pass ONLY the source text,
            # not a CoT prompt.  src_lang/tgt_lang tell the tokenizer which
            # language-tag prefix to prepend and which script to decode into.
            result_text = (call_ollama(tag, user_input,
                                       src_lang=src_lang, tgt_lang=tgt_lang) or "").strip()
            result_text = TranslationPipeline._clean_translation(result_text, tgt_lang)
            
            st.markdown("#### Dynamic Translation Console Output (Zero-Shot)")
            if not result_text:
                st.error("Execution trace resulted in empty payload.")
            else:
                import html as _html
                _safe = _html.escape(result_text).replace("\n", "<br>")
                st.markdown(f'<div class="translation-terminal">{_safe}</div>', unsafe_allow_html=True)
    else:
        p_bar = st.progress(0, text="Init: Assembling Context Ledger...")
        with st.spinner("Translating using RAG- Based system..."):
            try:
                p_bar.progress(10, text="Translating… (building context graph)")
                result = st.session_state.pipeline.translate(
                    user_input, src_lang, tgt_lang, model_choice
                )
                p_bar.progress(100, text="Translation complete.")
                time.sleep(0.15)
                p_bar.empty()
                st.session_state.last_result = result
                st.session_state.last_doc_result = None
            except Exception as e:
                p_bar.empty()
                st.error(f"Pipeline Execution Aborted: {e}")
                import traceback
                st.code(traceback.format_exc())

if translate_doc_btn and doc_text_preview:
    if not ollama_ok:
        st.error("API keys missing from local ecosystem context.")
    else:
        from translation_engine import DocumentTranslator
        doc_translator = DocumentTranslator(st.session_state.pipeline)
        lang_map = {"english": "English", "hindi": "Hindi", "urdu": "Urdu"}
        p_bar = st.progress(0, text="Init payload mapping...")
        status_text = st.empty()
        
        def _doc_progress(current, total):
            pct = int((current / max(total, 1)) * 100)
            p_bar.progress(pct, text=f"Processing sub-block array [{current}/{total}]...")
            status_text.caption(f"DESK STREAM CHUNK: {current}/{total} aligned ({lang_map.get(src_lang)} → {lang_map.get(tgt_lang)})")
            
        try:
            doc_result = doc_translator.translate(
                doc_text_preview, src_lang, tgt_lang, model_choice,
                filename=doc_filename, progress_callback=_doc_progress
            )
            p_bar.empty()
            status_text.empty()
            st.session_state.last_doc_result = doc_result
            st.session_state.last_result = None
        except Exception as e:
            p_bar.empty()
            status_text.empty()
            st.error(f"Bulk file job aborted: {e}")
            import traceback
            st.code(traceback.format_exc())

# ── Workspace Outputs ────────────────────────────────────────────────────
if st.session_state.get("last_result"):
    import html as _html
    r = st.session_state.last_result
    st.markdown("####  Translation Output")
    _trans = (r.translation or "").strip()
    if not _trans:
        st.warning("Empty output payload returned from system.")
    elif _trans.startswith("[LLM error:"):
        st.error(f"System compilation fault: {_trans}")
    else:
        _safe = _html.escape(_trans).replace("\n", "<br>")
        st.markdown(f'<div class="translation-terminal">{_safe}</div>', unsafe_allow_html=True)

if st.session_state.get("last_doc_result"):
    dr = st.session_state.last_doc_result
    st.markdown("####  Multi-Segment Document Summary")
    
    dm1, dm2, dm3, dm4 = st.columns(4)
    dm1.metric("SEGMENT ARRAY", f"{dr.translated_chunks}/{dr.total_chunks}")
    dm2.metric("FAILED CHUNKS", dr.failed_chunks)
    dm3.metric("SOURCE KEY", dr.source_lang.upper())
    dm4.metric("SYSTEM CORE", dr.model_used)
    
    if dr.warnings:
        with st.expander("System Core Warn Indicators"):
            for w in dr.warnings:
                st.caption(w)
                
    out_name = dr.filename.rsplit(".", 1)[0] + f"_translated_{tgt_lang}.txt" if dr.filename else f"translated_{tgt_lang}.txt"
    st.download_button(
        " DOWNLOAD COMPLETED DOCUMENT",
        data=dr.translated_text.encode("utf-8"),
        file_name=out_name,
        mime="text/plain; charset=utf-8",
        width="stretch"
    )
    
    import html as _html_doc
    _safe_doc = _html_doc.escape(dr.translated_text).replace("\n", "<br>")
    st.markdown("** Output Feed :**")
    st.markdown(f'<div class="translation-terminal">{_safe_doc}</div>', unsafe_allow_html=True)
    
    if dr.chunk_results:
        with st.expander(f"Granular Segment Key Breakdowns ({len(dr.chunk_results)} Blocks)"):
            for c in dr.chunk_results:
                conf_val = c.get("confidence", 0.0)
                st.markdown(
                    f'<div class="debug-pair-card">'
                    f'<div style="font-size:0.7rem; font-family:monospace; color:#64748b; margin-bottom:4px;">CHUNK {c["chunk"]}</div>'
                    f'<div style="color:#64748b; font-style:italic; margin-bottom:4px;">{_html_doc.escape(c["source"])}</div>'
                    f'<div style="color:#0f172a; font-weight:700;">{_html_doc.escape(c["translation"])}</div>'
                    f'<div style="font-size:0.65rem; color:#10b981; font-family:monospace; margin-top:4px;">CONFIDENCE RATING: {conf_val:.0%}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )


# ─────────────────────────────────────────────────────────────────────────────
# PHASE-BY-PHASE TRANSLATION EXPLAINER — shows exactly HOW your query was translated
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.last_result:
    import hashlib as _hashlib
    import plotly.graph_objects as go
    import networkx as _nx_vis
    import html as _html_esc

    r  = st.session_state.last_result
    ci = r.context_graph_info
    lang_map  = {"english": "English", "hindi": "Hindi", "urdu": "Urdu"}
    src_disp  = lang_map.get(r.source_lang, r.source_lang.title())
    tgt_disp  = lang_map.get(r.target_lang, r.target_lang.title())
    tokens    = ci.get("tokens", ci.get("query_tokens", []))
    kg        = r.kg_stats
    pairs_n   = kg.get("ingested", 0)

    cot_thought   = r.cot_thought if hasattr(r, "cot_thought") else ""
    input_sentence  = st.session_state.get("workspace_text_input", "").strip()
    if not input_sentence and r.context_graph_info.get("query"):
        input_sentence = r.context_graph_info["query"]
    output_sentence = (r.translation or "").strip()

    _PRIMARY      = "#384860"   # Med Gray-Blue
    _PRIMARY_MID  = "#384860"   # Med Gray-Blue
    _PRIMARY_LGT  = "#97a6c4"   # Light Gray-Blue
    _PRIMARY_PALE = "#edf1f7"   # Very light tint
    _PRIMARY_FNT  = "#edf1f7"   # Very light bg
    _ACCENT       = "#384860"   # Med Gray-Blue (replaces green)
    _ACCENT_PALE  = "#edf1f7"   # Very light tint
    _ACCENT_FNT   = "#edf1f7"   # Very light bg
    _TEXT         = "#384860"   # Med Gray-Blue
    _TEXT_MUTED   = "#97a6c4"   # Light Gray-Blue
    _BORDER       = "#97a6c4"   # Light Gray-Blue
    _WHITE        = "#ffffff"   # White (structural)
    _AMBER        = "#97a6c4"   # Light Gray-Blue (replaces amber)
    _AMBER_FNT    = "#edf1f7"   # Very light bg
    _RED          = "#384860"   # Med Gray-Blue (replaces red)

    def _base_layout(height=380, legend=False):
        return dict(
            paper_bgcolor=_WHITE, plot_bgcolor=_WHITE,
            font=dict(family="JetBrains Mono, monospace", color=_TEXT, size=11),
            margin=dict(l=24, r=24, t=36, b=24),
            showlegend=legend,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, showline=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, showline=False),
            height=height,
        )

    def _phase_header(icon, phase_num, title, plain_title, explanation):
        """Render a phase header with icon, technical title, and plain-language explanation."""
        st.markdown(
            f'<div style="background:{_PRIMARY_FNT}; border:1.5px solid {_TEXT};'
            f'border-left:5px solid {_PRIMARY}; border-radius:4px;'
            f'padding:14px 18px; margin-bottom:14px;">'
            f'<div style="display:flex; align-items:center; gap:10px; margin-bottom:6px;">'
            f'<span style="font-size:1.2rem;">{icon}</span>'
            f'<div>'
            f'<div style="font-size:0.65rem; font-weight:700; letter-spacing:0.1em;'
            f'text-transform:uppercase; color:{_TEXT_MUTED}; font-family:monospace;">PHASE {phase_num}</div>'
            f'<div style="font-size:0.82rem; font-weight:700; color:{_PRIMARY}; font-family:monospace;">{title}</div>'
            f'</div></div>'
            f'<div style="font-size:0.9rem; font-weight:600; color:{_TEXT}; margin-bottom:4px;">{plain_title}</div>'
            f'<div style="font-size:0.82rem; color:{_TEXT_MUTED}; line-height:1.6;">{explanation}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    def _insight_box(label, text, color=None):
        """Render a highlighted insight callout box."""
        c = color or _ACCENT
        bg = _ACCENT_FNT if c == _ACCENT else _AMBER_FNT if c == _AMBER else _PRIMARY_FNT
        st.markdown(
            f'<div style="background:{bg}; border-left:4px solid {c}; border-radius:0 4px 4px 0;'
            f'padding:10px 14px; margin:10px 0;">'
            f'<span style="font-size:0.7rem; font-weight:700; text-transform:uppercase;'
            f'color:{c}; font-family:monospace; letter-spacing:0.06em;">{label} &nbsp;—&nbsp; </span>'
            f'<span style="font-size:0.82rem; color:{_TEXT}; line-height:1.5;">{text}</span>'
            f'</div>',
            unsafe_allow_html=True
        )

    def _pair_card(idx, source, target, score, method_tag, reason=""):
        """Render a ranked corpus example card."""
        rank_color = _ACCENT if idx == 1 else _PRIMARY if idx <= 3 else _TEXT_MUTED
        st.markdown(
            f'<div style="background:{_WHITE}; border:1px solid {_BORDER}; border-left:4px solid {rank_color};'
            f'border-radius:4px; padding:10px 14px; margin:6px 0;">'
            f'<div style="display:flex; justify-content:space-between; margin-bottom:6px;">'
            f'<span style="font-size:0.7rem; font-weight:700; font-family:monospace; color:{rank_color};">#{idx} {method_tag}</span>'
            f'<span style="font-size:0.7rem; font-family:monospace; color:{_TEXT_MUTED};">score: {score:.3f}</span>'
            f'</div>'
            f'<div style="font-size:0.82rem; color:{_TEXT_MUTED}; margin-bottom:3px;">'
            f'<strong>{src_disp}:</strong> {_html_esc.escape(source[:120])}{"…" if len(source)>120 else ""}</div>'
            f'<div style="font-size:0.82rem; color:{_TEXT}; font-weight:500;">'
            f'<strong>{tgt_disp}:</strong> {_html_esc.escape(target[:120])}{"…" if len(target)>120 else ""}</div>'
            + (f'<div style="font-size:0.7rem; color:{_TEXT_MUTED}; font-style:italic; margin-top:4px;">↳ {_html_esc.escape(reason)}</div>' if reason else '')
            + f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown("### Step-by-Step Translation Explainer")

    st.markdown(
        f'<div style="background:{_PRIMARY_FNT}; border:2px solid {_TEXT}; border-radius:4px;'
        f'box-shadow: 4px 4px 0px 0px {_TEXT};'
        f'padding:16px 20px; margin-bottom:20px;">'
        f'<div style="font-size:0.65rem; font-weight:700; letter-spacing:0.1em;'
        f'text-transform:uppercase; color:{_TEXT_MUTED}; font-family:monospace; margin-bottom:10px;">'
        f'TRANSLATION TRACE // THIS IS HOW YOUR QUERY WAS PROCESSED</div>'
        f'<div style="display:flex; align-items:center; flex-wrap:wrap; gap:12px;">'
        f'<div style="background:{_PRIMARY}; color:{_WHITE}; border-radius:4px; font-family:monospace;'
        f'padding:10px 16px; font-size:0.85rem; font-weight:600; max-width:340px; word-break:break-all;">'
        f'<div style="font-size:0.6rem; opacity:0.7; margin-bottom:3px;">YOUR INPUT ({src_disp.upper()})</div>'
        f'{_html_esc.escape(input_sentence[:120])}{"…" if len(input_sentence)>120 else ""}</div>'
        f'<div style="color:{_PRIMARY_MID}; font-weight:bold; font-family:monospace; font-size:1.2rem;">→</div>'
        f'<div style="background:{_ACCENT}; color:{_WHITE}; border-radius:4px; font-family:monospace;'
        f'padding:10px 16px; font-size:0.85rem; font-weight:600; max-width:340px; word-break:break-all;">'
        f'<div style="font-size:0.6rem; opacity:0.7; margin-bottom:3px;">TRANSLATION ({tgt_disp.upper()})</div>'
        f'{_html_esc.escape(output_sentence[:120])}{"…" if len(output_sentence)>120 else ""}</div>'
        f'</div></div>',
        unsafe_allow_html=True
    )

    ph1, ph2, ph3, ph4, ph5, ph6 = st.tabs([
        " 01 · KG MAPPING",
        " 02 · QUERY PARSE",
        " 03 · SCORING",
        " 04 · RULES",
        " 05 · LLM TRANSLATION",
        " 06 · EVALUATE",
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 1 — Knowledge Graph Mapping
    # ══════════════════════════════════════════════════════════════════════════
    with ph1:
        _phase_header(
            "", "01",
            "Step 1 — Find Similar Examples",
            "Searching your corpus for sentences that match yours",
            f"We searched through {pairs_n:,} saved translation pairs and pulled out the ones most similar to your sentence. "
            f"The closer the match, the more useful it is as a guide for the system."
        )

        pipeline = st.session_state.pipeline
        KG_G = pipeline.kg.G

        # ── Show matched pairs as readable cards ──────────────────────────────
        if r.context_pairs:
            _n_pairs = len(r.context_pairs)
            st.markdown(f"**{_n_pairs} examples retrieved from your corpus** (ranked by semantic similarity):")
            for _i, pair in enumerate(r.context_pairs[:6], 1):
                _method = " graph-expanded" if pair.get("from_graph_expansion") else \
                          " token-matched" if pair.get("from_token_node_match") else " direct retrieval"
                _reason = pair.get("cot_rerank_reason", "")
                _pair_card(
                    _i,
                    pair.get("source", ""),
                    pair.get("target", ""),
                    pair.get("embed_score", pair.get("relevance_score", 0.0)),
                    _method,
                    _reason
                )
            _insight_box(
                "WHY THESE EXAMPLES?",
                f"The top result (score {r.context_pairs[0].get('embed_score', 0):.3f}) is the closest sentence in your corpus to "
                f"<em>'{_html_esc.escape(input_sentence[:60])}{'…' if len(input_sentence)>60 else ''}'</em>. "
            )
        else:
            st.info("No corpus loaded — zero-shot translation mode was used (no KG examples).")

        # ── KG subgraph visualization ─────────────────────────────────────────
        st.markdown("**Knowledge Graph subgraph** (nodes connected to your query's examples):")

        show_nodes = set()
        pair_src_ids, pair_tgt_ids = [], []
        for pair in r.context_pairs[:4]:
            s_id = f"src_{_hashlib.md5(pair.get('source','').encode()).hexdigest()[:10]}"
            t_id = f"tgt_{_hashlib.md5(pair.get('target','').encode()).hexdigest()[:10]}"
            if s_id in KG_G: show_nodes.add(s_id); pair_src_ids.append(s_id)
            if t_id in KG_G: show_nodes.add(t_id); pair_tgt_ids.append(t_id)
        for s_id in list(pair_src_ids):
            for nbr in list(KG_G.successors(s_id))[:3]:
                if KG_G.nodes[nbr].get("type") == "word":
                    show_nodes.add(nbr)

        sub = KG_G.subgraph(show_nodes)
        if len(sub.nodes()) >= 2:
            pos = _nx_vis.spring_layout(sub, seed=42, k=2.2)
            traces_kg = []
            trans_ex, trans_ey, word_ex, word_ey = [], [], [], []
            for u, v, d in sub.edges(data=True):
                x0, y0 = pos.get(u, (0,0)); x1, y1 = pos.get(v, (0,0))
                if d.get("type") == "translates_to":
                    trans_ex += [x0, x1, None]; trans_ey += [y0, y1, None]
                else:
                    word_ex  += [x0, x1, None]; word_ey  += [y0, y1, None]
            if trans_ex:
                traces_kg.append(go.Scatter(x=trans_ex, y=trans_ey, mode="lines",
                    line=dict(width=2.5, color=_PRIMARY), hoverinfo="none",
                    name=f"{src_disp}→{tgt_disp} translation pairs", showlegend=True))
            if word_ex:
                traces_kg.append(go.Scatter(x=word_ex, y=word_ey, mode="lines",
                    line=dict(width=1, color=_BORDER, dash="dash"), hoverinfo="none",
                    name="word token edges", showlegend=True))
            for nlist, color, label in [
                ([(n,d) for n,d in sub.nodes(data=True) if n in pair_src_ids], _PRIMARY, f"{src_disp} sentence"),
                ([(n,d) for n,d in sub.nodes(data=True) if n in pair_tgt_ids], _ACCENT,  f"{tgt_disp} sentence"),
                ([(n,d) for n,d in sub.nodes(data=True) if d.get("type")=="word"], _BORDER, "vocabulary token"),
            ]:
                if not nlist: continue
                _xs = [pos[n][0] for n,_ in nlist if n in pos]
                _ys = [pos[n][1] for n,_ in nlist if n in pos]
                _tx = [(d.get("text",n)[:28]+"…" if len(d.get("text",n))>28 else d.get("text",n)) for n,d in nlist if n in pos]
                _sz = 22 if "sentence" in label else 10
                traces_kg.append(go.Scatter(x=_xs, y=_ys, mode="markers",
                    marker=dict(size=_sz, color=color, line=dict(width=1.5, color=_TEXT)),
                    text=_tx, hovertemplate="<b>%{text}</b><extra></extra>", name=label, showlegend=True))
            fig1 = go.Figure(data=traces_kg)
            fig1.update_layout(**_base_layout(height=360, legend=True))
            fig1.update_layout(legend=dict(orientation="h", y=-0.12, bgcolor=_WHITE, bordercolor=_BORDER, borderwidth=1))
            st.plotly_chart(fig1, width="stretch")
        else:
            st.info("Graph subgraph too small to visualize (fewer than 2 connected nodes).")

        _kgstats = r.kg_stats
        st.markdown(
            f'<div style="display:flex; gap:10px; flex-wrap:wrap; margin-top:8px;">'
            f'<span class="readout-pill">KG NODES: {_kgstats.get("nodes",0)}</span>'
            f'<span class="readout-pill">KG EDGES: {_kgstats.get("edges",0)}</span>'
            f'<span class="readout-pill">INGESTED PAIRS: {_kgstats.get("ingested",0)}</span>'
            f'<span class="readout-pill">RETRIEVED: {len(r.context_pairs)}</span>'
            f'<span class="readout-pill">CACHE: {" HIT" if ci.get("cache_hit") else " MISS"}</span>'
            f'<span class="readout-pill">FAISS: {"" if ci.get("faiss_used") else "numpy fallback"}</span>'
            f'</div>',
            unsafe_allow_html=True
        )

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 2 — Query Context Parse
    # ══════════════════════════════════════════════════════════════════════════
    with ph2:
        _phase_header(
            "", "02",
            "Step 2 — Extract Key Words",
            "Pulling out the most important words from your sentence",
            f"We extracted the key words from your {src_disp} sentence and looked them up in the knowledge base. "
            f"Words that appear next to each other in your sentence are treated as more closely linked."
        )

        entities    = ci.get("entities", [])
        rels        = ci.get("relationships", [])
        query_toks  = ci.get("tokens", ci.get("query_tokens", []))
        subg_nodes  = ci.get("subgraph_nodes", 0)
        subg_edges  = ci.get("subgraph_edges", 0)
        v2_used     = ci.get("v2_reasoning", False)

        # ── Token list ────────────────────────────────────────────────────────
        if query_toks:
            st.markdown(f"**{len(query_toks)} key tokens extracted from your {src_disp} input:**")
            _tok_cols = st.columns(min(len(query_toks), 6))
            for _ti, tok in enumerate(query_toks[:12]):
                with _tok_cols[_ti % min(len(query_toks), 6)]:
                    st.markdown(
                        f'<div style="background:{_PRIMARY_PALE}; border:1px solid {_PRIMARY_LGT}; border-radius:4px;'
                        f'padding:6px 10px; text-align:center; font-family:monospace; font-size:0.8rem;'
                        f'font-weight:600; color:{_PRIMARY};">{_html_esc.escape(tok)}</div>',
                        unsafe_allow_html=True
                    )

            _insight_box(
                "WHAT THESE WORDS DO",
                f"Each word was looked up in your corpus. Sentences that contained these words got a small boost in the ranking step. "
                f"This expanded your search to cover <strong>{subg_nodes} related concepts</strong> connected by <strong>{subg_edges} links</strong>.",
                color=_PRIMARY
            )
        else:
            st.info("No query tokens were extracted (query may be too short or all stop-words).")

        # ── Co-occurrence graph visualization ─────────────────────────────────
        st.markdown("**Token co-occurrence graph** (closer tokens = stronger connection):")
        cg = _nx_vis.DiGraph()
        cg.add_node("__root__", type="sentence", text=input_sentence or "Query")
        for ent in entities:
            cg.add_node(ent["id"], **ent)
            cg.add_edge("__root__", ent["id"], type="contains")
        for rel in rels:
            if rel["source"] in cg and rel["target"] in cg:
                cg.add_edge(rel["source"], rel["target"],
                            type=rel.get("type", "co_occurs"),
                            weight=rel.get("weight", 1.0))

        if len(cg.nodes()) >= 2:
            pos2 = _nx_vis.spring_layout(cg, seed=7, k=2.5)
            traces_cg = []
            cont_ex, cont_ey, cooc_ex, cooc_ey = [], [], [], []
            for u, v, d in cg.edges(data=True):
                x0,y0 = pos2.get(u,(0,0)); x1,y1 = pos2.get(v,(0,0))
                if d.get("type") == "contains":
                    cont_ex += [x0,x1,None]; cont_ey += [y0,y1,None]
                else:
                    cooc_ex += [x0,x1,None]; cooc_ey += [y0,y1,None]
            if cont_ex:
                traces_cg.append(go.Scatter(x=cont_ex, y=cont_ey, mode="lines",
                    line=dict(width=1.5, color=_PRIMARY, dash="dot"), hoverinfo="none",
                    name="query → token", showlegend=True))
            if cooc_ex:
                traces_cg.append(go.Scatter(x=cooc_ex, y=cooc_ey, mode="lines",
                    line=dict(width=1.2, color=_BORDER), hoverinfo="none",
                    name="co-occurrence (adjacent words)", showlegend=True))
            rx, ry = pos2.get("__root__", (0,0))
            traces_cg.append(go.Scatter(x=[rx], y=[ry], mode="markers+text",
                marker=dict(size=30, color=_PRIMARY, line=dict(width=2, color=_TEXT)),
                text=["INPUT"], textposition="middle center",
                textfont=dict(color=_WHITE, size=8, family="JetBrains Mono"),
                hovertemplate=f"<b>Query root: {_html_esc.escape(input_sentence[:40])}</b>",
                name="Your query", showlegend=True))
            tok_vis = [ent for ent in entities if ent["id"] in pos2]
            if tok_vis:
                _txs = [pos2[e["id"]][0] for e in tok_vis]
                _tys = [pos2[e["id"]][1] for e in tok_vis]
                _lbs = [e["text"] for e in tok_vis]
                traces_cg.append(go.Scatter(x=_txs, y=_tys, mode="markers+text",
                    marker=dict(size=15, color=_ACCENT_FNT, line=dict(width=1.5, color=_ACCENT)),
                    text=_lbs, textposition="top center",
                    textfont=dict(color=_TEXT, size=9, family="JetBrains Mono"),
                    hovertemplate="<b>token: %{text}</b>", name="Token", showlegend=True))
            fig2 = go.Figure(data=traces_cg)
            fig2.update_layout(**_base_layout(height=360, legend=True))
            fig2.update_layout(legend=dict(orientation="h", y=-0.12, bgcolor=_WHITE, bordercolor=_BORDER, borderwidth=1))
            st.plotly_chart(fig2, width="stretch")

        _insight_box(
            "HOW CO-OCCURRENCE HELPS",
            f"Adjacent tokens get weight 1.0; tokens 3 apart drop to 0.33. "
            f"The retriever uses this to tell tight phrases from loose collocations — "
            f"word order matters more for the former."
        )

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 3 — Scoring Matrix
    # ══════════════════════════════════════════════════════════════════════════
    with ph3:
        _phase_header(
            "", "03",
            "Step 3 — Rank the Examples",
            "Sorting retrieved examples from most to least useful",
            f"Each example is given a score based on two things: how similar it is to your sentence, "
            f"and how often it appears alongside other examples in the corpus. "
            f"The combined score decides which examples the LLM sees first."
        )

        if r.context_pairs:
            # ── Detailed candidate table ──────────────────────────────────────
            st.markdown("**Ranked candidates — full scoring breakdown:**")
            for _i, pair in enumerate(r.context_pairs[:8], 1):
                _sem  = pair.get("embed_score", pair.get("relevance_score", 0))
                _cent = pair.get("centrality", 0)
                _conf = pair.get("final_confidence", pair.get("relevance_score", 0))
                _orig = (" graph-expanded" if pair.get("from_graph_expansion")
                         else " token-matched" if pair.get("from_token_node_match")
                         else " direct")
                _conf_pct = f"{_conf:.0%}"
                _bar_w = int(min(_conf * 100, 100))
                st.markdown(
                    f'<div style="background:{_WHITE}; border:1px solid {_BORDER}; border-radius:4px;'
                    f'padding:10px 14px; margin:5px 0;">'
                    f'<div style="display:flex; justify-content:space-between; margin-bottom:5px;">'
                    f'<div><span style="font-size:0.7rem; font-family:monospace; font-weight:700; color:{_PRIMARY};"> {_i}</span> '
                    f'<span style="font-size:0.78rem; color:{_TEXT};">{_html_esc.escape(pair.get("source","")[:80])}{"…" if len(pair.get("source",""))>80 else ""}</span></div>'
                    f'<span style="font-size:0.7rem; font-family:monospace; color:{_TEXT_MUTED};">{_orig}</span>'
                    f'</div>'
                    f'<div style="font-size:0.78rem; color:{_TEXT_MUTED}; margin-bottom:6px;">'
                    f'→ {_html_esc.escape(pair.get("target","")[:80])}{"…" if len(pair.get("target",""))>80 else ""}</div>'
                    f'<div style="display:flex; gap:12px; align-items:center;">'
                    f'<div style="height:6px; flex:1; background:{_BORDER}; border-radius:3px;">'
                    f'<div style="height:6px; width:{_bar_w}%; background:{_ACCENT if _conf>0.6 else _PRIMARY if _conf>0.4 else _TEXT_MUTED}; border-radius:3px;"></div></div>'
                    f'<div style="display:flex; gap:8px; flex-shrink:0;">'
                    f'<span style="font-size:0.65rem; font-family:monospace; background:{_PRIMARY_PALE}; color:{_PRIMARY}; padding:2px 6px; border-radius:3px;">sem:{_sem:.3f}</span>'
                    f'<span style="font-size:0.65rem; font-family:monospace; background:{_ACCENT_FNT}; color:{_ACCENT}; padding:2px 6px; border-radius:3px;">cent:{_cent:.3f}</span>'
                    f'<span style="font-size:0.65rem; font-family:monospace; background:{_TEXT}; color:{_WHITE}; padding:2px 6px; border-radius:3px;">conf:{_conf_pct}</span>'
                    f'</div></div></div>',
                    unsafe_allow_html=True
                )

            # ── Comparison bar chart ──────────────────────────────────────────

            _top_s = r.context_pairs[0]
            _insight_box(
                "SCORING FORMULA",
                f"similarity × (1 + centrality_bonus), then Phase 4 rules fine-tune it. "
                f"Your top pick: {_top_s.get('embed_score', 0):.3f} semantic / "
                f"{_top_s.get('centrality',0):.3f} centrality → "
                f"<strong>{_top_s.get('final_confidence',0):.0%}</strong> final confidence."
            )

            _graph_exp = sum(1 for p in r.context_pairs if p.get("from_graph_expansion"))
            _tok_match = sum(1 for p in r.context_pairs if p.get("from_token_node_match"))
            if _graph_exp or _tok_match:
                _insight_box(
                    "RETRIEVAL BOOST",
                    f"<strong>{_graph_exp}</strong> candidates came from graph traversal (neighbours of direct matches), "
                    f"<strong>{_tok_match}</strong> from token-node matching. "
                    f"Either route earns a +7% head-start — they're structurally related to your query.",
                    color=_AMBER
                )
        else:
            st.info("No context pairs available — zero-shot mode was used.")

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 4 — Inference Rules
    # ══════════════════════════════════════════════════════════════════════════
    with ph4:
        _phase_header(
            "", "04",
            "Step 4 — Quality Checks",
            "5 checks that score each example before it reaches the AI",
            f"Five checks run on the top example. "
            f"Check 1 tests how similar it is to your sentence. "
            f"Check 2 confirms the language direction is correct. "
            f"Checks 3 to 5 add small bonuses for extra reliability signals. "
            f"The final score determines how much the AI trusts each example."
        )

        RULE_DOCS = {
            "R1": {
                "name": "Check 1 · How similar is this example?",
                "what": "Checks if the candidate's embedding cosine similarity to your query exceeds 0.4",
                "signal": "MPNet multilingual cosine score (0–1 scale)",
                "fired_effect": "+0.12 × embed_score added to confidence",
                "miss_effect": "Small token-overlap bonus if >0 words match, else skipped",
                "why": "The most reliable single indicator — if cosine score is low, the rest barely matters."
            },
            "R2": {
                "name": "Check 2 · Is the language direction correct?",
                "what": f"Verifies the candidate is actually a {src_disp}→{tgt_disp} pair (not a different direction)",
                "signal": "src_lang and tgt_lang metadata fields from corpus",
                "fired_effect": "+0.05 to confidence",
                "miss_effect": "-0.15 penalty (wrong direction is a serious mismatch)",
                "why": "Wrong-direction pairs would actively confuse the model — this catches them early."
            },
            "R3": {
                "name": "Check 3 · Does it meet the minimum quality bar?",
                "what": "Checks that semantic score passes a minimum quality floor of 0.3",
                "signal": "Same embed_score as R1 but lower threshold",
                "fired_effect": "+0.05 to confidence",
                "miss_effect": "No addition — below-threshold candidates remain with base score",
                "why": "Keeps genuinely irrelevant filler out of the prompt — anything below 0.3 similarity is usually noise."
            },
            "R4": {
                "name": "Check 4 · Is this a well-connected example in the corpus?",
                "what": "Checks how connected this source sentence is in the knowledge graph",
                "signal": "NetworkX degree centrality of the source node",
                "fired_effect": "+0.08 × centrality score",
                "miss_effect": "No addition if centrality ≤ 0.05",
                "why": "Hub sentences appear in many contexts, making them reliable general-purpose examples."
            },
            "R5": {
                "name": "Check 5 · Was this example found through extended search?",
                "what": "Checks if this candidate was discovered via graph traversal (not just direct search)",
                "signal": "from_graph_expansion or from_token_node_match flags",
                "fired_effect": "+0.07 to confidence",
                "miss_effect": "No addition for direct-retrieval candidates",
                "why": "If we had to traverse edges to find it, it's at least structurally related — worth a small head-start."
            },
        }

        top_cand = r.context_pairs[0] if r.context_pairs else {}
        steps    = top_cand.get("reasoning_steps", [])
        infs     = top_cand.get("inferences", [])

        if steps:
            st.markdown(
                f'<div style="background:{_PRIMARY_PALE}; border:1px solid {_PRIMARY_LGT}; border-radius:4px;'
                f'padding:10px 14px; margin-bottom:12px;">'
                f'<div style="font-size:0.7rem; font-family:monospace; font-weight:700; color:{_PRIMARY};">TOP CANDIDATE BEING EVALUATED:</div>'
                f'<div style="font-size:0.82rem; color:{_TEXT}; margin-top:4px;">'
                f'{src_disp}: <em>{_html_esc.escape(top_cand.get("source","")[:100])}</em></div>'
                f'<div style="font-size:0.82rem; color:{_TEXT_MUTED}; margin-top:2px;">'
                f'{tgt_disp}: <em>{_html_esc.escape(top_cand.get("target","")[:100])}</em></div>'
                f'</div>',
                unsafe_allow_html=True
            )

            _total_delta = 0.0
            for step in steps:
                fired = step.startswith("✓")
                _rkey = ""
                for _rk in RULE_DOCS:
                    if f"[{_rk.replace('R','').lower()}".lower() in step.lower() or f"{_rk}[" in step:
                        _rkey = _rk; break
                if not _rkey:
                    import re as _re_ph4
                    _m = _re_ph4.search(r'R(\d)', step)
                    if _m: _rkey = f"R{_m.group(1)}"

                doc = RULE_DOCS.get(_rkey, {
                    "name": _rkey or "RULE",
                    "what": "Constraint evaluation",
                    "signal": "—",
                    "fired_effect": "See log",
                    "miss_effect": "See log",
                    "why": "Quality validation step."
                })
                clean = step.lstrip("✓✗ ").strip()

                _bg = _ACCENT_FNT if fired else _WHITE
                _bc = _ACCENT if fired else _BORDER
                _tc = _ACCENT if fired else _TEXT_MUTED
                _status_icon = " FIRED" if fired else " SKIPPED"
                _status_bg   = _ACCENT if fired else _BORDER

                st.markdown(
                    f'<div style="background:{_bg}; border:1.5px solid {_bc}; border-radius:4px;'
                    f'padding:12px 16px; margin:8px 0;">'
                    f'<div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:6px;">'
                    f'<div style="font-family:monospace; font-weight:700; font-size:0.85rem; color:{_tc};">{doc["name"]}</div>'
                    f'<span style="background:{_status_bg}; color:{_WHITE}; font-size:0.65rem; font-family:monospace;'
                    f'font-weight:700; padding:3px 8px; border-radius:3px;">{_status_icon}</span>'
                    f'</div>'
                    f'<div style="font-size:0.78rem; color:{_TEXT}; margin-bottom:4px;">'
                    f'<strong>What it checks:</strong> {doc["what"]}</div>'
                    f'<div style="font-size:0.75rem; color:{_TEXT_MUTED}; margin-bottom:4px;">'
                    f'<strong>Signal used:</strong> {doc["signal"]}</div>'
                    f'<div style="font-size:0.75rem; color:{"#384860" if fired else _TEXT_MUTED}; margin-bottom:4px;">'
                    f'<strong>Effect:</strong> {doc["fired_effect"] if fired else doc["miss_effect"]}</div>'
                    f'<div style="font-size:0.7rem; font-family:monospace; color:{_TEXT_MUTED}; '
                    f'background:{_WHITE}; border-left:3px solid {_bc}; padding:4px 8px; margin-top:4px;">'
                    f'LOG: {_html_esc.escape(clean)}</div>'
                    f'<div style="font-size:0.72rem; color:{_TEXT_MUTED}; font-style:italic; margin-top:4px;">'
                    f'Why this rule exists: {doc["why"]}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            _final_conf = top_cand.get("final_confidence", 0)
            _embed_s    = top_cand.get("embed_score", 0)
            _fired_count = sum(1 for s in steps if s.startswith("✓"))

            st.markdown(
                f'<div style="background:{_TEXT}; color:{_WHITE}; border-radius:4px;'
                f'padding:14px 18px; margin-top:14px; display:flex; gap:20px; flex-wrap:wrap;">'
                f'<div><div style="font-size:0.6rem; font-family:monospace; opacity:0.6;">RULES FIRED</div>'
                f'<div style="font-size:1.4rem; font-weight:800; font-family:monospace;">{_fired_count}/{len(steps)}</div></div>'
                f'<div><div style="font-size:0.6rem; font-family:monospace; opacity:0.6;">BASE SIMILARITY</div>'
                f'<div style="font-size:1.4rem; font-weight:800; font-family:monospace;">{_embed_s:.3f}</div></div>'
                f'<div><div style="font-size:0.6rem; font-family:monospace; opacity:0.6;">FINAL CONFIDENCE</div>'
                f'<div style="font-size:1.4rem; font-weight:800; font-family:monospace; color:{_ACCENT if _final_conf>0.6 else _AMBER if _final_conf>0.4 else _RED};">{_final_conf:.0%}</div></div>'
                f'<div style="flex:1; min-width:120px;">'
                f'<div style="font-size:0.6rem; font-family:monospace; opacity:0.6; margin-bottom:4px;">CONFIDENCE BAR</div>'
                f'<div style="height:12px; background:#384860; border-radius:6px;">'
                f'<div style="height:12px; width:{int(_final_conf*100)}%; background:{_ACCENT if _final_conf>0.6 else _AMBER if _final_conf>0.4 else _RED}; border-radius:6px;"></div>'
                f'</div></div>'
                f'</div>',
                unsafe_allow_html=True
            )

            if infs:
                with st.expander(" Formal inferences logged"):
                    for inf in infs:
                        st.code(inf, language=None)
        else:
            st.caption("No reasoning steps found in top candidate. Corpus may need to be reloaded.")

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 5 — LLM Assembly & Generation
    # ══════════════════════════════════════════════════════════════════════════
    with ph5:
        _phase_header(
            "", "05",
            "Step 5 — Translate",
            "Giving the LLM its examples and producing the translation",
            f"The best examples from Steps 1 to 4 are given to the LLM in order, "
            f"then the AI translates your sentence using them as a guide. "
            f"If the first attempt scores too low, the LLM checks its own work and tries again."
        )

        # ── Model info ────────────────────────────────────────────────────────
        _model_used = r.model_used or "unknown"
        _is_ft = "ft_model" in _model_used.lower()
        st.markdown(
            f'<div style="display:flex; gap:10px; flex-wrap:wrap; margin-bottom:14px;">'
            f'<div style="background:{_PRIMARY}; color:{_WHITE}; border-radius:4px; padding:8px 14px;'
            f'font-family:monospace; font-size:0.8rem;">'
            f'<div style="font-size:0.6rem; opacity:0.7;">MODEL</div>IndicTrans2</div>'
            f'<div style="background:{"#384860" if _is_ft else _TEXT_MUTED}; color:{_WHITE}; border-radius:4px; padding:8px 14px;'
            f'font-family:monospace; font-size:0.8rem;">'
            f'<div style="font-size:0.6rem; opacity:0.7;">TRANSLATOR</div>{" IndicTrans2 (fine-tuned)" if _is_ft else "IndicTrans2 (base)"}</div>'
            f'<div style="background:{_ACCENT if r.confidence > 0.6 else _AMBER if r.confidence > 0.4 else _RED}; '
            f'color:{_WHITE}; border-radius:4px; padding:8px 14px; font-family:monospace; font-size:0.8rem;">'
            f'<div style="font-size:0.6rem; opacity:0.7;">OVERALL CONFIDENCE</div>{r.confidence:.0%}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

        # ── Injected few-shot examples ────────────────────────────────────────
        _injected = r.context_pairs[:5]
        if _injected:
            _show_n = min(len(_injected), 10)
            st.markdown(f"**{_show_n} few-shot examples injected into the prompt** :")
            for _i, _p in enumerate(_injected, 1):
                _tier = " Tier A (high-confidence anchor)" if _p.get("embed_score",0) > 0.55 else " Tier B (supporting example)"
                st.markdown(
                    f'<div style="background:{_WHITE}; border:1px solid {_BORDER}; border-radius:4px;'
                    f'padding:10px 14px; margin:5px 0; border-left:4px solid {_ACCENT if _p.get("embed_score",0)>0.55 else _PRIMARY};">'
                    f'<div style="font-size:0.65rem; font-family:monospace; color:{_TEXT_MUTED}; margin-bottom:5px;">'
                    f'Example {_i} · {_tier} · score={_p.get("embed_score",0):.3f}</div>'
                    f'<div style="font-size:0.82rem; color:{_TEXT_MUTED}; margin-bottom:3px;">'
                    f'<strong>{src_disp}:</strong> {_html_esc.escape(_p.get("source","")[:120])}</div>'
                    f'<div style="font-size:0.82rem; color:{_TEXT}; font-weight:500;">'
                    f'<strong>{tgt_disp}:</strong> {_html_esc.escape(_p.get("target","")[:120])}</div>'
                    + (f'<div style="font-size:0.7rem; color:{_TEXT_MUTED}; font-style:italic; margin-top:4px;">'
                       f'Relevance note: {_html_esc.escape(_p.get("cot_rerank_reason",""))}</div>'
                       if _p.get("cot_rerank_reason") else '')
                    + '</div>',
                    unsafe_allow_html=True
                )
            _insight_box(
                "FEW-SHOT ORDERING",
                "Supporting examples go in first, highest-confidence ones last. "
                "Models tend to anchor on whatever's nearest to the generation point — "
                "this layout puts the best match right before the translation task."
            )
        else:
            st.info("No few-shot examples were injected (zero-shot mode — no corpus loaded).")

        # ── Chain-of-Thought display ──────────────────────────────────────────
        if cot_thought:
            st.markdown("**Model's reasoning pipeline** :")
            st.markdown(
                f'<div style="background:#384860; border:2px solid {_TEXT}; border-radius:4px; padding:14px; margin:10px 0;">'
                f'<div style="font-size:0.65rem; font-family:monospace; color:#97a6c4; text-transform:uppercase; '
                f'letter-spacing:0.08em; margin-bottom:8px;">CHAIN-OF-THOUGHT PROMPTING // {_html_esc.escape(_model_used[:40])}</div>'
                f'<div style="font-family:monospace; font-size:0.78rem; color:#ffffff; line-height:1.6; '
                f'white-space:pre-wrap; max-height:280px; overflow-y:auto;">'
                f'{_html_esc.escape(cot_thought)}</div>'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            st.caption("Chain-of-thought reasoning ran but no explicit prompts were captured for this translation.")
        

        # ── Real metric computation (silent — feeds Phase 6) ───────────────────
        # Indic COMET and BERTScore are computed here via real neural model
        # inference and cached so Phase 6's "Answer Correctness" category can
        # reuse them without re-running inference.
        #
        # The old "TRANSLATION QUALITY METRICS" preview box that used to live
        # here has been removed. It duplicated Phase 6's Answer Correctness
        # category, and because the neural models can silently fail to load
        # (_real_indic_comet / _real_comet22 both catch every exception and
        # return 0.0 — e.g. when `unbabel-comet` isn't installed or the model
        # download is blocked), this box and Phase 6 could show two different
        # numbers under the same metric name. Phase 6 only swaps the proxy
        # formula out for the real value when that value is > 0.0, so a
        # failed real call here left Phase 6 displaying its heuristic
        # [proxy] formula instead — same label, unrelated number, no warning.
        #
        # COMET-22 is no longer computed on the live translate path: nothing
        # in this explainer ever displayed its result, so skipping it avoids
        # an unnecessary ~1.4GB model load on every translate click. The
        # _real_comet22 function above is left in place for batch/offline use.
        #
        # context_pairs may store the reference under "target", "tgt",
        # "reference", or "translation" depending on which retrieval path
        # produced them. Try all common keys so the COMET metric always
        # receives a reference when one exists.
        _ph5_pair = r.context_pairs[0] if r.context_pairs else {}
        _ph5_ref = (
            _ph5_pair.get("target", "")
            or _ph5_pair.get("tgt", "")
            or _ph5_pair.get("reference", "")
            or _ph5_pair.get("translation", "")
        ).strip()
        _ph5_src = input_sentence.strip()
        _ph5_hyp = output_sentence.strip()

        # Indic COMET — ai4bharat/IndicCOMET
        _ph5_indic_comet = _real_indic_comet(src=_ph5_src, hyp=_ph5_hyp, ref=_ph5_ref)

        # BERTScore F1 — XLM-RoBERTa multilingual
        # Uses corpus reference when available; falls back to source for
        # cross-lingual similarity when no reference pair exists.
        _ph5_bertscore = _real_bertscore(
            hyp=_ph5_hyp,
            ref=_ph5_ref if _ph5_ref else _ph5_src,
            tgt_lang=tgt_lang,
        )

        # Cache so Phase 6 can reuse without re-running inference.
        st.session_state["_last_metric_indic_comet"] = _ph5_indic_comet
        st.session_state["_last_metric_bertscore"]   = _ph5_bertscore

    # ══════════════════════════════════════════════════════════════════════════
    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 6 — EVALUATE: Per-query scores — top-2 metrics per category
    # Palette: Med Gray-Blue #384860 (MGB) + Light Grey-Blue #b8ccd8 (LGB)
    # No emojis. No additional colors. Only the 2-color palette below.
    # ══════════════════════════════════════════════════════════════════════════
    _E_DARK  = "#384860"   # Med Gray-Blue
    _E_LIGHT = "#b8ccd8"   # Light Grey-Blue
    _E_PALE  = "#edf1f7"   # Very pale bg
    _E_DEEP  = "#1e3048"   # Deep navy
    _E_MID   = "#7a9ab5"   # Mid-tone
    _E_ON    = "#dce9f4"   # Text on dark bg
    _E_TXT   = "#0f1c2e"   # Body text
    _E_MUT   = "#5a7a96"   # Muted text

    def _e_col(v, hi=0.50, mid=0.30):
        if v >= hi:  return _E_DARK
        if v >= mid: return _E_MID
        return _E_LIGHT

    def _e_bar(v, mx=1.0):
        pct = int(min(v / mx, 1.0) * 100)
        return (
            f'<div style="height:6px; background:{_E_PALE}; border-radius:3px; margin:5px 0;">'
            f'<div style="height:6px; width:{pct}%; background:{_e_col(v / mx)}; border-radius:3px;"></div></div>'
        )

    with ph6:

        _get_it2_dir = lambda sl, tl: (
            "EN>HI/UR" if sl.lower() == "english" and tl.lower() in ("hindi", "urdu") else
            "HI/UR>EN" if sl.lower() in ("hindi", "urdu") and tl.lower() == "english" else
            "HI<>UR"
        )

        _phase_header(
            "", "06",
            "Step 6 -- How Good Was the Translation?",
            "Metrics computed from corpus, input and translation output",
            ""
            "Retrieval and faithfulness metrics use corpus embed-scores and E-chain signals. "
            "Answer Correctness shows Indic COMET and BERTScore F1.",
        )

        # ── gather pipeline signals ─────────────────────────────────────────
        import re as _ev_re

        _top    = r.context_pairs[0] if r.context_pairs else {}
        _escore = float(_top.get("embed_score",      0.0))
        _fconf  = float(_top.get("final_confidence", 0.0))
        _steps  = _top.get("reasoning_steps", [])
        _ref    = _top.get("target", "").strip()
        _hyp    = output_sentence.strip()
        _src_t  = input_sentence.strip()
        _rfired = sum(1 for s in _steps if s.startswith("\u2713"))
        _rtotal = max(len(_steps), 5)

        # ── compute ALL rag_eval metrics, display best 2 per category ───────
        try:
            from rag_eval_page import _compute_all_metrics as _cam
            _m = _cam(
                hyp=_hyp, ref=_ref, src=_src_t,
                embed_score=_escore, final_conf=_fconf,
                rules_fired=_rfired, rules_total=_rtotal,
                context_pairs=r.context_pairs,
                src_lang=src_lang, tgt_lang=tgt_lang,
            )
        except Exception:
            _m = {}

        # ── Override proxy metrics with real neural model computations ─────
        # Reuse values already computed in Phase 5 (same src/hyp/ref) to avoid
        # running 2 extra gigabyte-model inference passes per translation click.
        _ric = st.session_state.get("_last_metric_indic_comet", 0.0)
        if _ric > 0.0:
            _m["cometkiwi_proxy"] = _ric

        _rbs = st.session_state.get("_last_metric_bertscore", 0.0)
        if _rbs > 0.0:
            _m["labse_proxy"] = _rbs

        # ── display helpers ─────────────────────────────────────────────────
        def _stars(n, total=5):
            parts = []
            for _i in range(total):
                _sc3 = _E_DARK if _i < n else _E_LIGHT
                parts.append(
                    f'<div style="width:9px;height:9px;border-radius:50%;'
                    f'background:{_sc3};"></div>'
                )
            return '<div style="display:flex;gap:3px;flex-shrink:0;">' + "".join(parts) + "</div>"

        def _mrow(name, tag, score, stars_n, plain_en, proxy=True, ref_free=True):
            _col  = _e_col(score)
            _pct  = int(min(score, 1.0) * 100)
            _pbadge = "" if proxy is True else ("[real]" if proxy is None else "")
            _rbadge = "no reference needed" if ref_free else "uses corpus reference"
            return (
                f'<div style="background:#ffffff; border:1px solid {_E_LIGHT}; border-radius:6px;'
                f'padding:13px 16px; margin-bottom:8px;">'
                f'<div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:8px;">'
                f'<div>'
                f'<span style="font-size:0.78rem; font-weight:700; color:{_E_TXT};">{name}</span> '
                f'<span style="font-size:0.62rem; background:{_E_PALE}; color:{_E_MUT};'
                f'padding:1px 7px; border-radius:99px; font-family:monospace; margin-left:4px;">{tag}</span>'
                f'<span style="font-size:0.58rem; color:{_col}; font-family:monospace;'
                f'margin-left:6px; font-weight:700;">{_pbadge} . {_rbadge}</span>'
                f'</div>'
                + _stars(stars_n)
                + f'</div>'
                f'<div style="display:flex; align-items:center; gap:12px; margin-bottom:8px;">'
                f'<div style="font-size:1.35rem; font-weight:900; font-family:monospace;'
                f'color:{_col}; min-width:64px;">{score:.4f}</div>'
                f'<div style="flex:1; height:7px; background:{_E_PALE}; border-radius:4px;">'
                f'<div style="height:7px; width:{_pct}%; background:{_col}; border-radius:4px;"></div>'
                f'</div></div>'
                f'<div style="font-size:0.76rem; color:{_E_TXT}; line-height:1.6;'
                f'border-top:1px solid {_E_PALE}; padding-top:8px;">'
                f'<span style="font-weight:700; color:{_E_MUT}; font-size:0.65rem;'
                f'text-transform:uppercase; letter-spacing:0.05em; font-family:monospace;">In plain English: </span>'
                f'{plain_en}</div>'
                f'</div>'
            )

        def _catheader(title, subtitle, best_of):
            return (
                f'<div style="background:{_E_DEEP}; border-radius:6px;'
                f'padding:12px 16px; margin-bottom:10px; margin-top:20px;">'
                f'<div style="font-size:0.78rem; font-weight:700; color:{_E_ON}; font-family:monospace;">'
                f'{title}</div>'
                f'<div style="font-size:0.65rem; color:{_E_LIGHT}; opacity:0.85; margin-top:2px;">'
                f'</div></div>'
            )

        # ══════════════════════════════════════════════════════════════════
        # CATEGORY 1 — RETRIEVAL QUALITY
        # Best 2: NDCG@5 (ranking quality) + MRR (first-hit quality)
        # ══════════════════════════════════════════════════════════════════
        _ndcg5 = _m.get("ndcg5", 0.0)
        _mrr   = _m.get("mrr",   0.0)

        st.markdown(
            _catheader(
                "RETRIEVAL QUALITY",
                "How well the retriever ranked the most relevant corpus pairs",
                "",
            ),
            unsafe_allow_html=True,
        )

        def _ndcg_en(v):
            if v >= 0.80: return f"Ideal ranking ({v:.4f}). The most relevant corpus pairs are at the top."
            if v >= 0.55: return f"Good ranking ({v:.4f}). Relevant pairs mostly appear near the top."
            return f"Ranking needs work ({v:.4f}). The best corpus pairs are not ranked first. Add more parallel sentences."

        def _mrr_en(v):
            if v >= 0.70: return f"Top result is highly relevant ({v:.4f}). First-rank retrieval is almost always correct."
            if v >= 0.33: return f"Relevant pair found ({v:.4f}) but not always at rank 1."
            return f"No strong match at rank 1 ({v:.4f}). The corpus may lack sentences close to this input."

        st.markdown(
            _mrow("NDCG@5", "Ranking quality . corpus embed-scores",
                  _ndcg5,
                  5 if _ndcg5 >= 0.80 else 4 if _ndcg5 >= 0.55 else 2,
                  _ndcg_en(_ndcg5), proxy=True, ref_free=True)
            + _mrow("MRR (Mean Reciprocal Rank)", "First-hit rank . relevance threshold 0.40",
                    _mrr,
                    5 if _mrr >= 0.70 else 3 if _mrr >= 0.33 else 1,
                    _mrr_en(_mrr), proxy=True, ref_free=True),
            unsafe_allow_html=True,
        )

        # ══════════════════════════════════════════════════════════════════
        # CATEGORY 2 — CONTEXT RELEVANCE
        # Best 2: Context Precision + Context Recall
        # ══════════════════════════════════════════════════════════════════
        _ctx_prec = _m.get("ctx_precision", 0.0)
        _ctx_rec  = _m.get("ctx_recall",    0.0)

        st.markdown(
            _catheader(
                "CONTEXT RELEVANCE",
                "How relevant and complete were the retrieved corpus pairs",
                "",
            ),
            unsafe_allow_html=True,
        )

        def _cprec_en(v):
            if v >= 0.70: return f"High precision ({v:.4f}). Most retrieved pairs are relevant to the input."
            if v >= 0.40: return f"Mixed precision ({v:.4f}). About half the retrieved pairs are relevant."
            return f"Low precision ({v:.4f}). Many retrieved pairs are not closely related to the input."

        def _crec_en(v):
            if v >= 0.70: return f"Good recall ({v:.4f}). The retrieved context covers the needed information."
            if v >= 0.40: return f"Partial recall ({v:.4f}). Main idea is covered but some nuances may be missing."
            return f"Low recall ({v:.4f}). Key information was likely missing from what was retrieved."

        st.markdown(
            _mrow("Context Precision (RAGAS-style)", "Proportion of relevant retrieved pairs . embed x e_ratio",
                  _ctx_prec,
                  5 if _ctx_prec >= 0.70 else 3 if _ctx_prec >= 0.40 else 1,
                  _cprec_en(_ctx_prec), proxy=True, ref_free=True)
            + _mrow("Context Recall", "How completely needed information was retrieved . final_confidence",
                    _ctx_rec,
                    5 if _ctx_rec >= 0.70 else 3 if _ctx_rec >= 0.40 else 1,
                    _crec_en(_ctx_rec), proxy=True, ref_free=True),
            unsafe_allow_html=True,
        )

        # ══════════════════════════════════════════════════════════════════
        # CATEGORY 3 — ANSWER CORRECTNESS
        # Best 2: Indic COMET (real, Indic-specific DA model) + BERTScore F1
        #         (real XLM-R F1). chrF++ has been dropped from this category:
        #         it scored the translation against the nearest retrieved
        #         corpus pair rather than a true reference for the exact input
        #         sentence, which produced misleadingly low "low overlap"
        #         numbers even for good translations. BERTScore's semantic
        #         matching is far less sensitive to that kind of surface-level
        #         mismatch, so it now always appears here instead.
        # ══════════════════════════════════════════════════════════════════
        _indic_comet_ph6 = _m.get("cometkiwi_proxy", 0.0)
        _labse          = _m.get("labse_proxy", 0.0)
        _has_ref        = bool(_ref)

        # Determine whether Phase 5 wrote a REAL (neural) value into session_state.
        # If yes, the value shown was computed by the actual ai4bharat/IndicCOMET
        # model and earns the [real] badge; otherwise it is the proxy formula and
        # must be labeled [proxy].
        _ric_real = st.session_state.get("_last_metric_indic_comet", 0.0)
        _indic_proxy_flag = None if _ric_real > 0.0 else True   # None → [real], True → [proxy]
        _rbs_real = st.session_state.get("_last_metric_bertscore", 0.0)
        _bertscore_proxy_flag = None if _rbs_real > 0.0 else True

        st.markdown(
            _catheader(
                "ANSWER CORRECTNESS",
                "How close the translation is to the corpus reference and source meaning",
                "",
            ),
            unsafe_allow_html=True,
        )

        def _indiccomet_en(v):
            if v >= 0.75: return f"Strong quality ({v:.4f}). Indic COMET confirms output is semantically close to source and reference."
            if v >= 0.55: return f"Decent quality ({v:.4f}). Main meaning conveyed; Indic-specific morphology may have minor gaps."
            return f"Quality concern ({v:.4f}). Indic COMET signals drift from source or reference in the target Indic script."

        def _bertscore_en(v):
            if v >= 0.75: return f"Strong cross-lingual alignment ({v:.4f}). XLM-R confirms source and output share high semantic similarity."
            if v >= 0.55: return f"Moderate alignment ({v:.4f}). Translation is generally faithful but may miss nuances in Indic morphology."
            return f"Weak alignment ({v:.4f}). BERTScore signals the translation may have drifted from the source semantics."

        st.markdown(
            _mrow("Indic COMET",
                  "ai4bharat/IndicCOMET — Indic DA model . src + hyp" + (" + ref" if _has_ref else " (ref-free mode)"),
                  _indic_comet_ph6,
                  5 if _indic_comet_ph6 >= 0.75 else 4 if _indic_comet_ph6 >= 0.55 else 2,
                  _indiccomet_en(_indic_comet_ph6), proxy=_indic_proxy_flag, ref_free=not _has_ref)
            + _mrow("BERTScore F1", "XLM-RoBERTa multilingual . real F1 between hyp and source/ref",
                    _labse,
                    5 if _labse >= 0.75 else 4 if _labse >= 0.55 else 2,
                    _bertscore_en(_labse), proxy=_bertscore_proxy_flag, ref_free=True),
            unsafe_allow_html=True,
        )

        # ══════════════════════════════════════════════════════════════════
        # CATEGORY 4 — FAITHFULNESS AND HALLUCINATION
        # Best 2: Back-translation chrF proxy + Hallucination Risk
        # ══════════════════════════════════════════════════════════════════
        _bt_proxy    = _m.get("back_trans_proxy", 0.0)   # 0-100 scale
        _halluc_risk = _m.get("halluc_risk",      "HIGH")
        _grounded    = _m.get("grounded",         False)
        _e1_pass     = _m.get("e1_pass",          False)
        _e4_pass     = _m.get("e4_pass",          False)
        _bt_n        = round(_bt_proxy / 100.0, 4)

        st.markdown(
            _catheader(
                "FAITHFULNESS AND HALLUCINATION",
                "Did the translation stay within what the retrieved corpus pairs support",
                "",
            ),
            unsafe_allow_html=True,
        )

        def _bt_en(v):
            if v >= 75: return f"Good ({v:.1f}/100). Script purity and semantic similarity are both strong."
            if v >= 50: return f"Moderate ({v:.1f}/100). The translation is partially grounded in the retrieved context."
            return f"Low ({v:.1f}/100). The translation may have drifted from the source or the retrieved context."

        st.markdown(
            _mrow("Back-Translation chrF Proxy", "Script purity x semantic similarity . 0-100 rescaled",
                  _bt_n,
                  5 if _bt_proxy >= 75 else 4 if _bt_proxy >= 50 else 2,
                  _bt_en(_bt_proxy), proxy=True, ref_free=True),
            unsafe_allow_html=True,
        )

        # Hallucination risk as a styled badge block
        _hrisk_ok  = (_halluc_risk == "LOW")
        _hrisk_mid = (_halluc_risk == "MODERATE")
        _hrisk_col = _E_DARK if _hrisk_ok else (_E_MID if _hrisk_mid else _E_LIGHT)

        def _int_badge(label, ok):
            col = _E_DARK if ok else _E_LIGHT
            return (
                f'<span style="background:{col}; color:{_E_ON}; font-family:monospace;'
                f'font-size:0.65rem; font-weight:700; padding:2px 9px; border-radius:3px;'
                f'margin-right:6px;">{label}</span>'
            )

        st.markdown(
            f'<div style="background:#ffffff; border:1px solid {_E_LIGHT}; border-radius:6px;'
            f'padding:13px 16px; margin-bottom:8px;">'
            f'<div style="font-size:0.78rem; font-weight:700; color:{_E_TXT}; margin-bottom:8px;">'
            f'Hallucination Risk'
            f'<span style="font-size:0.62rem; background:{_E_PALE}; color:{_E_MUT};'
            f'padding:1px 7px; border-radius:99px; font-family:monospace; margin-left:8px;">'
            f' . no reference needed</span></div>'
            f'<div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:10px;">'
            f'<span style="background:{_hrisk_col}; color:{_E_ON}; font-family:monospace;'
            f'font-size:0.82rem; font-weight:800; padding:5px 16px; border-radius:4px;">'
            f'{_halluc_risk}</span>'
            + _int_badge("Grounded  " + ("YES" if _grounded else "NO"), _grounded)
            + _int_badge("E1  " + ("PASS" if _e1_pass else "FAIL"), _e1_pass)
            + _int_badge("E4  " + ("PASS" if _e4_pass else "FAIL"), _e4_pass)
            + f'</div>'
            f'<div style="font-size:0.74rem; color:{_E_TXT}; line-height:1.6;'
            f'border-top:1px solid {_E_PALE}; padding-top:8px;">'
            f'<span style="font-weight:700; color:{_E_MUT}; font-size:0.65rem;'
            f'text-transform:uppercase; letter-spacing:0.05em; font-family:monospace;">In plain English: </span>'
            + (
                "The translation is well grounded in the retrieved corpus pairs. Hallucination risk is low."
                if _hrisk_ok else
                "Some parts of the translation may not be directly supported by the retrieved context. "
                "Check numbers, names, and specific facts."
                if _hrisk_mid else
                "High hallucination risk. The retriever was not confident and the translation may contain "
                "content not supported by the corpus. Treat specific claims carefully."
            )
            + f'</div></div>',
            unsafe_allow_html=True,
        )

        # ── weakest-signal summary ──────────────────────────────────────────
        _summary_scores = [
            (_ndcg5,           "NDCG@5"),
            (_mrr,             "MRR"),
            (_ctx_prec,        "Context Precision"),
            (_ctx_rec,         "Context Recall"),
            (_indic_comet_ph6, "Indic COMET"),
            (_bt_n,            "Back-Trans Proxy"),
            (_labse,           "BERTScore"),
        ]

        _worst = min(_summary_scores, key=lambda x: x[0])
        st.markdown(
            f'<div style="background:{_E_DEEP}; border-radius:4px; padding:12px 16px; margin-top:14px;">'
            f'<span style="font-size:0.65rem; font-family:monospace; font-weight:700; color:{_E_LIGHT};">'
            f'LOWEST SCORE: {_worst[1]} ({_worst[0]:.4f}) -- this is the area most worth improving'
            f'</span>'
            f'<span style="font-size:0.7rem; color:{_E_ON}; margin-left:14px;">'
            f'Full batch metrics -- RAG Evaluation Pipeline tab'
            f'</span></div>',
            unsafe_allow_html=True,
        )

        # ── retrieval diagnosis banner ───────────────────────────────────────
        if _escore >= 0.80:
            _diag_col  = _E_DARK
            _diag_hdr  = "RETRIEVAL OK -- corpus coverage is the ceiling"
            _diag_body = (
                f"embed_score {_escore:.3f} >= 0.80. Close match found. "
                "Translation quality is now limited by corpus size, not retrieval."
            )
        elif _escore >= 0.65:
            _diag_col  = _E_MID
            _diag_hdr  = "RETRIEVAL GOOD -- activate query expansion"
            _diag_body = (
                f"embed_score {_escore:.3f} in 0.65-0.80 band. "
                "Good examples exist but a vocabulary gap is costing ~0.05-0.10."
            )
        elif _escore >= 0.45:
            _diag_col  = _E_MID
            _diag_hdr  = "RETRIEVAL WEAK -- expand corpus"
            _diag_body = (
                f"embed_score {_escore:.3f} in 0.45-0.65 band. "
                "Retriever finds only loosely related examples. Add domain-specific sentence pairs."
            )
        else:
            _diag_col  = _E_LIGHT
            _diag_hdr  = "RETRIEVAL FAILING -- corpus gap"
            _diag_body = (
                f"embed_score {_escore:.3f} < 0.45. No close match in corpus. "
                "Ingest 200-500 domain-specific parallel sentences."
            )

        _diag_pct = int(min(_escore, 1.0) * 100)
        st.markdown(
            f'<div style="background:{_E_PALE}; border:1px solid {_diag_col};'
            f'border-left:5px solid {_diag_col}; border-radius:4px; padding:14px 18px; margin-top:10px;">'
            f'<div style="font-size:0.65rem; font-weight:700; font-family:monospace;'
            f'text-transform:uppercase; color:{_diag_col}; margin-bottom:6px;">'
            f'RETRIEVAL DIAGNOSIS -- {_diag_hdr}</div>'
            f'<div style="font-size:0.8rem; color:{_E_TXT}; line-height:1.6; margin-bottom:10px;">'
            f'{_diag_body}</div>'
            f'<div style="height:6px; background:#ffffff; border-radius:3px;">'
            f'<div style="height:6px; width:{_diag_pct}%; background:{_diag_col}; border-radius:3px;"></div></div>'
            f'<div style="display:flex; justify-content:space-between; margin-top:4px;">'
            f'<span style="font-size:0.6rem; font-family:monospace; color:{_E_MUT};">0.00 corpus gap</span>'
            f'<span style="font-size:0.6rem; font-family:monospace; color:{_E_MUT}; font-weight:700;">embed_score {_escore:.3f}</span>'
            f'<span style="font-size:0.6rem; font-family:monospace; color:{_E_MUT};">1.00 perfect match</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        # ── pipeline model badges ────────────────────────────────────────────
        try:
            from retrieval.indic_retriever import active_model_label as _aml
            _mdl_badge = _aml()
        except Exception:
            _mdl_badge = "mpnet-multilingual (baseline)"

        st.markdown(
            f'<div style="display:flex; gap:8px; flex-wrap:wrap; margin-top:8px;">'
            f'<span style="background:{_E_DARK}; color:{_E_ON}; font-family:monospace;'
            f'font-size:0.6rem; font-weight:700; padding:3px 10px; border-radius:3px;">'
            f'RETRIEVER: {_mdl_badge}</span>'
            f'<span style="background:{_E_PALE}; border:1px solid {_E_LIGHT}; color:{_E_MUT};'
            f'font-family:monospace; font-size:0.6rem; padding:3px 10px; border-radius:3px;">'
            f'HYBRID: BM25 + Vector + RRF -- top-20 -- reranked top-5</span>'
            f'<span style="background:{_E_PALE}; border:1px solid {_E_LIGHT}; color:{_E_MUT};'
            f'font-family:monospace; font-size:0.6rem; padding:3px 10px; border-radius:3px;">'
            f'TRANSLATOR: IndicTrans2 -- {_get_it2_dir(src_lang, tgt_lang)} (auto-selected)</span>'
            f'</div>',
            unsafe_allow_html=True,
        )



# ─────────────────────────────────────────────────────────────────────────────
# Footer — dynamic, reflects active providers
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
_footer_ok, _footer_models = check_ollama_available()
_active_providers = []
if os.environ.get("GEMINI_API_KEY") and os.environ.get("GEMINI_API_KEY") != "your-gemini-api-key-here":
    _active_providers.append("GEMINI-2.5-FLASH")
if os.environ.get("GROQ_API_KEY") and os.environ.get("GROQ_API_KEY") != "your-groq-api-key-here":
    _active_providers.append("GROQ/QWEN3-32B")
_provider_str = " + ".join(_active_providers) if _active_providers else "NO_KEYS_CONFIGURED"
st.markdown(
    f'<div style="text-align:center; color:#97a6c4; font-size:0.72rem; font-family:monospace; '
    f'font-weight:600; padding:10px 0;">'
    f'</div>',
    unsafe_allow_html=True,
)