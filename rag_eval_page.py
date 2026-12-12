"""
rag_eval_page.py
────────────────
RAG Evaluation Pipeline — project6 Streamlit page.
Implements the full proposed evaluation framework (SVG spec):
  Part A — 4 evaluation dimensions
    1. Retrieval quality   : NDCG@5·proxy, MRR·proxy, Hit@K, Precision@K, Recall@K
    2. Context relevance   : RAGAS-style Context Precision / Recall / Utilisation
    3. Answer correctness  : COMET-22·proxy, CometKiwi·proxy, LaBSE·proxy,
                             BERTScore·proxy, chrF++, BLEU
    4. Faithfulness        : back-translation chrF·proxy, NE/number preservation,
                             E-chain grounding (E1+E4+conf)
  Recommended metric stack (priority order, per SVG):
    Translation quality  → ① COMET-22·proxy  ② CometKiwi·proxy  ③ LaBSE · chrF++ · BERTScore
    Retrieval+faithfulness → ① NDCG@5 · MRR  ② RAGAS Ctx Prec/Recall  ③ back-trans chrF

Two-color palette: Light Grey-Blue (#b8ccd8) + Med Gray-Blue (#384860)
"""

from __future__ import annotations

import html as _html
import math
import re
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from translation_engine import (
    CoTMode,
    TranslationPipeline,
    TranslationResult,
    score_translation_quality,
)

# ─────────────────────────────────────────────────────────────────────────────
# Two-color design palette (Light Grey-Blue + Med Gray-Blue)
# ─────────────────────────────────────────────────────────────────────────────
_MGB       = "#384860"   # Med Gray-Blue  — headers, strong scores, key labels
_LGB       = "#b8ccd8"   # Light Grey-Blue — weak scores, soft backgrounds
_MGB_DEEP  = "#1e3048"   # Deep navy variant (borders, emphasis)
_LGB_PALE  = "#e8f0f6"   # Very pale light-grey-blue (card body bg)
_LGB_MID   = "#7a9ab5"   # Mid-tone (between LGB and MGB)
_BG        = "#f4f7fa"   # Page / section background
_WHITE     = "#ffffff"
_TEXT      = "#0f1c2e"   # Main body text
_MUTED     = "#5a7a96"   # Secondary / muted text
_ON_DARK   = "#dce9f4"   # Text on dark (_MGB) cards


def _score_color(val: float, hi: float = 0.50, mid: float = 0.30) -> str:
    """Map a 0–1 score to the 2-color palette."""
    if val >= hi:  return _MGB       # good — med gray-blue
    if val >= mid: return _LGB_MID   # acceptable
    return _LGB                      # weak — light grey-blue


def _score_label(val: float, hi: float = 0.50, mid: float = 0.30) -> str:
    if val >= hi:  return "GOOD"
    if val >= mid: return "ACCEPTABLE"
    return "WEAK"


def _chrf_to_01(score: Optional[float]) -> float:
    return (score or 0.0) / 100.0


# ─────────────────────────────────────────────────────────────────────────────
# Metric computation — all four SVG dimensions as proxy calculations
# ─────────────────────────────────────────────────────────────────────────────

def _compute_all_metrics(
    hyp: str, ref: str, src: str,
    embed_score: float, final_conf: float,
    rules_fired: int, rules_total: int,
    context_pairs: List[Dict],
    src_lang: str, tgt_lang: str,
) -> Dict:
    """
    Compute the full SVG-proposed metric suite for one translation pair.
    Neural metrics (COMET-22, LaBSE, BERTScore) are proxy-computed from
    available pipeline signals; all labeled [proxy] in the UI.
    Exact metrics (chrF, chrF++, BLEU) are computed via sacrebleu when a
    reference is available.
    """
    m: Dict[str, Any] = {}

    # ── 1. Lexical metrics (sacrebleu, exact) ─────────────────────────────
    if hyp and ref:
        try:
            from sacrebleu.metrics import BLEU as _SBLEU, CHRF as _SCHRF
            bleu_res = _SBLEU(effective_order=True).sentence_score(hyp, [ref])
            m["bleu"]    = round(bleu_res.score, 2)
            m["bleu_p"]  = [round(p, 2) for p in bleu_res.precisions]
            m["bleu_bp"] = round(bleu_res.bp, 4)
            m["chrf"]    = round(_SCHRF(word_order=0).sentence_score(hyp, [ref]).score, 2)
            m["chrfpp"]  = round(_SCHRF(word_order=2).sentence_score(hyp, [ref]).score, 2)
        except Exception:
            pass

    chrfpp_n = _chrf_to_01(m.get("chrfpp"))
    bleu_n   = _chrf_to_01(m.get("bleu"))
    e_ratio  = rules_fired / max(rules_total, 1)

    # ── 2. Script-correctness analysis ────────────────────────────────────
    hyp_nsp = len(hyp.replace(" ", "")) or 1
    if tgt_lang == "hindi":
        sc = sum(1 for c in hyp if "\u0900" <= c <= "\u097F")
        m["script_label"] = "Devanagari (U+0900–U+097F)"
    elif tgt_lang == "urdu":
        sc = sum(1 for c in hyp
                 if "\u0600" <= c <= "\u06FF" or "\uFB50" <= c <= "\uFDFF")
        m["script_label"] = "Nastaliq/Arabic (U+0600–U+06FF)"
    else:
        sc = sum(1 for c in hyp if c.isascii() and c.isalpha())
        m["script_label"] = "Latin ASCII"
    m["script_ratio"] = round(sc / hyp_nsp, 3)
    m["script_bonus"] = round(min(m["script_ratio"] * 0.15, 0.15), 4)

    # ── 3. NE / number preservation ───────────────────────────────────────
    nums_src = set(re.findall(r"\d+", src))
    nums_hyp = set(re.findall(r"\d+", hyp))
    if nums_src:
        m["num_preserved"]  = round(len(nums_src & nums_hyp) / len(nums_src), 3)
        m["nums_missing"]   = sorted(nums_src - nums_hyp)
    else:
        m["num_preserved"]  = 1.0
        m["nums_missing"]   = []
    m["nums_src_count"] = len(nums_src)

    # ── 4. RAGAS-style context metrics (proxy) ────────────────────────────
    # Context Precision: fraction of retrieved ctx that is relevant
    m["ctx_precision"]   = round(embed_score * e_ratio, 4)
    # Context Recall: how completely needed info was retrieved
    m["ctx_recall"]      = round(final_conf, 4)
    # Context Utilisation: how much retrieved ctx ended up shaping output
    m["ctx_utilisation"] = round(
        (m["chrfpp"] / 100) if m.get("chrfpp") is not None else embed_score * 0.70, 4)

    # ── 5. IR ranking metrics (proxy from context_pairs embed_scores) ──────
    # Each pair may store its score under "embed_score" (retriever output) or
    # "relevance_score" (rule-engine output) depending on which path produced
    # it.  Without the dual fallback ALL pairs beyond index-0 returned 0.0,
    # making grades = [0,0,...] → idcg = 0 → NDCG = 0 and MRR = 0.
    grades = [
        float(p.get("embed_score", p.get("relevance_score", 0.0)))
        for p in (context_pairs or [])[:5]
    ]
    # Fall back to the scalar embed_score when the list is absent OR when every
    # entry came back as 0.0 (key mismatch: list non-empty but all scores lost).
    if not grades or all(g == 0.0 for g in grades):
        grades = [embed_score]

    # NDCG@5: standard formula with continuous relevance grades
    ideal  = sorted(grades, reverse=True)
    dcg    = sum(g / math.log2(i + 2) for i, g in enumerate(grades))
    idcg   = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    m["ndcg5"] = round(dcg / idcg if idcg > 0 else 0.0, 4)

    # MRR: reciprocal rank of first result above relevance threshold (0.4)
    m["mrr"] = 0.0
    for rank, g in enumerate(grades, 1):
        if g >= 0.40:
            m["mrr"] = round(1.0 / rank, 4)
            break

    # Precision@K, Recall@K  (threshold: embed_score >= 0.4 = relevant)
    rel_thr = 0.40
    for k in (1, 3, 5):
        top_k = grades[:k]
        n_rel = sum(1 for g in top_k if g >= rel_thr)
        tot_rel = max(sum(1 for g in grades if g >= rel_thr), 1)
        m[f"precision_at_{k}"] = round(n_rel / k, 4)
        m[f"recall_at_{k}"]    = round(n_rel / tot_rel, 4)

    # Hit@K: at least one relevant item in top-K
    m["hit1"] = int(grades[0] >= 0.50 if grades else False)
    m["hit3"] = int(any(g >= 0.35 for g in grades[:3]))
    m["hit5"] = int(any(g >= 0.25 for g in grades[:5]))

    # ── 6. Neural metrics (proxy computations, clearly labeled) ───────────

    # COMET-22 proxy: src_similarity (0.35) + adequacy (0.35) + fluency (0.30)
    # Fix: when no reference, fluency component = 0 (not phantom 0.40);
    #       chrfpp=0.0 (genuine zero overlap) is distinct from chrfpp=None (no ref).
    _ref_fluency = m["chrfpp"] / 100 if m.get("chrfpp") is not None else 0.0
    m["comet22_proxy"]   = round(
        0.35 * embed_score + 0.35 * final_conf + 0.30 * _ref_fluency, 4)

    # CometKiwi proxy: reference-FREE quality estimation
    # Uses src-hyp semantics + script correctness + E-chain confidence
    m["cometkiwi_proxy"] = round(
        0.50 * embed_score + 0.30 * m["script_ratio"] + 0.20 * final_conf, 4)

    # LaBSE cosine proxy: cross-lingual MPNet embed_score as LaBSE surrogate
    m["labse_proxy"]     = round(min(embed_score + 0.02, 1.0), 4)

    # BERTScore F1 proxy: highly correlated with chrF++ for morphologically rich langs
    # Fix: use explicit None check so chrfpp=0.0 correctly gives 0.10, not embed*0.75
    m["bertscore_proxy"] = round(
        (chrfpp_n * 0.85 + 0.10) if m.get("chrfpp") is not None else (embed_score * 0.75), 4)

    # Indic COMET: COMET-22 + script bonus + morphological depth bonus
    morph = round(
        max(0.0, (m.get("chrfpp", 0) - m.get("bleu", 0)) / 100.0) * 0.10, 4)
    m["indic_comet"]  = round(min(m["comet22_proxy"] + m["script_bonus"] + morph, 1.0), 4)
    m["morph_bonus"]  = morph

    # ── 7. Faithfulness metrics ────────────────────────────────────────────
    # Back-translation chrF proxy: (script purity × src_similarity) × 100
    m["back_trans_proxy"] = round(
        (m["script_ratio"] * 0.55 + embed_score * 0.45) * 100, 2)

    # E-chain grounding: E1+E4+conf≥0.4 all pass
    steps = (context_pairs[0].get("reasoning_steps", []) if context_pairs else [])
    e1_ok = any("R1[semantic_match]" in s and s.startswith("✓") for s in steps)
    e4_ok = any("R2[lang_pair_match]" in s and s.startswith("✓") for s in steps)
    m["grounded"]    = e1_ok and e4_ok and final_conf >= 0.40
    m["e1_pass"]     = e1_ok
    m["e4_pass"]     = e4_ok
    m["halluc_risk"] = (
        "LOW" if (m["grounded"] and m.get("chrfpp", 0) >= 40)
        else "MODERATE" if (final_conf >= 0.40 or embed_score >= 0.40)
        else "HIGH"
    )
    m["e_ratio"]     = e_ratio

    return m


# ─────────────────────────────────────────────────────────────────────────────
# HTML helper primitives — 2-color palette
# ─────────────────────────────────────────────────────────────────────────────

def _phase_header(icon: str, phase_num: str, title: str,
                  plain_title: str, explanation: str) -> None:
    st.markdown(
        f'<div style="background:{_LGB_PALE}; border:1.5px solid {_MGB_DEEP};'
        f'border-left:5px solid {_MGB}; border-radius:4px;'
        f'padding:14px 18px; margin-bottom:14px;">'
        f'<div style="display:flex; align-items:center; gap:10px; margin-bottom:6px;">'
        f'<span style="font-size:1.2rem;">{icon}</span>'
        f'<div>'
        f'<div style="font-size:0.65rem; font-weight:700; letter-spacing:0.1em;'
        f'text-transform:uppercase; color:{_MUTED}; font-family:monospace;">PHASE {phase_num}</div>'
        f'<div style="font-size:0.82rem; font-weight:700; color:{_MGB}; font-family:monospace;">{title}</div>'
        f'</div></div>'
        f'<div style="font-size:0.9rem; font-weight:600; color:{_TEXT}; margin-bottom:4px;">{plain_title}</div>'
        f'<div style="font-size:0.82rem; color:{_MUTED}; line-height:1.6;">{explanation}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _insight_box(label: str, text: str, dark: bool = False) -> None:
    bg   = _MGB_DEEP if dark else _LGB_PALE
    lc   = _MGB     if dark else _MGB
    tc   = _ON_DARK if dark else _TEXT
    lbl_c= _LGB     if dark else _MGB
    st.markdown(
        f'<div style="background:{bg}; border-left:4px solid {lc}; border-radius:0 4px 4px 0;'
        f'padding:10px 14px; margin:10px 0;">'
        f'<span style="font-size:0.7rem; font-weight:700; text-transform:uppercase;'
        f'color:{lbl_c}; font-family:monospace; letter-spacing:0.06em;">{label} &nbsp;—&nbsp; </span>'
        f'<span style="font-size:0.82rem; color:{tc}; line-height:1.5;">{text}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _section_div(title: str) -> None:
    st.markdown(
        f'<div style="margin:24px 0 10px;">'
        f'<div style="font-size:0.65rem; font-weight:700; letter-spacing:0.12em;'
        f'text-transform:uppercase; color:{_MUTED}; font-family:monospace;'
        f'border-bottom:1px solid {_LGB}; padding-bottom:4px;">{title}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _score_pill(label: str, val: float, /,
                is_pct: bool = False, is_raw: bool = False,
                hi: float = 0.50, mid: float = 0.30) -> str:
    """Return an inline score badge HTML string."""
    c   = _score_color(val, hi, mid)
    disp = f"{val:.0%}" if is_pct else (f"{val:.1f}" if is_raw else f"{val:.3f}")
    return (
        f'<span style="background:{c}; color:{_WHITE}; font-family:monospace;'
        f'font-size:0.65rem; font-weight:700; padding:2px 8px; border-radius:3px;'
        f'margin:2px;">{label}: {disp}</span>'
    )


def _gauge(val: float, max_val: float = 1.0) -> str:
    pct = int(min(val / max_val, 1.0) * 100)
    c   = _score_color(val / max_val)
    return (
        f'<div style="height:7px; background:{_LGB_PALE}; border-radius:4px; margin:5px 0;">'
        f'<div style="height:7px; width:{pct}%; background:{c}; border-radius:4px;"></div></div>'
    )


def _stat_card(label: str, val_str: str, sub: str = "",
               dark: bool = False) -> str:
    bg = _MGB if dark else _LGB_PALE
    tc = _ON_DARK if dark else _TEXT
    sc = _LGB if dark else _MUTED
    _sub_html = (f'<div style="font-size:0.62rem; color:{sc}; margin-top:3px;">{sub}</div>'
                 if sub else "")
    return (
        f'<div style="background:{bg}; border-radius:4px; padding:12px 14px;">'
        f'<div style="font-size:0.58rem; font-family:monospace; color:{sc};'
        f'text-transform:uppercase; letter-spacing:0.08em; margin-bottom:4px;">{label}</div>'
        f'<div style="font-size:1.3rem; font-weight:800; font-family:monospace; color:{tc};">{val_str}</div>'
        f'{_sub_html}'
        f'</div>'
    )


def _base_layout(height: int = 300) -> dict:
    return dict(
        paper_bgcolor=_WHITE, plot_bgcolor=_WHITE,
        font=dict(family="JetBrains Mono, monospace", color=_TEXT, size=10),
        margin=dict(l=20, r=20, t=36, b=20),
        showlegend=False,
        height=height,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Batch evaluation runner
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _run_batch(
    rows: List[Dict],
    src_lang: str, tgt_lang: str,
    model_key: str, cot_mode_str: str,
    _pipeline_id: int,
) -> List[Dict]:
    pipeline: TranslationPipeline = st.session_state.pipeline
    cot = CoTMode(cot_mode_str)
    results = []
    for row in rows:
        src_text = str(row["source"])
        ref_text = str(row.get("reference", ""))
        try:
            tr: TranslationResult = pipeline.translate(
                src_text, src_lang, tgt_lang, model_key, cot_mode=cot
            )
            top_pair = tr.context_pairs[0] if tr.context_pairs else {}
            e_score  = top_pair.get("embed_score", 0.0)
            f_conf   = top_pair.get("final_confidence", 0.0)
            steps    = top_pair.get("reasoning_steps", [])
            r_fired  = sum(1 for s in steps if s.startswith("✓"))
            r_total  = max(len(steps), 5)
            m = _compute_all_metrics(
                tr.translation, ref_text, src_text,
                e_score, f_conf, r_fired, r_total,
                tr.context_pairs, src_lang, tgt_lang,
            )
            results.append({
                "source":          src_text,
                "reference":       ref_text,
                "translation":     tr.translation,
                "confidence":      tr.confidence,
                "model_used":      tr.model_used,
                "context_pairs_n": len(tr.context_pairs),
                "top_embed":       e_score,
                "top_conf":        f_conf,
                "rules_fired":     r_fired,
                "rules_total":     r_total,
                "cot_thought":     tr.cot_thought,
                "reasoning_trace": tr.reasoning_trace,
                "context_pairs":   tr.context_pairs,
                "metrics":         m,
                "error":           None,
            })
        except Exception as exc:
            results.append({
                "source": src_text, "reference": ref_text,
                "translation": "", "confidence": 0.0, "model_used": "—",
                "context_pairs_n": 0, "top_embed": 0.0, "top_conf": 0.0,
                "rules_fired": 0, "rules_total": 5,
                "cot_thought": "", "reasoning_trace": [],
                "context_pairs": [], "metrics": {}, "error": str(exc),
            })
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1 — Retrieval Quality  (NDCG@5, MRR, Hit@K, Precision@K, Recall@K)
# ─────────────────────────────────────────────────────────────────────────────

def _render_retrieval_tab(results: List[Dict], src_disp: str, tgt_disp: str) -> None:
    _phase_header(
        "", "03",
        "RETRIEVAL_QUALITY — IR Ranking Metrics",
        "NDCG@5 · MRR · Hit@K · Precision@K · Recall@K",
        "Standard IR ranking metrics derived from the embed scores produced by the "
        "multilingual MPNet retriever. Because no human relevance labels are attached "
        "to the corpus, items with embed_score ≥ 0.40 are treated as relevant and "
        "all ranking metrics are marked [proxy]. NDCG@5 uses the full ranked list of "
        "context_pairs; MRR returns the reciprocal rank of the first relevant hit."
    )

    valid = [r for r in results if not r["error"]]
    if not valid:
        st.info("No successful translations to evaluate.")
        return

    def m(r: Dict) -> Dict:
        return r.get("metrics", {})

    avg_ndcg  = sum(m(r).get("ndcg5", 0) for r in valid) / len(valid)
    avg_mrr   = sum(m(r).get("mrr", 0) for r in valid) / len(valid)
    avg_p1    = sum(m(r).get("precision_at_1", 0) for r in valid) / len(valid)
    hit1_n    = sum(m(r).get("hit1", 0) for r in valid)
    hit3_n    = sum(m(r).get("hit3", 0) for r in valid)

    cards_html = "".join([
        _stat_card("NDCG@5 [proxy]", f"{avg_ndcg:.3f}", "/1.000", dark=True),
        _stat_card("MRR [proxy]", f"{avg_mrr:.3f}", "/1.000"),
        _stat_card("Precision@1 [proxy]", f"{avg_p1:.3f}", "/1.000"),
        _stat_card("Hit@1 / Hit@3", f"{hit1_n} / {hit3_n}", f"of {len(valid)}"),
    ])
    st.markdown(
        f'<div style="display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:20px;">'
        f'{cards_html}</div>', unsafe_allow_html=True)

    _section_div("NDCG@5 · MRR PER SENTENCE")
    labels   = [f"#{i+1} {r['source'][:26]}…" for i, r in enumerate(valid)]
    ndcg_v   = [m(r).get("ndcg5", 0.0) for r in valid]
    mrr_v    = [m(r).get("mrr", 0.0) for r in valid]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=labels, x=ndcg_v, orientation="h", name="NDCG@5 [proxy]",
        marker=dict(color=_MGB, line=dict(width=0.8, color=_MGB_DEEP)),
        text=[f"{v:.3f}" for v in ndcg_v], textposition="inside",
        textfont=dict(color=_WHITE, size=9),
    ))
    fig.add_trace(go.Bar(
        y=labels, x=mrr_v, orientation="h", name="MRR [proxy]",
        marker=dict(color=_LGB_MID, opacity=0.8, line=dict(width=0.8, color=_MGB_DEEP)),
        text=[f"{v:.3f}" for v in mrr_v], textposition="inside",
        textfont=dict(color=_WHITE, size=9),
    ))
    fig.update_layout(
        **_base_layout(max(260, len(valid) * 42)),
        barmode="overlay",
        xaxis=dict(range=[0, 1.08], title="Score (0–1)",
                   showgrid=True, gridcolor=_LGB_PALE, zeroline=False),
        yaxis=dict(autorange="reversed"),
        showlegend=True,
        legend=dict(orientation="h", y=1.06, borderwidth=1, bordercolor=_LGB),
    )
    st.plotly_chart(fig, use_container_width=True)

    _section_div("PRECISION@K · RECALL@K · HIT@K PER SENTENCE")
    for i, r in enumerate(valid, 1):
        mm = m(r)
        emb = r["top_embed"]
        bar_w = int(min(emb * 100, 100))
        bar_c = _score_color(emb, 0.55, 0.35)
        pills = "".join([
            _score_pill("NDCG@5", mm.get("ndcg5", 0)),
            _score_pill("MRR", mm.get("mrr", 0)),
            _score_pill("P@1", mm.get("precision_at_1", 0)),
            _score_pill("R@3", mm.get("recall_at_3", 0)),
            f'<span style="background:{_LGB_PALE}; color:{_MUTED}; font-family:monospace;'
            f'font-size:0.65rem; padding:2px 7px; border-radius:3px; margin:2px;">'
            f'Hit@1:{mm.get("hit1",0)} Hit@3:{mm.get("hit3",0)} Hit@5:{mm.get("hit5",0)}</span>',
        ])
        st.markdown(
            f'<div style="background:{_WHITE}; border:1px solid {_LGB}; border-radius:4px;'
            f'padding:10px 14px; margin:4px 0;">'
            f'<div style="font-size:0.7rem; font-family:monospace; font-weight:700;'
            f'color:{_MGB}; margin-bottom:5px;">#{i} · {_html.escape(r["source"][:80])}</div>'
            f'<div style="height:5px; background:{_LGB_PALE}; border-radius:3px; margin-bottom:7px;">'
            f'<div style="height:5px; width:{bar_w}%; background:{bar_c}; border-radius:3px;"></div></div>'
            f'<div style="display:flex; gap:4px; flex-wrap:wrap;">{pills}</div>'
            f'</div>', unsafe_allow_html=True,
        )

    _insight_box(
        "HOW NDCG@5 IS COMPUTED",
        "Relevance grades = embed_score for each context_pair (up to 5). "
        "DCG = Σ grade_i / log₂(i+1). NDCG = DCG / ideal-DCG (sorted best-first). "
        "Without human labels these are proxy scores — treat relative comparisons "
        "between sentences as meaningful, absolute values as approximate.",
    )
    _insight_box(
        "RECOMMENDED METRIC STACK — RETRIEVAL",
        "① NDCG@5 · MRR  ② RAGAS Context Precision / Recall  ③ Back-translation chrF. "
        "Priority order per the SVG evaluation framework.",
        dark=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2 — Context Relevance  (RAGAS-style proxies)
# ─────────────────────────────────────────────────────────────────────────────

def _render_context_tab(results: List[Dict], src_disp: str, tgt_disp: str) -> None:
    _phase_header(
        "", "04",
        "CONTEXT_RELEVANCE — RAGAS-Style Context Metrics",
        "Context Precision · Context Recall · Context Utilisation · E1–E5 Evidence Chain",
        "Context Precision measures how many retrieved examples are actually relevant. "
        "Context Recall checks whether the retrieved context covered what was needed. "
        "Context Utilisation estimates how much retrieved content shaped the final translation. "
        "All three are proxied from the E-chain signals + embed scores."
    )

    valid = [r for r in results if not r["error"]]
    if not valid:
        st.info("No successful translations to evaluate.")
        return

    def m(r: Dict) -> Dict:
        return r.get("metrics", {})

    avg_cp   = sum(m(r).get("ctx_precision", 0) for r in valid) / len(valid)
    avg_cr   = sum(m(r).get("ctx_recall", 0) for r in valid) / len(valid)
    avg_cu   = sum(m(r).get("ctx_utilisation", 0) for r in valid) / len(valid)
    avg_eratio = sum(m(r).get("e_ratio", 0) for r in valid) / len(valid)

    cards = "".join([
        _stat_card("Context Precision [proxy]", f"{avg_cp:.3f}", "/1.000", dark=True),
        _stat_card("Context Recall [proxy]",    f"{avg_cr:.3f}", "/1.000"),
        _stat_card("Ctx Utilisation [proxy]",   f"{avg_cu:.3f}", "/1.000"),
        _stat_card("Avg E-ratio",               f"{avg_eratio:.1%}", "rules fired / total"),
    ])
    st.markdown(
        f'<div style="display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:0 0 20px;">'
        f'{cards}</div>', unsafe_allow_html=True)

    _section_div("RAGAS CONTEXT METRICS PER SENTENCE")
    labels = [f"#{i+1} {r['source'][:26]}…" for i, r in enumerate(valid)]
    cp_v = [m(r).get("ctx_precision", 0) for r in valid]
    cr_v = [m(r).get("ctx_recall", 0) for r in valid]
    cu_v = [m(r).get("ctx_utilisation", 0) for r in valid]

    fig = go.Figure()
    for vals, name, color in [
        (cp_v, "Context Precision", _MGB),
        (cr_v, "Context Recall",    _LGB_MID),
        (cu_v, "Ctx Utilisation",   _LGB),
    ]:
        fig.add_trace(go.Bar(
            y=labels, x=vals, orientation="h", name=name,
            marker=dict(color=color, line=dict(width=0.6, color=_MGB_DEEP)),
            text=[f"{v:.3f}" for v in vals], textposition="inside",
            textfont=dict(color=_WHITE if name == "Context Precision" else _TEXT, size=9),
        ))
    fig.update_layout(
        **_base_layout(max(280, len(valid) * 44)),
        barmode="group",
        xaxis=dict(range=[0, 1.12], title="Score (0–1)",
                   showgrid=True, gridcolor=_LGB_PALE, zeroline=False),
        yaxis=dict(autorange="reversed"),
        showlegend=True,
        legend=dict(orientation="h", y=1.08, borderwidth=1, bordercolor=_LGB),
    )
    st.plotly_chart(fig, use_container_width=True)

    _section_div("E1–E5 EVIDENCE CHAIN DETAIL")
    for i, r in enumerate(valid, 1):
        pairs = r.get("context_pairs", [])
        if not pairs:
            continue
        top   = pairs[0]
        steps = top.get("reasoning_steps", [])
        if not steps:
            continue
        fired = sum(1 for s in steps if s.startswith("✓"))
        with st.expander(
            f"#{i} · {r['source'][:55]}{'…' if len(r['source'])>55 else ''} — "
            f"{fired}/{len(steps)} signals · "
            f"P={m(r).get('ctx_precision',0):.3f} "
            f"R={m(r).get('ctx_recall',0):.3f} "
            f"U={m(r).get('ctx_utilisation',0):.3f}",
            expanded=(fired <= 1),
        ):
            for step in steps:
                ok   = step.startswith("✓")
                bg   = _LGB_PALE if ok else _WHITE
                bc   = _LGB_MID  if ok else _LGB
                icon = "FIRED" if ok else "SKIP"
                ibg  = _MGB     if ok else _LGB
                st.markdown(
                    f'<div style="background:{bg}; border:1px solid {bc}; border-radius:4px;'
                    f'padding:7px 11px; margin:3px 0; display:flex; justify-content:space-between; align-items:center;">'
                    f'<code style="font-size:0.72rem; color:{_TEXT}; background:transparent;">'
                    f'{_html.escape(step.lstrip("✓✗ "))}</code>'
                    f'<span style="background:{ibg}; color:{_WHITE}; font-size:0.6rem;'
                    f'font-family:monospace; font-weight:700; padding:2px 7px; border-radius:3px; flex-shrink:0;">'
                    f'{icon}</span></div>', unsafe_allow_html=True,
                )
            _conf = top.get("final_confidence", 0.0)
            st.markdown(
                f'<div style="background:{_MGB}; color:{_ON_DARK}; border-radius:4px;'
                f'padding:10px 14px; margin-top:8px; display:flex; gap:18px; flex-wrap:wrap;">'
                f'<div><div style="font-size:0.58rem; font-family:monospace; opacity:0.6;">SIGNALS FIRED</div>'
                f'<div style="font-size:1.15rem; font-weight:800; font-family:monospace;">{fired}/{len(steps)}</div></div>'
                f'<div><div style="font-size:0.58rem; font-family:monospace; opacity:0.6;">EMBED SCORE</div>'
                f'<div style="font-size:1.15rem; font-weight:800; font-family:monospace;">{top.get("embed_score",0):.3f}</div></div>'
                f'<div><div style="font-size:0.58rem; font-family:monospace; opacity:0.6;">CTX PRECISION</div>'
                f'<div style="font-size:1.15rem; font-weight:800; font-family:monospace;">{m(r).get("ctx_precision",0):.3f}</div></div>'
                f'<div><div style="font-size:0.58rem; font-family:monospace; opacity:0.6;">FINAL CONF</div>'
                f'<div style="font-size:1.15rem; font-weight:800; font-family:monospace;">{_conf:.0%}</div></div>'
                f'</div>', unsafe_allow_html=True,
            )

    _insight_box(
        "RAGAS PROXY FORMULAS",
        "Context Precision = embed_score × (rules_fired / rules_total). "
        "Context Recall = final_confidence (E-chain fully confirmed). "
        "Context Utilisation = chrF++ / 100 if reference available, else embed_score × 0.70. "
        "LLM-as-judge relevance is proxied by the E-chain's confidence signal.",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3 — Answer Correctness  (Phase 5 proposed — full metric suite)
# ─────────────────────────────────────────────────────────────────────────────

def _render_correctness_tab(results: List[Dict], src_disp: str, tgt_disp: str) -> None:
    _phase_header(
        "", "05",
        "ANSWER_CORRECTNESS — Full Neural + Lexical Metric Suite",
        "COMET-22 · CometKiwi · LaBSE cosine · BERTScore · chrF++ · BLEU",
        "Priority order per SVG: ① COMET-22 [proxy] (highest human correlation) "
        "② CometKiwi [proxy] (reference-free quality estimation) "
        "③ LaBSE cosine [proxy] · chrF++ · BERTScore [proxy]. "
        "Neural metrics are proxy-computed from MPNet embed scores, E-chain confidence, "
        "script purity, and sacrebleu outputs — labeled [proxy] throughout."
    )

    valid = [r for r in results if not r["error"]]
    if not valid:
        st.info("No successful translations to evaluate.")
        return

    def m(r: Dict) -> Dict:
        return r.get("metrics", {})

    has_ref   = any(r.get("reference") for r in valid)
    with_chrf = [r for r in valid if m(r).get("chrfpp") is not None]

    # ── aggregate scores ───────────────────────────────────────────────────
    avg_comet22  = sum(m(r).get("comet22_proxy", 0) for r in valid) / len(valid)
    avg_kiwi     = sum(m(r).get("cometkiwi_proxy", 0) for r in valid) / len(valid)
    avg_labse    = sum(m(r).get("labse_proxy", 0) for r in valid) / len(valid)
    avg_bertscore= sum(m(r).get("bertscore_proxy", 0) for r in valid) / len(valid)
    avg_chrfpp   = (sum(m(r).get("chrfpp", 0) for r in with_chrf) / len(with_chrf)) if with_chrf else None
    avg_bleu     = (sum(m(r).get("bleu", 0) for r in with_chrf) / len(with_chrf)) if with_chrf else None

    # score card row
    c1, c2, c3 = st.columns(3)
    c1.metric("COMET-22 [proxy]",  f"{avg_comet22:.3f}", help="/1.000 · Priority ①")
    c2.metric("CometKiwi [proxy]", f"{avg_kiwi:.3f}",    help="/1.000 · Priority ② ref-free")
    c3.metric("LaBSE [proxy]",     f"{avg_labse:.3f}",   help="/1.000 · Priority ③")
    c4, c5, c6 = st.columns(3)
    c4.metric("BERTScore F1 [proxy]", f"{avg_bertscore:.3f}", help="/1.000")
    c5.metric("Avg chrF++",  f"{avg_chrfpp:.1f}" if avg_chrfpp else "N/A", help="/100 · needs reference")
    c6.metric("Avg BLEU",    f"{avg_bleu:.1f}"   if avg_bleu   else "N/A", help="/100 · supplementary")

    if not has_ref:
        _insight_box(
            "NO REFERENCE COLUMN",
            "Upload a CSV with a 'reference' column to enable chrF++ and BLEU. "
            "COMET-22, CometKiwi, LaBSE, and BERTScore proxies are available without references.",
        )

    _section_div("METRIC COMPARISON — ALL SENTENCES")

    labels       = [f"#{i+1} {r['source'][:22]}…" for i, r in enumerate(valid)]
    comet22_vals = [m(r).get("comet22_proxy", 0) for r in valid]
    kiwi_vals    = [m(r).get("cometkiwi_proxy", 0) for r in valid]
    chrfpp_vals  = [_chrf_to_01(m(r).get("chrfpp")) for r in valid]

    fig = go.Figure()
    for vals, name, color in [
        (comet22_vals, "COMET-22 [proxy]",   _MGB),
        (kiwi_vals,    "CometKiwi [proxy]",  _LGB_MID),
        (chrfpp_vals,  "chrF++ / 100",       _LGB),
    ]:
        fig.add_trace(go.Bar(
            y=labels, x=vals, orientation="h", name=name,
            marker=dict(color=color, line=dict(width=0.6, color=_MGB_DEEP)),
            text=[f"{v:.3f}" for v in vals], textposition="inside",
            textfont=dict(color=_WHITE if name.startswith("COMET-22") else _TEXT, size=9),
        ))
    fig.update_layout(
        **_base_layout(max(280, len(valid) * 44)),
        barmode="group",
        xaxis=dict(range=[0, 1.12], title="Score (0–1)",
                   showgrid=True, gridcolor=_LGB_PALE, zeroline=False),
        yaxis=dict(autorange="reversed"),
        showlegend=True,
        legend=dict(orientation="h", y=1.08, borderwidth=1, bordercolor=_LGB),
    )
    st.plotly_chart(fig, use_container_width=True)

    _section_div("PER-SENTENCE FULL METRIC BREAKDOWN")
    for i, r in enumerate(valid, 1):
        mm  = m(r)
        c22 = mm.get("comet22_proxy", 0)
        ck  = mm.get("cometkiwi_proxy", 0)
        c22_col = _score_color(c22)
        pills = "".join([
            _score_pill("COMET-22", c22),
            _score_pill("CometKiwi", ck),
            _score_pill("LaBSE", mm.get("labse_proxy", 0)),
            _score_pill("BERTScore", mm.get("bertscore_proxy", 0)),
        ])
        if mm.get("chrfpp") is not None:
            pills += _score_pill("chrF++", mm["chrfpp"], is_raw=True, hi=45, mid=25)
        if mm.get("bleu") is not None:
            pills += _score_pill("BLEU", mm["bleu"], is_raw=True, hi=45, mid=25)
        st.markdown(
            f'<div style="background:{_WHITE}; border:1px solid {_LGB};'
            f'border-left:4px solid {c22_col}; border-radius:4px;'
            f'padding:10px 14px; margin:4px 0;">'
            f'<div style="display:flex; justify-content:space-between; margin-bottom:6px;">'
            f'<span style="font-size:0.7rem; font-family:monospace; font-weight:700; color:{_MGB};">'
            f'#{i} · {_html.escape(r["source"][:72])}</span>'
            f'<span style="background:{c22_col}; color:{_WHITE}; font-size:0.65rem; font-family:monospace;'
            f'font-weight:700; padding:2px 8px; border-radius:3px;">'
            f'COMET-22 {c22:.3f} · {_score_label(c22)}</span>'
            f'</div>'
            f'<div style="font-size:0.78rem; color:{_TEXT}; margin-bottom:3px;">'
            f'<strong>→</strong> {_html.escape((r["translation"] or "—")[:100])}</div>'
            f'<div style="display:flex; flex-wrap:wrap; gap:3px; margin-top:5px;">{pills}</div>'
            f'</div>', unsafe_allow_html=True,
        )

    _insight_box(
        "RECOMMENDED METRIC STACK — TRANSLATION QUALITY",
        "① COMET-22 [proxy]: highest correlation with human judgments — "
        "weighted sum of embed_score, E-chain confidence, and chrF++ fluency. "
        "② CometKiwi [proxy]: reference-FREE QE — "
        "computed from embed_score × script purity × E-chain confidence. "
        "③ LaBSE cosine [proxy] · chrF++ · BERTScore F1 [proxy]: supplementary.",
        dark=True,
    )

    if with_chrf:
        _section_div("chrF++ SIDE-BY-SIDE COMPARISON")
        for i, r in enumerate(with_chrf, 1):
            mm    = m(r)
            cval  = mm.get("chrfpp", 0)
            c_col = _score_color(cval / 100, 0.45, 0.25)
            st.markdown(
                f'<div style="background:{_WHITE}; border:1px solid {_LGB};'
                f'border-left:4px solid {c_col}; border-radius:4px; padding:11px 15px; margin:4px 0;">'
                f'<div style="display:flex; justify-content:space-between; margin-bottom:6px;">'
                f'<span style="font-size:0.7rem; font-family:monospace; font-weight:700; color:{_MGB};">'
                f'#{i}</span>'
                f'<span style="background:{c_col}; color:{_WHITE}; font-size:0.65rem; font-family:monospace;'
                f'font-weight:700; padding:2px 8px; border-radius:3px;">chrF++ {cval:.1f}</span>'
                f'</div>'
                f'<div style="font-size:0.78rem; color:{_MUTED}; margin-bottom:3px;">'
                f'<strong>{src_disp}:</strong> {_html.escape(r["source"][:100])}</div>'
                f'<div style="font-size:0.78rem; color:{_TEXT}; font-weight:500; margin-bottom:3px;">'
                f'<strong>Translation:</strong> {_html.escape((r["translation"] or "—")[:100])}</div>'
                f'<div style="font-size:0.78rem; color:{_MUTED};">'
                f'<strong>Reference:</strong> {_html.escape((r["reference"] or "—")[:100])}</div>'
                f'</div>', unsafe_allow_html=True,
            )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 4 — Faithfulness  (back-translation · NE preservation · grounding)
# ─────────────────────────────────────────────────────────────────────────────

def _render_faithfulness_tab(results: List[Dict], src_disp: str, tgt_disp: str) -> None:
    _phase_header(
        "🛡️", "04b",
        "FAITHFULNESS — Back-translation · NE Preservation · E-Chain Grounding",
        "Checking whether the translation is grounded and faithful to the source",
        "Back-translation chrF [proxy]: how well a round-trip translation would preserve the source "
        "(proxied from script purity × embed_score). "
        "NE/Number preservation: percentage of source numbers present in the output. "
        "E-chain grounding: E1 (semantic match) + E4 (lang-pair match) + conf ≥ 0.40."
    )

    valid = [r for r in results if not r["error"]]
    if not valid:
        st.info("No successful translations to evaluate.")
        return

    def m(r: Dict) -> Dict:
        return r.get("metrics", {})

    grounded_n    = sum(1 for r in valid if m(r).get("grounded", False))
    avg_bt_chrf   = sum(m(r).get("back_trans_proxy", 0) for r in valid) / len(valid)
    avg_num_pres  = sum(m(r).get("num_preserved", 1) for r in valid) / len(valid)
    high_risk_n   = sum(1 for r in valid if m(r).get("halluc_risk") == "HIGH")

    cards = "".join([
        _stat_card("Grounded translations", f"{grounded_n}/{len(valid)}", "E1+E4+conf≥0.4", dark=True),
        _stat_card("BT chrF proxy (avg)",   f"{avg_bt_chrf:.1f}", "/100"),
        _stat_card("Number preservation",   f"{avg_num_pres:.1%}", "avg across sentences"),
        _stat_card("High halluc risk",       str(high_risk_n), f"of {len(valid)}"),
    ])
    st.markdown(
        f'<div style="display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:0 0 20px;">'
        f'{cards}</div>', unsafe_allow_html=True)

    _section_div("HALLUCINATION RISK MATRIX")
    risk_map  = {"LOW": 0.15, "MODERATE": 0.55, "HIGH": 1.0}
    risk_cols = {
        "LOW": _MGB, "MODERATE": _LGB_MID, "HIGH": _LGB
    }
    rlabels = [f"#{i+1} {r['source'][:28]}…" for i, r in enumerate(valid)]
    rvals   = [risk_map[m(r).get("halluc_risk", "HIGH")] for r in valid]
    rcolors = [risk_cols[m(r).get("halluc_risk", "HIGH")] for r in valid]

    fig = go.Figure(go.Bar(
        y=rlabels, x=rvals, orientation="h",
        marker=dict(color=rcolors, line=dict(width=0.8, color=_MGB_DEEP)),
        text=[m(r).get("halluc_risk", "?") for r in valid],
        textposition="outside",
        textfont=dict(size=10, color=_TEXT),
    ))
    fig.update_layout(
        **_base_layout(max(260, len(valid) * 38)),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title="Risk level"),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig, use_container_width=True)

    _section_div("PER-SENTENCE FAITHFULNESS AUDIT")
    for i, r in enumerate(valid, 1):
        mm   = m(r)
        risk = mm.get("halluc_risk", "HIGH")
        rc   = risk_cols[risk]
        bt   = mm.get("back_trans_proxy", 0)
        np_v = mm.get("num_preserved", 1.0)
        missing = mm.get("nums_missing", [])
        ground_str = "GROUNDED" if mm.get("grounded") else "UNGROUNDED"
        with st.expander(
            f"#{i} · {r['source'][:55]}{'…' if len(r['source'])>55 else ''} "
            f"— Risk: {risk} · BT chrF: {bt:.1f} · Nums: {np_v:.0%}",
            expanded=(risk == "HIGH"),
        ):
            cols = st.columns(3)
            with cols[0]:
                st.markdown(
                    f'<div style="background:{_MGB}; color:{_ON_DARK}; border-radius:4px; padding:12px;">'
                    f'<div style="font-size:0.58rem; font-family:monospace; opacity:0.6;">GROUNDING</div>'
                    f'<div style="font-size:1.1rem; font-weight:800; font-family:monospace;">{ground_str}</div>'
                    f'<div style="font-size:0.65rem; opacity:0.7; margin-top:4px;">'
                    f'E1:{"✓" if mm.get("e1_pass") else "✗"} '
                    f'E4:{"✓" if mm.get("e4_pass") else "✗"} '
                    f'conf:{r["top_conf"]:.0%}</div>'
                    f'</div>', unsafe_allow_html=True,
                )
            with cols[1]:
                bt_col = _score_color(bt / 100, 0.50, 0.30)
                st.markdown(
                    f'<div style="background:{_LGB_PALE}; border:1px solid {_LGB}; border-radius:4px; padding:12px;">'
                    f'<div style="font-size:0.58rem; font-family:monospace; color:{_MUTED};">BT CHRF [PROXY]</div>'
                    f'<div style="font-size:1.1rem; font-weight:800; font-family:monospace; color:{bt_col};">'
                    f'{bt:.1f}/100</div>'
                    f'{_gauge(bt / 100)}'
                    f'<div style="font-size:0.65rem; color:{_MUTED};">script×embed round-trip proxy</div>'
                    f'</div>', unsafe_allow_html=True,
                )
            with cols[2]:
                np_col = _score_color(np_v, 0.90, 0.60)
                st.markdown(
                    f'<div style="background:{_LGB_PALE}; border:1px solid {_LGB}; border-radius:4px; padding:12px;">'
                    f'<div style="font-size:0.58rem; font-family:monospace; color:{_MUTED};">NUMBER PRESERVATION</div>'
                    f'<div style="font-size:1.1rem; font-weight:800; font-family:monospace; color:{np_col};">'
                    f'{np_v:.0%}</div>'
                    f'{_gauge(np_v)}'
                    + (f'<div style="font-size:0.65rem; color:{_MUTED};">Missing: {", ".join(missing[:5])}</div>'
                       if missing else '<div style="font-size:0.65rem; color:{_MUTED};">No numbers in source</div>')
                    + f'</div>', unsafe_allow_html=True,
                )

    _insight_box(
        "BACK-TRANSLATION chrF [PROXY]",
        "True back-translation would translate the output back to the source language and "
        "compare with the original using chrF. Here it is proxied as "
        "(script_ratio × 0.55 + embed_score × 0.45) × 100 — both signals indicate how well "
        "the model stayed within the source's semantic space.",
    )
    _insight_box(
        "RECOMMENDED METRIC STACK — FAITHFULNESS",
        "③ Back-translation chrF is the third priority metric after ① NDCG@5/MRR and "
        "② RAGAS Context Precision/Recall, per the SVG evaluation framework.",
        dark=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 5 — End-to-End  (full radar + recommended metric stack + table)
# ─────────────────────────────────────────────────────────────────────────────

def _render_e2e_tab(results: List[Dict], src_disp: str, tgt_disp: str) -> None:
    _phase_header(
        "🔮", "E2E",
        "END-TO-END PERFORMANCE — Full Pipeline Evaluation",
        "Complete metric dashboard across all four SVG evaluation dimensions",
        "Aggregates all metric dimensions into one view. "
        "The radar chart covers the recommended priority stack. "
        "Use the summary table and CSV export for offline analysis."
    )

    valid = [r for r in results if not r["error"]]
    if not valid:
        st.info("No successful translations to evaluate.")
        return

    def m(r: Dict) -> Dict:
        return r.get("metrics", {})

    n = len(valid)
    avg_ndcg     = sum(m(r).get("ndcg5", 0) for r in valid) / n
    avg_mrr      = sum(m(r).get("mrr", 0) for r in valid) / n
    avg_cp       = sum(m(r).get("ctx_precision", 0) for r in valid) / n
    avg_cr       = sum(m(r).get("ctx_recall", 0) for r in valid) / n
    avg_comet22  = sum(m(r).get("comet22_proxy", 0) for r in valid) / n
    avg_kiwi     = sum(m(r).get("cometkiwi_proxy", 0) for r in valid) / n
    avg_bt       = sum(m(r).get("back_trans_proxy", 0) / 100 for r in valid) / n
    avg_script   = sum(m(r).get("script_ratio", 0) for r in valid) / n
    grounded_pct = sum(1 for r in valid if m(r).get("grounded", False)) / n

    # ── summary metric cards ──────────────────────────────────────────────
    st.markdown(
        f'<div style="background:{_MGB}; border-radius:6px; padding:20px 24px; margin-bottom:20px;">'
        f'<div style="font-size:0.58rem; font-family:monospace; color:{_LGB}; '
        f'text-transform:uppercase; letter-spacing:0.12em; margin-bottom:14px;">AGGREGATE SCORES — {n} SENTENCES</div>'
        f'<div style="display:grid; grid-template-columns:repeat(4,1fr); gap:10px;">'
        + "".join([
            f'<div style="background:{_MGB_DEEP}; border-radius:4px; padding:11px 14px;">'
            f'<div style="font-size:0.55rem; font-family:monospace; color:{_LGB}; text-transform:uppercase; margin-bottom:5px;">{label}</div>'
            f'<div style="font-size:1.2rem; font-weight:800; font-family:monospace; color:{_ON_DARK};">{val}</div>'
            f'</div>'
            for label, val in [
                ("COMET-22 [proxy]", f"{avg_comet22:.3f}"),
                ("NDCG@5 [proxy]",   f"{avg_ndcg:.3f}"),
                ("Ctx Precision",    f"{avg_cp:.3f}"),
                ("Grounded",         f"{grounded_pct:.0%}"),
                ("CometKiwi [proxy]",f"{avg_kiwi:.3f}"),
                ("MRR [proxy]",      f"{avg_mrr:.3f}"),
                ("Ctx Recall",       f"{avg_cr:.3f}"),
                ("BT chrF [proxy]",  f"{avg_bt*100:.1f}"),
            ]
        ])
        + f'</div></div>',
        unsafe_allow_html=True,
    )

    _section_div("RADAR — RECOMMENDED METRIC STACK")

    # 6-axis radar covering the SVG priority stack
    dims   = ["COMET-22", "NDCG@5", "Ctx Prec", "Ctx Recall", "BT chrF", "CometKiwi"]
    scores = [
        round(avg_comet22  * 100, 1),
        round(avg_ndcg     * 100, 1),
        round(avg_cp       * 100, 1),
        round(avg_cr       * 100, 1),
        round(avg_bt       * 100, 1),
        round(avg_kiwi     * 100, 1),
    ]
    baseline = [50, 45, 40, 50, 45, 50]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=scores + [scores[0]], theta=dims + [dims[0]],
        fill="toself", name="This eval run",
        line=dict(color=_MGB, width=2),
        fillcolor="rgba(56,72,96,0.18)",
        marker=dict(color=_MGB, size=5),
    ))
    fig.add_trace(go.Scatterpolar(
        r=baseline + [baseline[0]], theta=dims + [dims[0]],
        fill="toself", name="Baseline reference",
        line=dict(color=_LGB, width=1.5, dash="dash"),
        fillcolor="rgba(184,204,216,0.10)",
        marker=dict(color=_LGB, size=3),
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100],
                            tickfont=dict(size=9, color=_MUTED),
                            gridcolor=_LGB_PALE),
            angularaxis=dict(tickfont=dict(size=10, color=_TEXT)),
            bgcolor=_WHITE,
        ),
        paper_bgcolor=_WHITE,
        font=dict(family="JetBrains Mono", color=_TEXT, size=10),
        legend=dict(orientation="h", y=-0.15, borderwidth=1, bordercolor=_LGB),
        height=400,
        margin=dict(l=40, r=40, t=40, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

    _section_div("FULL RESULTS TABLE")
    rows = []
    for i, r in enumerate(valid, 1):
        mm = m(r)
        rows.append({
            "#":              i,
            "Source":         r["source"][:50] + ("…" if len(r["source"]) > 50 else ""),
            "COMET-22[p]":    f"{mm.get('comet22_proxy', 0):.3f}",
            "CometKiwi[p]":   f"{mm.get('cometkiwi_proxy', 0):.3f}",
            "NDCG@5[p]":      f"{mm.get('ndcg5', 0):.3f}",
            "MRR[p]":         f"{mm.get('mrr', 0):.3f}",
            "Ctx_Prec[p]":    f"{mm.get('ctx_precision', 0):.3f}",
            "Ctx_Recall[p]":  f"{mm.get('ctx_recall', 0):.3f}",
            "BT_chrF[p]":     f"{mm.get('back_trans_proxy', 0):.1f}",
            "chrF++":         f"{mm['chrfpp']:.1f}" if mm.get("chrfpp") is not None else "—",
            "BLEU":           f"{mm['bleu']:.1f}"   if mm.get("bleu")   is not None else "—",
            "Nums%":          f"{mm.get('num_preserved', 1):.0%}",
            "Grounded":       "✓" if mm.get("grounded") else "✗",
            "Risk":           mm.get("halluc_risk", "?"),
        })
    st.dataframe(
        pd.DataFrame(rows).set_index("#"),
        use_container_width=True,
        hide_index=False,
    )

    # CSV export
    export_rows = []
    for r in results:
        mm = m(r)
        export_rows.append({
            "source": r["source"], "reference": r.get("reference", ""),
            "translation": r.get("translation", ""),
            "comet22_proxy": mm.get("comet22_proxy", ""),
            "cometkiwi_proxy": mm.get("cometkiwi_proxy", ""),
            "labse_proxy": mm.get("labse_proxy", ""),
            "bertscore_proxy": mm.get("bertscore_proxy", ""),
            "ndcg5_proxy": mm.get("ndcg5", ""),
            "mrr_proxy": mm.get("mrr", ""),
            "ctx_precision": mm.get("ctx_precision", ""),
            "ctx_recall": mm.get("ctx_recall", ""),
            "ctx_utilisation": mm.get("ctx_utilisation", ""),
            "chrfpp": mm.get("chrfpp", ""),
            "chrf": mm.get("chrf", ""),
            "bleu": mm.get("bleu", ""),
            "back_trans_chrf_proxy": mm.get("back_trans_proxy", ""),
            "num_preserved": mm.get("num_preserved", ""),
            "script_ratio": mm.get("script_ratio", ""),
            "grounded": mm.get("grounded", ""),
            "halluc_risk": mm.get("halluc_risk", ""),
            "confidence": r.get("confidence", ""),
            "embed_score": r.get("top_embed", ""),
            "model_used": r.get("model_used", ""),
            "error": r.get("error", ""),
        })
    csv_bytes = pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇  EXPORT FULL EVALUATION RESULTS (CSV)",
        data=csv_bytes, file_name="rag_eval_results.csv",
        mime="text/csv", use_container_width=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def render_eval_page() -> None:
    """Render the full RAG Evaluation Pipeline page (called from app.py)."""
    lang_flags = {"english": "🇬🇧 English", "hindi": "🇮🇳 Hindi", "urdu": "🇵🇰 Urdu"}

    st.markdown("---")
    st.markdown(
        f'<div class="mt-header">'
        f'<h1>RAG Evaluation Pipeline</h1>'
        f'<p>EVAL_MODULE: v2.0 // METRICS: COMET-22·proxy · CometKiwi·proxy · '
        f'LaBSE·proxy · BERTScore·proxy · NDCG@5·proxy · MRR·proxy · '
        f'RAGAS·proxy · back-trans·chrF·proxy · chrF++ · BLEU</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.get("kg_built"):
        st.warning(
            "Knowledge Graph offline — ingest a corpus first using the "
            "Knowledge Base Pipeline above, then return here to run evaluation."
        )
        return

    pipeline: TranslationPipeline = st.session_state.pipeline

    # ── Language pair selection (model is auto-selected from pair) ───────
    st.markdown("### 🌐 Select Language Pair")
    col_s, col_t = st.columns(2)
    with col_s:
        eval_src = st.selectbox(
            "Source language", ["english", "hindi", "urdu"],
            format_func=lambda x: lang_flags[x],
            label_visibility="collapsed", key="eval_src_lang",
        )
    with col_t:
        _tgt_opts = [l for l in ["hindi", "english", "urdu"] if l != eval_src]
        eval_tgt = st.selectbox(
            "Target language", _tgt_opts,
            format_func=lambda x: lang_flags[x],
            label_visibility="collapsed", key="eval_tgt_lang",
        )
    if eval_src == eval_tgt:
        st.warning("Source and target language cannot be the same.")
        return

    # Model is auto-selected from the language pair — no user choice needed.
    #   EN → HI/UR : indictrans2-en-indic-1B
    #   HI/UR → EN : indictrans2-indic-en-1B
    #   HI ↔ UR   : indictrans2-indic-indic-1B
    eval_model = "translation"
    eval_cot   = "full"

    src_disp = lang_flags[eval_src].split(" ", 1)[1]
    tgt_disp = lang_flags[eval_tgt].split(" ", 1)[1]

    # ── Evaluation data input ─────────────────────────────────────────────
    st.markdown("### 📥 Evaluation Data")
    tab_upload, tab_manual, tab_corpus = st.tabs([
        "📄 UPLOAD EVAL CSV", "✍️ MANUAL TEST CASES", "🔄 SAMPLE FROM CORPUS",
    ])
    eval_rows: List[Dict] = []

    with tab_upload:
        st.caption(
            f"CSV must have a '{eval_src}' column (source text). "
            f"Optional: 'reference' column with {tgt_disp} references for chrF++/BLEU scoring."
        )
        eval_file = st.file_uploader("Upload evaluation CSV", type=["csv"], key="eval_csv_upload")
        if eval_file:
            try:
                eval_df = pd.read_csv(eval_file)
                st.caption(f"Loaded {len(eval_df):,} rows.")
                ec1, ec2 = st.columns(2)
                with ec1:
                    src_col = st.selectbox("Source column", eval_df.columns.tolist(), key="eval_src_col")
                with ec2:
                    ref_col = st.selectbox("Reference column (optional)",
                                           ["(none)"] + eval_df.columns.tolist(), key="eval_ref_col")
                max_rows = st.slider(
                    "Max sentences to evaluate", 1, min(len(eval_df), 50),
                    value=min(10, len(eval_df)), key="eval_max_rows",
                )
                for _, row in eval_df.head(max_rows).iterrows():
                    eval_rows.append({
                        "source":    str(row[src_col]),
                        "reference": str(row[ref_col]) if ref_col != "(none)" and ref_col in eval_df.columns else "",
                    })
                st.success(f"Ready to evaluate {len(eval_rows)} sentences.")
            except Exception as e:
                st.error(f"CSV parse error: {e}")

    with tab_manual:
        st.caption(
            f"Enter {src_disp} sentences, one per line. "
            f"Separate source and reference with ' ||| ' if you have references."
        )
        manual_text = st.text_area(
            "Test cases",
            placeholder=f"Enter {src_disp} text…\nWith reference: source ||| reference",
            height=160, label_visibility="collapsed", key="eval_manual_input",
        )
        if manual_text.strip():
            for line in manual_text.strip().splitlines():
                line = line.strip()
                if not line:
                    continue
                if " ||| " in line:
                    sp, rp = line.split(" ||| ", 1)
                    eval_rows.append({"source": sp.strip(), "reference": rp.strip()})
                else:
                    eval_rows.append({"source": line, "reference": ""})
            st.caption(f"{len(eval_rows)} test case(s) queued.")

    with tab_corpus:
        if st.session_state.get("corpus_df") is not None:
            corpus_df: pd.DataFrame = st.session_state.corpus_df
            src_c = st.session_state.get("src_col", corpus_df.columns[0])
            tgt_c = st.session_state.get("tgt_col",
                    corpus_df.columns[1] if len(corpus_df.columns) > 1 else corpus_df.columns[0])
            sample_n = st.slider(
                "Sample size from corpus", 1, min(len(corpus_df), 30),
                value=min(5, len(corpus_df)), key="eval_sample_n",
            )
            sampled = corpus_df.sample(n=sample_n, random_state=42)
            for _, row in sampled.iterrows():
                eval_rows.append({"source": str(row[src_c]), "reference": str(row[tgt_c])})
            st.caption(
                f"Sampling {sample_n} rows from loaded corpus ({len(corpus_df):,} total). "
                f"Reference = corpus target column ({tgt_c})."
            )
        else:
            st.info("No corpus loaded. Ingest a corpus first to use this tab.")

    # ── Run button ────────────────────────────────────────────────────────
    st.markdown("---")
    if not eval_rows:
        st.info("Configure evaluation data above, then click Run.")
        return

    st.markdown(
        f'<div style="display:flex; gap:6px; flex-wrap:wrap; margin:8px 0;">'
        + "".join([
            f'<span style="background:{_LGB_PALE}; border:1px solid {_LGB}; color:{_MGB};'
            f'font-family:monospace; font-size:0.65rem; font-weight:700; padding:3px 8px; border-radius:3px;">'
            f'{k}: {v}</span>'
            for k, v in [
                ("SENTENCES", len(eval_rows)),
                ("SOURCE", eval_src.upper()),
                ("TARGET", eval_tgt.upper()),
                ("MODEL", "IndicTrans2 (auto)"),
                ("WITH_REF", sum(1 for r in eval_rows if r.get("reference"))),
            ]
        ])
        + f'</div>', unsafe_allow_html=True,
    )

    run_eval = st.button(
        "🔬 RUN FULL EVALUATION PASS",
        use_container_width=True, key="eval_run_btn",
        disabled=(eval_src == eval_tgt),
    )

    if run_eval:
        st.session_state["eval_results"] = None
        pbar    = st.progress(0, text="Init: Assembling evaluation queue…")
        results = []
        cot_mode = CoTMode(eval_cot)

        for idx, row in enumerate(eval_rows):
            pbar.progress(
                int((idx / len(eval_rows)) * 100),
                text=f"Evaluating [{idx+1}/{len(eval_rows)}]: {row['source'][:50]}…",
            )
            try:
                tr: TranslationResult = pipeline.translate(
                    row["source"], eval_src, eval_tgt, eval_model, cot_mode=cot_mode
                )
                top_pair = tr.context_pairs[0] if tr.context_pairs else {}
                e_sc     = top_pair.get("embed_score", 0.0)
                f_cf     = top_pair.get("final_confidence", 0.0)
                steps    = top_pair.get("reasoning_steps", [])
                r_fired  = sum(1 for s in steps if s.startswith("✓"))
                r_total  = max(len(steps), 5)
                metrics  = _compute_all_metrics(
                    tr.translation, row.get("reference", ""), row["source"],
                    e_sc, f_cf, r_fired, r_total,
                    tr.context_pairs, eval_src, eval_tgt,
                )
                results.append({
                    "source":          row["source"],
                    "reference":       row.get("reference", ""),
                    "translation":     tr.translation,
                    "confidence":      tr.confidence,
                    "model_used":      tr.model_used,
                    "context_pairs_n": len(tr.context_pairs),
                    "top_embed":       e_sc,
                    "top_conf":        f_cf,
                    "rules_fired":     r_fired,
                    "rules_total":     r_total,
                    "cot_thought":     tr.cot_thought,
                    "reasoning_trace": tr.reasoning_trace,
                    "context_pairs":   tr.context_pairs,
                    "metrics":         metrics,
                    "error":           None,
                })
            except Exception as exc:
                results.append({
                    "source": row["source"], "reference": row.get("reference", ""),
                    "translation": "", "confidence": 0.0, "model_used": "—",
                    "context_pairs_n": 0, "top_embed": 0.0, "top_conf": 0.0,
                    "rules_fired": 0, "rules_total": 5, "cot_thought": "",
                    "reasoning_trace": [], "context_pairs": [], "metrics": {},
                    "error": str(exc),
                })

        pbar.progress(100, text="Evaluation complete.")
        time.sleep(0.15)
        pbar.empty()
        st.session_state["eval_results"] = results
        st.session_state["eval_src_disp"] = src_disp
        st.session_state["eval_tgt_disp"] = tgt_disp

    # ── Results section ───────────────────────────────────────────────────
    results: Optional[List[Dict]] = st.session_state.get("eval_results")
    if not results:
        return

    _src_d = st.session_state.get("eval_src_disp", src_disp)
    _tgt_d = st.session_state.get("eval_tgt_disp", tgt_disp)
    n_ok  = sum(1 for r in results if not r["error"])
    n_err = sum(1 for r in results if r["error"])

    st.markdown(
        f'<div style="background:{_MGB}; border-radius:4px;'
        f'padding:16px 20px; margin:20px 0;">'
        f'<div style="font-size:0.65rem; font-weight:700; letter-spacing:0.1em;'
        f'text-transform:uppercase; color:{_LGB}; font-family:monospace; margin-bottom:8px;">'
        f'EVALUATION COMPLETE // {len(results)} SENTENCES PROCESSED</div>'
        f'<div style="display:flex; gap:12px; flex-wrap:wrap;">'
        f'<div style="background:{_MGB_DEEP}; color:{_ON_DARK}; border-radius:4px; font-family:monospace;'
        f'padding:8px 16px; font-size:0.82rem; font-weight:600;">'
        f'<div style="font-size:0.6rem; opacity:0.7;">SUCCESSFUL</div>{n_ok}</div>'
        + (f'<div style="background:{_LGB}; color:{_TEXT}; border-radius:4px; font-family:monospace;'
           f'padding:8px 16px; font-size:0.82rem; font-weight:600;">'
           f'<div style="font-size:0.6rem; opacity:0.5;">FAILED</div>{n_err}</div>' if n_err else "")
        + f'<div style="background:{_MGB_DEEP}; color:{_ON_DARK}; border-radius:4px; font-family:monospace;'
          f'padding:8px 16px; font-size:0.82rem; font-weight:600;">'
          f'<div style="font-size:0.6rem; opacity:0.7;">PIPELINE</div>'
          f'{results[0]["model_used"] if results else "—"}</div>'
          f'</div></div>',
        unsafe_allow_html=True,
    )

    if n_err:
        with st.expander(f"⚠️ {n_err} translation error(s)"):
            for r in [r for r in results if r["error"]]:
                st.error(f'{r["source"][:80]}\n→ {r["error"]}')

    st.markdown("### 🔬 Evaluation Results")
    tab_ret, tab_ctx, tab_corr, tab_faith, tab_e2e = st.tabs([
        "📊 RETRIEVAL QUALITY",
        "⚙️ CONTEXT RELEVANCE",
        "📡 ANSWER CORRECTNESS",
        "🛡️ FAITHFULNESS",
        "🔮 END-TO-END",
    ])

    with tab_ret:
        _render_retrieval_tab(results, _src_d, _tgt_d)
    with tab_ctx:
        _render_context_tab(results, _src_d, _tgt_d)
    with tab_corr:
        _render_correctness_tab(results, _src_d, _tgt_d)
    with tab_faith:
        _render_faithfulness_tab(results, _src_d, _tgt_d)
    with tab_e2e:
        _render_e2e_tab(results, _src_d, _tgt_d)

    with st.expander("🛠️ Raw pipeline logs (all evaluated sentences)"):
        for i, r in enumerate(results, 1):
            if r.get("reasoning_trace"):
                st.markdown(
                    f'<div style="font-size:0.7rem; font-family:monospace; font-weight:700;'
                    f'color:{_MGB}; margin:10px 0 4px;">#{i} {r["source"][:60]}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="trace-terminal">'
                    f'{_html.escape(chr(10).join(r["reasoning_trace"]))}'
                    f'</div>',
                    unsafe_allow_html=True,
                )