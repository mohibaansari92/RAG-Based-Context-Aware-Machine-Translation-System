"""
RAG-Based Context-Aware Machine Translation Engine  — V3 (Fixed Architecture)
==============================================================================
PERMANENT ARCHITECTURE (no fallbacks, no toggles):

  Models
  ──────
  Translation : ai4bharat/indictrans2-*-1B  (auto-selected per direction)
  Reasoning   : qwen/qwen3-32b              via Groq API
  Correction  : gemini-2.5-flash            — self-correction only

  CoT Mode    : always FULL (PROMPT / RERANK modes permanently removed)

  LoRA Adapters (pre-trained)
  ───────────────────────────
  Pre-trained LoRA adapters (ft_model_<src>_<tgt>/) are loaded ON TOP of the
  base IndicTrans2 model at inference time by FTInferenceEngine — no training
  runs inside ingest_csv(). Place the six adapter folders in the project root
  before starting the app; FTInferenceEngine._scan() picks them up automatically.
  Joint retriever/generator co-training is still available as an explicit
  opt-in action via TranslationPipeline.train_on_current_corpus().

  Removed permanently
  ───────────────────
  • NLLB / Marian / Alif / Cerebras / Qwen-MT translation models
  • Model fallback loop in call_ollama (direct call only)
  • CoTMode.PROMPT and CoTMode.RERANK
  • Dashscope / _call_qwen_mt
  • Alif Urdu post-processor (Ollama-based)
  • _cerebras_api_key, _dashscope_api_key
  • All V1 rule-based retrieval fallbacks

V2 CHANGES RETAINED:

  ✅ Phase 2 — QueryContextGraph → QueryGraphBuilder + Semantica KG subgraph
     (query-specific subgraph retrieval instead of full corpus search)
  ✅ Phase 3 — all-MiniLM-L6-v2 → paraphrase-multilingual-mpnet-base-v2
     (768-dim multilingual embeddings; BM25 + RRF completely removed)
  ✅ Phase 3 — FiD-inspired fusion (Izacard & Grave 2021): top-k=5 passages
     formatted as independent blocks with tier ordering for LLM recency bias
  ✅ Phase 4 — Rule-based reasoner → SemanticaReasoner (RECOMP-inspired)
     learned evidence selection with 5 evidence signals (E1-E5)
  ✅ NLLB completely removed — IndicTrans2 only (all 3 model variants)
  ✅ KG paradigm: KG+LLM synergy (Pan 2023) — KG enhances LLM, LLM enriches KG
  ✅ Modular RAG: 5 composable phases (ingest, context, retrieve, reason, generate)
  ✅ New modules: retrieval/, reasoning/, training/, kg/ (see folder structure)

Architecture:
  User Query
    ↓ Phase 1: KG ingestion (TranslationKnowledgeGraph)
    ↓ Phase 2: QueryGraphBuilder → KG subgraph (replaces flat token graph)
    ↓ Phase 3: MPNetRetriever → top-5 candidates (subgraph-constrained)
    ↓ Phase 3b: FiDFusion → structured multi-passage context block
    ↓ Phase 4: SemanticaReasoner → evidence-scored candidates
    ↓ Phase 5: Gemini/IndicTrans2 translation (FiD context injected)

Teacher path (distillation):
  Gemini → GeminiDistillation → teacher pairs → IndicTrans2 fine-tuning

Future (Phase 2 training):
  JointTrainer → MPNet ↔ IndicTrans2 co-training → rebuilt embeddings

Files untouched: app.py, .env, README.md
Files modified:  translation_engine.py (this file), requirements.txt
New files:       retrieval/mpnet_retriever.py, retrieval/fid_fusion.py,
                 reasoning/query_graph_builder.py, reasoning/semantica_reasoner.py,
                 training/distillation.py, training/joint_training.py,
                 kg/ontology_manager.py, kg/graph_enrichment.py
"""
import os
import json
import math
import re
import hashlib
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict
from pathlib import Path

import pandas as pd
import networkx as nx

logger = logging.getLogger("mt_engine")

# ── transformers.onnx compatibility shim ──────────────────────────────────────
# IndicTrans2's remote model code (trust_remote_code=True) imports from both
# the `transformers.onnx` top-level namespace AND its sub-modules:
#
#   from transformers.onnx import OnnxSeq2SeqConfigWithPast, FeaturesManager …
#   from transformers.onnx.utils import get_preprocessor
#   from transformers.onnx.features import FeaturesManager        (older remote code)
#
# Three failure modes depending on the installed transformers version:
#
#   A) transformers.onnx absent entirely
#      → `import transformers.onnx` raises ImportError
#      → our stub (plain ModuleType) has no __path__, so any sub-import
#        then raises "No module named '…utils'; 'transformers.onnx' is not a package"
#
#   B) transformers.onnx exists (≥ 4.45) but stripped of removed symbols
#      → top-level import succeeds; attribute-level ImportError on the
#        removed names (OnnxSeq2SeqConfigWithPast, OnnxConfigWithPast, PatchingSpec)
#
#   C) transformers.onnx.utils / .features absent (≥ 4.45 deleted them)
#      → sub-import raises ModuleNotFoundError even when (B) is handled
#
# Solution: one function that covers all three cases.
#   • Ensure the top-level module looks like a package (__path__ set).
#   • Patch every missing top-level attribute.
#   • Pre-register stub sub-modules (.utils, .features) in sys.modules so
#     Python never tries to find them on disk.
def _patch_transformers_onnx() -> None:
    import sys
    import types

    # ── top-level attributes IndicTrans2 remote code imports ──────────────────
    _TOP: dict = {
        "OnnxConfig":                lambda: type("OnnxConfig", (), {}),
        "OnnxConfigWithPast":        lambda: type("OnnxConfigWithPast", (), {}),
        "OnnxSeq2SeqConfigWithPast": lambda: type("OnnxSeq2SeqConfigWithPast", (), {}),
        "PatchingSpec":              lambda: type(
            "PatchingSpec", (), {"__init__": lambda self, *a, **kw: None}
        ),
        "FeaturesManager":           lambda: type(
            "FeaturesManager", (object,), {
                "get_supported_features_for_model_type": staticmethod(lambda *a, **kw: {})
            }
        ),
        # export / validate_model_outputs also lived in old transformers.onnx
        "export":                    lambda: (lambda *a, **kw: None),
        "validate_model_outputs":    lambda: (lambda *a, **kw: None),
    }

    # ── sub-module stubs (.utils and .features) ───────────────────────────────
    # Mirrors the complete public API of transformers/onnx/utils.py (pre-4.40).
    # All functions are no-ops; the ONNX export path is never exercised —
    # these imports appear only in class-definition code inside the remote
    # model file that runs at load time.
    def _make_utils_stub() -> types.ModuleType:
        m = types.ModuleType("transformers.onnx.utils")

        # compute_effective_axis_dimension(dimension, fixed_dimension,
        #                                  num_token_to_add=0) -> int
        # Used by OnnxConfig subclasses to resolve dynamic-vs-fixed axes.
        def _ceax(dimension, fixed_dimension, num_token_to_add=0):
            return fixed_dimension if (fixed_dimension is not None and fixed_dimension > 0) else dimension

        m.compute_effective_axis_dimension    = _ceax
        m.get_preprocessor                   = lambda *a, **kw: None
        m.flatten_output_collection_property = lambda name, field: {name: field}
        # ParameterFormat had Onnx / String / Bytes / Float / Int class attrs
        m.ParameterFormat = type(
            "ParameterFormat", (),
            {"Onnx": "onnx", "String": "string", "Bytes": "bytes",
             "Float": "float", "Int": "int", "default": "default"},
        )
        return m

    def _make_features_stub() -> types.ModuleType:
        m = types.ModuleType("transformers.onnx.features")
        m.FeaturesManager = _TOP["FeaturesManager"]()
        return m

    # ── shared post-import fixup applied to whichever module object we have ──
    def _fixup(mod: types.ModuleType) -> None:
        # 1. Make it look like a package so sub-imports don't raise
        #    "X is not a package".
        # FIX: use mod.__dict__ instead of hasattr()/getattr(). If `mod` is a
        # real transformers.onnx module backed by transformers' internal
        # _LazyModule, hasattr()/getattr() on a name it doesn't recognize
        # falls through to that module's __getattr__, which can cascade into
        # importing unrelated heavy submodules (the same mechanism behind the
        # "[transformers] Accessing `__path__` from .models.zoedepth..." /
        # "RuntimeError: operator torchvision::nms does not exist" noise —
        # and, observed directly while testing this fix, can hang outright).
        # `name in mod.__dict__` checks only concretely-set attributes and
        # never triggers __getattr__, since Python only calls a module's
        # __getattr__ after a __dict__ lookup miss (PEP 562).
        if "__path__" not in mod.__dict__:
            mod.__path__ = []
        # 2. Patch any missing top-level attrs.
        for name, factory in _TOP.items():
            if name not in mod.__dict__:
                setattr(mod, name, factory())
                logger.debug("transformers.onnx: patched missing attr '%s'", name)
        # 3. Pre-register sub-module stubs so Python never tries disk lookup.
        if "transformers.onnx.utils" not in sys.modules:
            utils = _make_utils_stub()
            sys.modules["transformers.onnx.utils"] = utils
            mod.utils = utils
        if "transformers.onnx.features" not in sys.modules:
            features = _make_features_stub()
            sys.modules["transformers.onnx.features"] = features
            mod.features = features

    # ── main dispatch ─────────────────────────────────────────────────────────
    try:
        import transformers.onnx as _onnx_mod   # case B: module exists (maybe stripped)
        _fixup(_onnx_mod)
    except ImportError:
        # case A: module entirely absent — build and register a fresh stub
        stub = types.ModuleType("transformers.onnx")
        stub.__path__    = []                   # ← must be set BEFORE _fixup
        stub.__package__ = "transformers.onnx"
        sys.modules["transformers.onnx"] = stub
        try:
            import transformers as _tr
            _tr.onnx = stub
        except Exception:
            pass
        _fixup(stub)
        logger.debug("transformers.onnx full stub injected (module absent).")

_patch_transformers_onnx()


# ─────────────────────────────────────────────────────────────────────────────
# Compatibility shim: transformers.tokenization_utils.PreTrainedTokenizerBase
# ─────────────────────────────────────────────────────────────────────────────
# IndicTransToolkit/collator.py (imported eagerly by IndicTransToolkit/__init__.py,
# which is what `from IndicTransToolkit import IndicProcessor` actually triggers)
# does:
#     from transformers.tokenization_utils import PreTrainedTokenizerBase
#
# transformers >= 5.0 removed this re-export from `tokenization_utils` — the
# class now lives only in `tokenization_utils_base` (still exported there).
# The result is `ImportError: cannot import name 'PreTrainedTokenizerBase'
# from 'transformers.tokenization_utils'`, raised from collator.py, which
# propagates out of IndicTransToolkit/__init__.py and makes the ENTIRE
# package — including IndicProcessor, which has nothing to do with the
# collator — fail to import.
#
# Every `from IndicTransToolkit import IndicProcessor` in this file (both
# _load_indictrans2 for inference and _get_train_indic_processor for
# training) is wrapped in try/except and silently falls back to `ip = None`
# (the degraded "<src> <tgt> text" prefix path) when this happens — which is
# exactly the "Without this, translation silently uses the degraded lang-code
# prefix fallback" scenario requirements.txt warns about, and a contributing
# cause of the SRC/TGT-vocab generator-forward failures.
#
# Fix: re-inject the class into transformers.tokenization_utils from
# tokenization_utils_base, where it still lives — before IndicTransToolkit is
# ever imported.
def _patch_transformers_tokenization_utils() -> None:
    try:
        import transformers.tokenization_utils as _tu
        if not hasattr(_tu, "PreTrainedTokenizerBase"):
            from transformers.tokenization_utils_base import PreTrainedTokenizerBase as _PTB
            _tu.PreTrainedTokenizerBase = _PTB
            logger.debug(
                "transformers.tokenization_utils: patched missing "
                "PreTrainedTokenizerBase re-export (transformers >= 5.0)."
            )
    except Exception as e:
        logger.debug("transformers.tokenization_utils patch skipped: %s", e)


_patch_transformers_tokenization_utils()


# ─────────────────────────────────────────────────────────────────────────────
# Compatibility shim: "IndicTransTokenizer has no attribute '_special_tokens_map'"
# ─────────────────────────────────────────────────────────────────────────────
# transformers >= 5.0 refactored PreTrainedTokenizerBase so that
# __setattr__/__getattr__ intercept any name in SPECIAL_TOKENS_ATTRIBUTES
# (unk_token, bos_token, eos_token, pad_token, sep_token, cls_token,
# mask_token, ...) and read/write it via self._special_tokens_map — a dict
# created only inside PreTrainedTokenizerBase.__init__ (source comment:
# "V5: Separate storage for named special tokens and extra special tokens").
#
# AI4Bharat's tokenization_indictrans.py (the trust_remote_code=True class for
# every ai4bharat/indictrans2-* checkpoint) sets
#     self.unk_token = unk_token
#     self.bos_token = bos_token
#     self.eos_token = eos_token
#     self.pad_token = pad_token
# (then reads them back, e.g. self.unk_token_id = self.src_encoder[self.unk_token])
# BEFORE calling super().__init__() — exactly the call that creates
# _special_tokens_map. Under transformers >= 5.0 the very first of those
# assignments raises:
#     AttributeError: IndicTransTokenizer has no attribute '_special_tokens_map'
# which is caught upstream and surfaces as "Inference failed for
# ai4bharat/indictrans2-en-indic-1B: ..." / "FTInferenceEngine: failed to
# load ... — IndicTransTokenizer has no attribute _special_tokens_map" —
# i.e. the tokenizer NEVER constructs, IndicTrans2 NEVER works, and every
# translation falls through to the LLM fallback chain.
#
# requirements.txt now pins transformers<5.0 (where this refactor doesn't
# exist), but that alone isn't sufficient defense: other already-installed
# packages, a partial/failed upgrade, or a future transformers release could
# still leave >=5.0 resolved. This shim makes __setattr__/__getattr__
# self-heal by lazily creating _special_tokens_map / _extra_special_tokens /
# verbose the first time they're touched, so the early pre-super().__init__()
# assignments in remote tokenizer code no longer crash — regardless of which
# transformers version is actually installed (a no-op under <5.0, where these
# attributes are already initialized differently).
def _patch_tokenizer_special_tokens_map() -> None:
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase as _PTB
    except Exception as e:
        logger.debug("tokenizer _special_tokens_map patch skipped (no PreTrainedTokenizerBase): %s", e)
        return

    if getattr(_PTB, "_anthropic_special_tokens_map_patched", False):
        return

    _orig_setattr = _PTB.__setattr__
    _orig_getattr = getattr(_PTB, "__getattr__", None)
    if _orig_getattr is None:
        # Pre-V5 transformers: __getattr__ isn't overridden on PreTrainedTokenizerBase
        # at all, so the failure mode this shim targets can't occur. Nothing to do.
        return

    def _ensure_init(self) -> None:
        d = self.__dict__
        if "_special_tokens_map" not in d:
            object.__setattr__(
                self, "_special_tokens_map",
                dict.fromkeys(getattr(self, "SPECIAL_TOKENS_ATTRIBUTES", ())),
            )
        if "_extra_special_tokens" not in d:
            object.__setattr__(self, "_extra_special_tokens", [])
        if "verbose" not in d:
            object.__setattr__(self, "verbose", False)

    def _patched_setattr(self, key, value):
        _ensure_init(self)
        return _orig_setattr(self, key, value)

    def _patched_getattr(self, key):
        _ensure_init(self)
        return _orig_getattr(self, key)

    _PTB.__setattr__ = _patched_setattr
    _PTB.__getattr__ = _patched_getattr
    _PTB._anthropic_special_tokens_map_patched = True
    logger.debug(
        "transformers.PreTrainedTokenizerBase: patched __setattr__/__getattr__ "
        "to self-initialize _special_tokens_map (transformers >= 5.0 compat "
        "for trust_remote_code tokenizers like IndicTransTokenizer)."
    )


_patch_tokenizer_special_tokens_map()
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
#
# ─────────────────────────────────────────────────────────────────────────────
# V3: _get_st_model() replaced by retrieval.indic_retriever.get_indic_model()
# Fallback chain: IndicSBERT (L3Cube) → LaBSE → mpnet-multilingual
def _get_st_model():
    """
    V3: Delegates to indic_retriever which tries the full fallback chain:
      1. l3cube-pune/indic-sentence-bert-nli  (IndicSBERT, 10 Indic langs + EN)
      2. sentence-transformers/LaBSE          (Google 109-lang cross-lingual)
      3. paraphrase-multilingual-mpnet-base-v2 (safe baseline)
      3. paraphrase-multilingual-mpnet-base-v2 (safe baseline)
    """
    try:
        from retrieval.indic_retriever import get_indic_model
        return get_indic_model()
    except Exception:
        # hard fallback: load mpnet directly so nothing downstream breaks
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")


# ─────────────────────────────────────────────────────────────────────────────
# LangChain FAISS vector store (optional — graceful fallback to numpy cosine)
# ─────────────────────────────────────────────────────────────────────────────
_LANGCHAIN_AVAILABLE = False
try:
    from langchain_community.vectorstores import FAISS
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    _LANGCHAIN_AVAILABLE = True
except ImportError:
    pass   # will fall back to direct numpy dot-product search


# ─────────────────────────────────────────────────────────────────────────────
# V2: BM25 REMOVED — MPNet-only semantic retrieval
# BM25 + RRF was the V1 hybrid approach. V2 drops BM25 entirely because:
# 1. MPNet multilingual handles cross-script token matching natively
# 2. BM25 was English-tokeniser-optimised and degraded on Devanagari/Nastaliq
# 3. MPNet paraphrase training replaces the "keyword overlap" signal of BM25
# ─────────────────────────────────────────────────────────────────────────────
_BM25_AVAILABLE = False   # V2: deliberately disabled


# ─────────────────────────────────────────────────────────────────────────────
# V2 module imports — new retrieval / reasoning / training / kg packages
# ─────────────────────────────────────────────────────────────────────────────
_v2_modules_loaded  = False
_MPNetRetriever     = None
_FiDFusion          = None
_QueryGraphBuilder  = None
_SemanticaReasoner  = None
_OntologyManager    = None
_GraphEnrichment    = None

def _load_v2_modules():
    global _v2_modules_loaded
    global _MPNetRetriever, _FiDFusion
    global _QueryGraphBuilder, _SemanticaReasoner
    global _OntologyManager, _GraphEnrichment

    if _v2_modules_loaded:
        return

    try:
        from retrieval.mpnet_retriever import MPNetRetriever as _M
        from retrieval.fid_fusion      import FiDFusion      as _F
        _MPNetRetriever = _M
        _FiDFusion      = _F
        logger.info("V2: retrieval modules loaded (MPNetRetriever + FiDFusion)")
    except ImportError as e:
        logger.warning("V2 retrieval modules unavailable (%s) — using built-in fallback", e)

    try:
        from reasoning.query_graph_builder import QueryGraphBuilder as _QGB
        from reasoning.semantica_reasoner  import SemanticaReasoner  as _SR
        _QueryGraphBuilder = _QGB
        _SemanticaReasoner = _SR
        logger.info("V2: reasoning modules loaded (QueryGraphBuilder + SemanticaReasoner)")
    except ImportError as e:
        logger.warning("V2 reasoning modules unavailable (%s) — using V1 rule-based reasoning", e)

    try:
        from kg.ontology_manager import OntologyManager as _OM
        from kg.graph_enrichment import GraphEnrichment as _GE
        _OntologyManager = _OM
        _GraphEnrichment = _GE
        logger.info("V2: kg enrichment modules loaded")
    except ImportError as e:
        logger.warning("V2 kg modules unavailable (%s)", e)

    _v2_modules_loaded = True


# Load V2 modules at import time (graceful fallback if missing)
_load_v2_modules()


# ─────────────────────────────────────────────────────────────────────────────
# LangGraph workflow (orchestrates the 5-phase pipeline as a typed state graph)
# ─────────────────────────────────────────────────────────────────────────────
_LANGGRAPH_AVAILABLE = False
try:
    from langgraph.graph import StateGraph, END
    from typing import TypedDict
    _LANGGRAPH_AVAILABLE = True
except ImportError:
    pass   # pipeline falls back to direct method calls


# ─────────────────────────────────────────────────────────────────────────────
# KG imports — loaded lazily
# ─────────────────────────────────────────────────────────────────────────────
def _load_kg_modules():
    from kg.kg import GraphBuilder, GraphAnalyzer, CentralityCalculator
    from kg.context import ContextGraph, RetrievedContext   # ContextRetriever removed — unused in V2
    from kg.reasoning import (
        Reasoner, Rule, Fact, RuleType,
        ExplanationGenerator, ReasoningStep, ReasoningPath,
        InferenceResult,
    )
    from kg.semantic_extract import NamedEntityRecognizer   # TripletExtractor removed — unused in V2
    return (
        GraphBuilder, GraphAnalyzer, CentralityCalculator,
        ContextGraph, ContextRetriever, RetrievedContext,
        Reasoner, Rule, Fact, RuleType,
        ExplanationGenerator, ReasoningStep, ReasoningPath,
        InferenceResult,
        NamedEntityRecognizer, TripletExtractor,
    )

GraphBuilder = GraphAnalyzer = CentralityCalculator = None
ContextGraph = RetrievedContext = None
ContextRetriever = None   # V2: unused, kept for import compatibility only
Reasoner = Rule = Fact = RuleType = None
ExplanationGenerator = ReasoningStep = ReasoningPath = InferenceResult = None
NamedEntityRecognizer = None
TripletExtractor = None   # V2: unused, kept for import compatibility only
_kg_loaded = False

def _require_kg():
    global _kg_loaded
    global GraphBuilder, GraphAnalyzer, CentralityCalculator
    global ContextGraph, ContextRetriever, RetrievedContext
    global Reasoner, Rule, Fact, RuleType
    global ExplanationGenerator, ReasoningStep, ReasoningPath, InferenceResult
    global NamedEntityRecognizer, TripletExtractor
    if not _kg_loaded:
        (
            GraphBuilder, GraphAnalyzer, CentralityCalculator,
            ContextGraph, ContextRetriever, RetrievedContext,
            Reasoner, Rule, Fact, RuleType,
            ExplanationGenerator, ReasoningStep, ReasoningPath,
            InferenceResult,
            NamedEntityRecognizer, TripletExtractor,
        ) = _load_kg_modules()
        _kg_loaded = True


# CoT mode is permanently FULL — no other modes exist.
# Reasoning: Qwen3-235B-A22B (Groq) always re-ranks candidates.
#            Gemini 3.1 Pro always runs self-correction.
#            Disabling either degrades translation quality unacceptably.
class CoTMode:
    """Permanent stub — only FULL mode is supported."""
    FULL   = "full"
    RERANK = "full"   # alias kept for import compatibility — resolves to FULL
    PROMPT = "full"   # alias kept for import compatibility — resolves to FULL

    def __init__(self, value: str = "full"):
        self.value = "full"   # always FULL regardless of input

    def __eq__(self, other):
        return True           # all CoTMode instances are equal (all are FULL)

    def __hash__(self):
        return hash("full")

# V2: NLLB removed — IndicTrans2 only. All lang-code lookups use INDICTRANS2_LANG_CODES below.
# All translation uses ai4bharat/indictrans2-* variants only.

# ─────────────────────────────────────────────────────────────────────────────
# FTInferenceEngine  (unchanged from original)
# ─────────────────────────────────────────────────────────────────────────────
class FTInferenceEngine:
    _PAIR_DIRS: Dict[str, str] = {
        "english_hindi": "./ft_model_en_hi",
        "hindi_english": "./ft_model_hi_en",
        "english_urdu":  "./ft_model_en_ur",
        "urdu_english":  "./ft_model_ur_en",
        "hindi_urdu":    "./ft_model_hi_ur",
        "urdu_hindi":    "./ft_model_ur_hi",
    }

    def __init__(self, models_root: str = "."):
        self._root   = os.path.abspath(models_root)
        self._cache: Dict[str, Optional[Dict]] = {}
        self._available: Dict[str, str] = {}
        self._load_failure_reason: str = ""   # set when a _load() call fails
        self._scan()

    def _scan(self) -> None:
        self._available = {}
        for pair_key, rel_dir in self._PAIR_DIRS.items():
            abs_dir = os.path.join(self._root, rel_dir.lstrip("./"))
            marker  = os.path.join(abs_dir, "adapter_config.json")
            # Require actual LoRA weights — config-only dirs have no loadable model
            has_weights = (
                os.path.isfile(os.path.join(abs_dir, "adapter_model.safetensors")) or
                os.path.isfile(os.path.join(abs_dir, "adapter_model.bin"))
            )
            if os.path.isfile(marker) and has_weights:
                self._available[pair_key] = abs_dir
        logger.info(
            "FTInferenceEngine: found %d/%d adapters: %s",
            len(self._available), len(self._PAIR_DIRS),
            list(self._available.keys()),
        )

    def available_pairs(self) -> List[str]:
        return list(self._available.keys())

    def rescan(self) -> None:
        """Re-scan the adapter directories and clear the model cache.

        Must be called after ingest_csv() training writes a new adapter so
        that subsequent translate() calls pick up the newly-saved weights.

        Two-stage reset is required:
          1. _available must be rebuilt — _scan() does this but does NOT
             touch _cache.
          2. _cache must be cleared — _load() writes cache[pair] = None for
             every pair absent from _available.  A stale None entry is checked
             BEFORE _available, so _scan() alone cannot surface a new adapter
             for a pair that was ever looked up before the adapter existed.
        """
        self._cache = {}        # drop all None-sentinels and loaded models
        self._scan()            # rebuild _available from disk

    def is_available(self, src_lang: str, tgt_lang: str) -> bool:
        return self._pair_key(src_lang, tgt_lang) in self._available

    @staticmethod
    def _pair_key(src_lang: str, tgt_lang: str) -> str:
        return f"{src_lang.lower()}_{tgt_lang.lower()}"

    def _load(self, pair_key: str) -> Optional[Dict]:
        if pair_key in self._cache:
            return self._cache[pair_key]
        abs_dir = self._available.get(pair_key)
        if abs_dir is None:
            self._cache[pair_key] = None
            return None
        adapter_cfg_path = os.path.join(abs_dir, "adapter_config.json")
        try:
            with open(adapter_cfg_path, "r", encoding="utf-8") as f:
                adapter_cfg = json.load(f)
            base_model = adapter_cfg.get("base_model_name_or_path",
                                         "ai4bharat/indictrans2-indic-indic-1B")
        except Exception as e:
            logger.warning("FTInferenceEngine: could not read adapter_config for %s: %s", pair_key, e)
            self._cache[pair_key] = None
            return None
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer as _AT
            from peft import PeftModel
        except ImportError as e:
            logger.warning("FTInferenceEngine: missing dependency (%s)", e)
            self._cache[pair_key] = None
            return None
        try:
            logger.info("FTInferenceEngine: loading IndicTrans2 adapter %s from %s …",
                        pair_key, abs_dir)
            # Try IndicProcessor for correct preprocessing
            ip = None
            try:
                from IndicTransToolkit import IndicProcessor
                ip = IndicProcessor(inference=True)
            except ImportError:
                pass

            import warnings as _w
            with _w.catch_warnings():
                _w.filterwarnings("ignore")
                # IndicTrans2 only — tokenizer must be loaded from the base model
                tokenizer = _AT.from_pretrained(base_model, trust_remote_code=True)
                # Load base model (IndicTrans2)
                dtype = torch.float16 if torch.cuda.is_available() else torch.float32
                base  = AutoModelForSeq2SeqLM.from_pretrained(
                    base_model, torch_dtype=dtype, trust_remote_code=True)
            model = PeftModel.from_pretrained(base, abs_dir)
            model.eval()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device)

            parts    = pair_key.split("_")
            src_code = INDICTRANS2_LANG_CODES.get(parts[0], "eng_Latn")
            tgt_code = INDICTRANS2_LANG_CODES.get(parts[1], "hin_Deva")

            entry = {
                "tokenizer": tokenizer,
                "model":     model,
                "device":    device,
                "src_code":  src_code,
                "tgt_code":  tgt_code,
                "ip":        ip,
            }
            self._cache[pair_key] = entry
            return entry
        except Exception as e:
            logger.warning("FTInferenceEngine: failed to load %s — %s", pair_key, e)
            self._cache[pair_key] = None
            # Signal the failure reason so callers can surface it to the UI
            self._load_failure_reason = (
                f"Adapter '{pair_key}' failed to load: {e}. "
                "This usually means the base model (ai4bharat/indictrans2-*) "
                "could not be downloaded. The cloud LLM will be used instead."
            )
            return None

    def translate(self, text: str, src_lang: str, tgt_lang: str,
                  max_new_tokens: int = 256, num_beams: int = 4) -> Optional[str]:
        if not text or not text.strip():
            return None
        pair_key = self._pair_key(src_lang, tgt_lang)
        entry    = self._load(pair_key)
        if entry is None:
            return None
        try:
            src_code = entry["src_code"]
            tgt_code = entry["tgt_code"]
            result = _it2_run(entry, text, src_code, tgt_code,
                              max_new_tokens=max_new_tokens, num_beams=num_beams)
            return result.strip() or None
        except Exception as e:
            logger.warning("FTInferenceEngine inference failed for %s: %s", pair_key, e)
            return None


# ─────────────────────────────────────────────────────────────────────────────
# LLM model registry (unchanged)
# ─────────────────────────────────────────────────────────────────────────────
# ── Translation: three direction-specific IndicTrans2 variants ────────────
#   EN → HI/UR  :  indictrans2-en-indic-1B
#   HI/UR → EN  :  indictrans2-indic-en-1B
#   HI ↔ UR     :  indictrans2-indic-indic-1B
# The correct variant is auto-selected at translation time by _get_indictrans2_model().
# ── Reasoning: Qwen3-235B-A22B (MoE, 235B total / 22B active) ───────────────
# ── Refinement: Gemini 2.5 Flash (self-correction pass) ─────────────────────
# ── Fixed model registry (no other models permitted) ─────────────────────────
# Translation : IndicTrans2 — direction auto-selected, never overridden
# Reasoning   : Qwen3-235B-A22B via Groq API (CoT reranking only)
# Correction  : gemini-2.5-pro (Gemini 3.1 Pro) — self-correction pass only
LLM_MODELS: Dict[str, str] = {
    "translation":             "ai4bharat/indictrans2-en-indic-1B",
    "translation_en_indic":   "ai4bharat/indictrans2-en-indic-1B",
    "translation_indic_en":   "ai4bharat/indictrans2-indic-en-1B",
    "translation_indic_indic":"ai4bharat/indictrans2-indic-indic-1B",
    "reasoning":               "qwen/qwen3-32b",       # Groq — 32B is the largest Qwen3 Groq supports
    "refinement":              "gemini-2.5-flash",     # Gemini 2.5 Flash — self-correction pass only
}
_MODEL_PROVIDER: Dict[str, str] = {
    "translation":             "indictrans2",
    "translation_en_indic":   "indictrans2",
    "translation_indic_en":   "indictrans2",
    "translation_indic_indic":"indictrans2",
    "reasoning":               "groq",
    "refinement":              "gemini",
}
_UI_ALIAS_MAP: Dict[str, str] = {
    "indictrans2": LLM_MODELS["translation"],
    "qwen":        LLM_MODELS["reasoning"],
    "qwen3-235b":  LLM_MODELS["reasoning"],
}

def _groq_api_key() -> Optional[str]:      return os.environ.get("GROQ_API_KEY") or None
def _gemini_api_key() -> Optional[str]:    return os.environ.get("GEMINI_API_KEY") or None
def _hf_api_key() -> Optional[str]:        return os.environ.get("HF_TOKEN") or None

_GROQ_BASE_URL = "https://api.groq.com/openai/v1"

_GROQ_TPM_LIMITS: dict = {
    # (tokens per minute) per model — UPDATED per user request, NOT verified
    # against an actual Groq account tier. If your real limit is lower than
    # this, requests will be rejected with HTTP 429 by Groq's servers
    # regardless of what this dict says.
    "qwen/qwen3-32b":              20_000,   # was 6_000
    "qwen-qwen3-32b":              20_000,   # was 6_000
    "llama-3.3-70b-versatile":    12_000,
    "llama3-70b-8192":            12_000,
    "mixtral-8x7b-32768":         20_000,
}
_GROQ_DEFAULT_TPM = 20_000   # safe default when model not in table

def _groq_est_tokens(text: str) -> int:
    """Rough token estimate: ~0.75 tokens per word (BPE average)."""
    return max(1, int(len(text.split()) * 1.35))

def _groq_safe_max_tokens(model_id: str, prompt: str) -> int:
    """
    Compute a safe max_tokens value that keeps total tokens per request
    well under the model's TPM cap so we don't burn the entire per-minute
    budget in one call.

    Strategy:
      - Estimate prompt tokens (rough word-count proxy)
      - Budget = min(TPM_LIMIT * 0.70, 4096) so each call uses at most 70%
        of the per-minute quota, leaving room for parallel calls
      - max_tokens = max(64, budget - prompt_tokens)
      - Hard floor of 64 so we always get at least a minimal response
    """
    tpm     = _GROQ_TPM_LIMITS.get(model_id, _GROQ_DEFAULT_TPM)
    budget  = min(int(tpm * 0.70), 4096)
    p_toks  = _groq_est_tokens(prompt)
    allowed = max(64, budget - p_toks)
    return min(allowed, 4096)

def _groq_truncate_prompt(prompt: str, model_id: str, headroom: int = 300) -> str:
    """
    If the prompt alone would exceed 70% of the TPM budget, truncate it
    from the middle (preserving the instruction at the start and the source
    sentence at the end) so the request stays within limits.
    """
    tpm      = _GROQ_TPM_LIMITS.get(model_id, _GROQ_DEFAULT_TPM)
    max_ptok = int(tpm * 0.70) - headroom   # leave headroom for completion
    if _groq_est_tokens(prompt) <= max_ptok:
        return prompt   # already fits

    # Truncate: keep first third and last third, remove middle context
    words      = prompt.split()
    keep_each  = max(50, max_ptok // 3)
    head       = " ".join(words[:keep_each])
    tail       = " ".join(words[-keep_each:])
    truncated  = head + " [...context truncated to fit token limit...] " + tail
    logger.warning(
        "_groq_truncate_prompt: prompt truncated from %d to ~%d tokens for %s",
        len(words), _groq_est_tokens(truncated), model_id,
    )
    return truncated

def _call_groq(model_id: str, prompt: str, timeout: int = 90) -> str:
    import urllib.request, urllib.error, json as _j
    api_key = _groq_api_key()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set.")
    # Truncate prompt if it would push us over the TPM limit
    prompt = _groq_truncate_prompt(prompt, model_id)
    safe_max = _groq_safe_max_tokens(model_id, prompt)
    payload = _j.dumps({
        "model": model_id, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3, "max_tokens": safe_max, "stream": False,
    }).encode()
    req = urllib.request.Request(
        f"{_GROQ_BASE_URL}/chat/completions", data=payload,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}",
                 "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = _j.loads(resp.read())
    except urllib.error.HTTPError as http_err:
        try:
            body = _j.loads(http_err.read().decode())
            msg  = body.get("error", {}).get("message", str(body))
        except Exception:
            msg = str(http_err)
        raise RuntimeError(f"HTTP {http_err.code} from Groq (model={model_id}): {msg}")
    if "error" in data:
        err = data["error"]
        raise RuntimeError(f"Groq API error: {err.get('message', str(err)) if isinstance(err, dict) else err}")
    return data["choices"][0]["message"]["content"].strip()

_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

def _call_gemini(model_id: str, prompt: str, timeout: int = 90,
                 tgt_lang: str = "") -> str:
    import urllib.request, urllib.error, json as _j
    api_key = _gemini_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set.")

    # Build system instruction — critical for Urdu to enforce Arabic script
    # Gemini ignores script instructions in the user turn; systemInstruction
    # is a hard constraint processed before the user message.
    system_parts: List[Dict] = []
    if tgt_lang.lower() in ("urdu", "ur", "urd"):
        system_parts = [{"text": (
            "You are an expert Urdu translator. "
            "You MUST output ONLY Urdu text in Nastaliq Arabic script (نستعلیق). "
            "NEVER use Roman Urdu, NEVER use Devanagari, NEVER use English. "
            "Every single character of your translation output must be in the "
            "Unicode Arabic block (U+0600–U+06FF) or its presentation forms. "
            "Use correct Urdu punctuation: ۔ for period, ؟ for question mark, ، for comma."
        )}]
    elif tgt_lang.lower() in ("hindi", "hi", "hin"):
        system_parts = [{"text": (
            "You are an expert Hindi translator. "
            "You MUST output ONLY Hindi text in Devanagari script. "
            "NEVER use Roman transliteration. "
            "Every character of your output must be in the Unicode Devanagari block (U+0900–U+097F)."
        )}]

    body: Dict = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 4096},
    }
    if system_parts:
        body["systemInstruction"] = {"parts": system_parts}

    payload = _j.dumps(body).encode()
    url = f"{_GEMINI_BASE_URL}/{model_id}:generateContent?key={api_key}"
    req = urllib.request.Request(url, data=payload,
                                  headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = _j.loads(resp.read())
    except urllib.error.HTTPError as http_err:
        try:
            err_body = _j.loads(http_err.read().decode())
            msg  = err_body.get("error", {}).get("message", str(err_body))
        except Exception:
            msg = str(http_err)
        raise RuntimeError(f"HTTP {http_err.code} from Gemini (model={model_id}): {msg}")
    if "error" in data:
        err = data["error"]
        raise RuntimeError(f"Gemini API error: {err.get('message', str(err)) if isinstance(err, dict) else err}")
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError) as e:
        raise RuntimeError(f"Gemini unexpected response format: {data}") from e

def _resolve_model_id(model_tag: str) -> str:
    if model_tag in LLM_MODELS:       return LLM_MODELS[model_tag]
    if model_tag in _UI_ALIAS_MAP:    return _UI_ALIAS_MAP[model_tag]
    for v in LLM_MODELS.values():
        if v == model_tag:            return model_tag
    return model_tag


def _get_indictrans2_model(src_lang: str, tgt_lang: str) -> str:
    """
    Select the correct IndicTrans2 variant based on the translation direction.

    Direction mapping:
      English  → Hindi / Urdu  :  indictrans2-en-indic-1B
      Hindi / Urdu → English   :  indictrans2-indic-en-1B
      Hindi ↔ Urdu             :  indictrans2-indic-indic-1B
    """
    sl = src_lang.lower()
    tl = tgt_lang.lower()
    if sl == "english" and tl in ("hindi", "urdu"):
        return LLM_MODELS["translation_en_indic"]
    if sl in ("hindi", "urdu") and tl == "english":
        return LLM_MODELS["translation_indic_en"]
    if sl in ("hindi", "urdu") and tl in ("hindi", "urdu"):
        return LLM_MODELS["translation_indic_indic"]
    # safe fallback for any unexpected pair
    logger.warning(
        "_get_indictrans2_model: unexpected pair %s→%s, using en-indic variant", sl, tl
    )
    return LLM_MODELS["translation_en_indic"]

def _get_provider_for_model(model_id: str) -> str:
    for role, mid in LLM_MODELS.items():
        if mid == model_id:
            return _MODEL_PROVIDER.get(role, "groq")
    if "gemini" in model_id.lower():  return "gemini"
    return "groq"

# ── IndicTrans2 singleton cache ───────────────────────────────────────────────
# Each of the three model variants is loaded ONCE on first use and kept in
# memory.  Reloading on every call would cost 5-10 s per translation.
_IT2_CACHE: Dict[str, Dict] = {}   # model_id → {"tokenizer": ..., "model": ..., "device": ...}


# ─────────────────────────────────────────────────────────────────────────────
# Compatibility shim: IndicTrans2 tie_weights / transformers ≥ 4.44
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# transformers ≥ 4.44 changed _load_pretrained_model to call
#     model.tie_weights(missing_keys=missing_keys)
# transformers ≥ 4.51 added recompute_mapping= to the same call.
# IndicTrans2's custom IndicTransForConditionalGeneration.tie_weights() only
# accepts `self` — no **kwargs — so from_pretrained() crashes with:
#     "tie_weights() got an unexpected keyword argument 'missing_keys'"
#     "tie_weights() got an unexpected keyword argument 'recompute_mapping'"
#
# Each of the three IndicTrans2 variants (en-indic, indic-en, indic-indic)
# loads its OWN separate copy of modeling_indictrans.py via trust_remote_code,
# creating three independent class objects — ALL must be patched.
# ─────────────────────────────────────────────────────────────────────────────
def _patch_it2_tie_weights() -> None:
    """
    Patch tie_weights() on EVERY IndicTransForConditionalGeneration class
    currently in sys.modules to accept **kwargs.

    BUG FIXED: original used `return` inside the loop which stopped after
    finding the first already-patched module (e.g. en-indic already done),
    leaving indic-indic and indic-en unpatched → tie_weights() crash.

    CLOSURE FIX: lambda inside a loop captures variable name not value —
    factory function gives each patched class its own private reference
    to its original tie_weights.
    """
    import sys
    import inspect as _insp

    def _make_patched_tw(original_tw):
        """Factory: binds original_tw by value, not by loop-variable reference."""
        return lambda self, **_kw: original_tw(self)

    patched_count = 0
    for _mod_name, _mod in list(sys.modules.items()):
        if _mod is None:
            continue
        if "indictrans" not in _mod_name.lower() and "modeling_indic" not in _mod_name.lower():
            continue
        _cls = getattr(_mod, "IndicTransForConditionalGeneration", None)
        if _cls is None:
            continue
        _tw = getattr(_cls, "tie_weights", None)
        if _tw is None:
            continue
        # Already patched? Skip this module but KEEP going through the loop.
        try:
            _sig = _insp.signature(_tw)
            if any(
                p.kind == _insp.Parameter.VAR_KEYWORD
                for p in _sig.parameters.values()
            ):
                continue          # ← was `return` — FIXED: must not stop loop
        except (ValueError, TypeError):
            continue              # ← was `return` — FIXED: must not stop loop
        # Patch using factory to avoid lambda closure bug.
        _cls.tie_weights = _make_patched_tw(_cls.tie_weights)
        patched_count += 1
        logger.info(
            "_patch_it2_tie_weights: patched '%s' "
            "(transformers kwarg compatibility)", _mod_name,
        )
        # ← NO return here — continue to patch all remaining variants

    if patched_count == 0:
        logger.debug(
            "_patch_it2_tie_weights: no unpatched IndicTransForConditionalGeneration "
            "found — either all already patched or tokenizer not yet loaded"
        )
def _load_indictrans2(model_id: str) -> Dict:
    """Load (or return cached) an IndicTrans2 model+tokenizer+IndicProcessor triple."""
    if model_id in _IT2_CACHE:
        return _IT2_CACHE[model_id]
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    import torch
    hf_token = _hf_api_key()   # reads HF_TOKEN from .env

    # Try to load IndicProcessor from the official IndicTransTokenizer package.
    # This is the CORRECT pre/post-processing layer for IndicTrans2.
    ip = None
    try:
        from IndicTransToolkit import IndicProcessor
        ip = IndicProcessor(inference=True)
        logger.info("IndicProcessor loaded — using proper IndicTrans2 preprocessing.")
    except Exception as e:
        logger.error(f"IndicProcessor failed: {e}")
        ip = None

    logger.info("Loading IndicTrans2 %s (first use — this takes ~30 s)…", model_id)
    import warnings as _w
    try:
        with _w.catch_warnings():
            _w.filterwarnings("ignore")
            tok = AutoTokenizer.from_pretrained(
                model_id, trust_remote_code=True,
                token=hf_token,
            )
    except Exception as load_err:
        logger.error("_load_indictrans2: tokenizer load failed for %s — %s", model_id, load_err)
        return None  # type: ignore[return-value]  # type: ignore[return-value]

    # Patch tie_weights BEFORE model load — tokenizer download above has now
    # imported modeling_indictrans.py into sys.modules via trust_remote_code.
    _patch_it2_tie_weights()

    try:
        with _w.catch_warnings():
            _w.filterwarnings("ignore")
            mdl = AutoModelForSeq2SeqLM.from_pretrained(
                model_id, trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                token=hf_token,
            )
    except Exception as load_err:
        logger.error("_load_indictrans2: model load failed for %s — %s", model_id, load_err)
        return None  # type: ignore[return-value]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mdl = mdl.to(device)
    mdl.eval()
    entry = {"tokenizer": tok, "model": mdl, "device": device, "ip": ip}
    _IT2_CACHE[model_id] = entry
    logger.info("IndicTrans2 %s loaded on %s.", model_id, device)
    return entry


def _call_openrouter(model_id: str, prompt: str, timeout: int = 90,
                     src_lang: str = "", tgt_lang: str = "") -> str:
    provider = _get_provider_for_model(model_id)

    if provider == "indictrans2":
        # Load once, reuse from _IT2_CACHE on every subsequent call.
        import torch
        if not src_lang or not tgt_lang:
            logger.warning(
                "IndicTrans2 called without src/tgt lang — falling back to Groq reasoning model"
            )
            return _call_groq(LLM_MODELS["reasoning"], prompt, timeout=timeout)
        src_code = INDICTRANS2_LANG_CODES.get(src_lang.lower(), "hin_Deva")
        tgt_code = INDICTRANS2_LANG_CODES.get(tgt_lang.lower(), "eng_Latn")
        entry = _load_indictrans2(model_id)
        if entry is None:
            logger.error(
                "_call_openrouter: IndicTrans2 model failed to load — "
                "falling back to Groq reasoning model"
            )
            return _call_groq(LLM_MODELS["reasoning"], prompt, timeout=timeout)
        return _it2_run(entry, prompt, src_code, tgt_code)

    if provider == "gemini":
        return _call_gemini(model_id, prompt, timeout=timeout, tgt_lang=tgt_lang)
    # Default: Groq (Qwen3-235B-A22B reasoning)
    return _call_groq(model_id, prompt, timeout=timeout)

_RETRY_AFTER_RE = re.compile(r"try again in (\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_MAX_RETRY_WAIT_SEC = 45.0   # cap a single backoff sleep — don't hang the UI indefinitely

def call_ollama(model_tag: str, prompt: str, timeout: int = 300,
                src_lang: str = "", tgt_lang: str = "",
                max_retries: int = 1) -> str:
    """
    Single-shot inference call (with a small bounded retry for transient
    provider errors).
    Routing: IndicTrans2 → local HF  |  Gemini 3.1 Pro → Gemini API  |  Qwen → Groq

    Retry behaviour (max_retries attempts beyond the first, default 1):
      - HTTP 429 (rate limit): Groq includes "Please try again in X.Ys" in the
        error message. Sleep for that long (capped at _MAX_RETRY_WAIT_SEC),
        then retry once. Without this, a transient per-minute TPM limit
        immediately produced "[LLM error: ...]", which propagated into the
        translation/CoT trace AND — for the Urdu force-script re-prompt and
        the chrF self-correction pass — triggered an IMMEDIATE second call to
        the SAME still-rate-limited model with zero delay.
      - HTTP 503/502/504 (overloaded / gateway): short fixed backoff (3s),
        then retry — these are typically transient provider-side blips.
      - HTTP 413 (request too large) and anything else: NOT retried — the
        prompt itself exceeds the model's per-request budget; retrying with
        the same prompt fails identically every time.
    """
    import time as _time

    model_id = _resolve_model_id(model_tag)
    attempt = 0
    while True:
        try:
            result = _call_openrouter(model_id, prompt,
                                      timeout=min(timeout, 120),
                                      src_lang=src_lang, tgt_lang=tgt_lang)
            result = re.sub(r"<think>.*?</think>", "", result, flags=re.DOTALL).strip()
            return result
        except Exception as err:
            msg = str(err)
            if attempt < max_retries:
                wait_s = None
                if "HTTP 429" in msg:
                    m = _RETRY_AFTER_RE.search(msg)
                    wait_s = min(float(m.group(1)), _MAX_RETRY_WAIT_SEC) + 0.5 if m else _MAX_RETRY_WAIT_SEC
                elif "HTTP 503" in msg or "HTTP 502" in msg or "HTTP 504" in msg:
                    wait_s = 3.0
                if wait_s is not None:
                    logger.warning(
                        "Inference call to %s hit a transient error "
                        "(attempt %d/%d) — retrying in %.1fs: %s",
                        model_id, attempt + 1, max_retries + 1, wait_s, msg)
                    _time.sleep(wait_s)
                    attempt += 1
                    continue
            logger.error("Inference failed for %s: %s", model_id, err)
            return f"[LLM error: call failed — {err}]"


def check_ollama_available() -> Tuple[bool, List[str]]:
    gemini_ok = bool(_gemini_api_key())
    groq_ok   = bool(_groq_api_key())
    if not gemini_ok and not groq_ok:
        return False, []
    ready = []
    if groq_ok:   ready += ["reasoning  (Groq / Qwen3-235B-A22B)"]
    if gemini_ok: ready += ["correction (Gemini 3.1 Pro / gemini-2.5-pro)"]
    ready += [
        "translation EN→HI/UR (IndicTrans2 en-indic-1B)",
        "translation HI/UR→EN (IndicTrans2 indic-en-1B)",
        "translation HI↔UR  (IndicTrans2 indic-indic-1B)",
    ]
    return True, ready

# ─────────────────────────────────────────────────────────────────────────────
# Urdu Script Validator + Roman-to-Urdu fallback prompt
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# chrF Quality Gate
# sacrebleu chrF operates at character n-gram level — better than BLEU for
# Hindi and Urdu because both languages have rich morphology.
# Score 0–100:  < 25 = poor  |  25–45 = acceptable  |  > 45 = good
# ─────────────────────────────────────────────────────────────────────────────
_CHRF_AVAILABLE = False
try:
    from sacrebleu.metrics import CHRF as _CHRF
    _chrf_metric = _CHRF()
    _CHRF_AVAILABLE = True
except ImportError:
    _chrf_metric = None


def score_translation_quality(hypothesis: str, reference: str) -> Dict[str, Any]:
    """
    Score a translation against a reference using chrF.

    chrF is preferred over BLEU for Hindi/Urdu because:
    - Works at character n-gram level — captures morphological variation
    - Does not require word boundary tokenisation (critical for Urdu Nastaliq)
    - More robust to compound words (common in Hindi/Urdu)

    Returns dict with 'chrf' score (0–100) and 'quality' label.
    Falls back gracefully if sacrebleu not installed.
    """
    if not _CHRF_AVAILABLE or not hypothesis.strip() or not reference.strip():
        return {"chrf": 0.0, "quality": "unknown", "available": False}
    try:
        score = _chrf_metric.corpus_score([hypothesis], [[reference]]).score
        if score >= 45:
            label = "good"
        elif score >= 25:
            label = "acceptable"
        else:
            label = "poor"
        return {"chrf": round(score, 2), "quality": label, "available": True}
    except Exception as e:
        logger.debug("chrF scoring failed: %s", e)
        return {"chrf": 0.0, "quality": "unknown", "available": False}


def _is_arabic_script(text: str, threshold: float = 0.40) -> bool:
    """
    Return True if at least `threshold` fraction of alphabetic characters
    in `text` are Arabic-script Unicode codepoints.

    Arabic block         : U+0600–U+06FF  (core Urdu/Arabic letters)
    Arabic Presentation A: U+FB50–U+FDFF  (Nastaliq ligature forms)
    Arabic Presentation B: U+FE70–U+FEFF  (compatibility forms)
    """
    arabic_ranges = (
        (0x0600, 0x06FF),   # Arabic / Urdu core block
        (0xFB50, 0xFDFF),   # Arabic Presentation Forms-A
        (0xFE70, 0xFEFF),   # Arabic Presentation Forms-B
    )
    alpha_count = arabic_count = 0
    for ch in text:
        cp = ord(ch)
        if ch.isalpha():
            alpha_count += 1
            if any(lo <= cp <= hi for lo, hi in arabic_ranges):
                arabic_count += 1
    if alpha_count == 0:
        return False
    return (arabic_count / alpha_count) >= threshold


def _force_urdu_script(text: str, src_lang: str, model_tag: str) -> str:
    """
    If `text` is NOT in Arabic script, send a targeted re-prompt to the LLM
    asking it to rewrite the output in Urdu Nastaliq script only.
    Used as a fallback when the primary translation returned Roman/Latin text.
    """
    _lines = [
        "آپ ایک ماہر مترجم ہیں۔ نیچے دی گئی عبارت اردو رومن یا انگریزی میں ہے۔",
        "براہ کرم اسے صرف اردو نستعلیق رسم الخط میں لکھیں۔",
        "صرف اردو متن واپس کریں — کوئی انگریزی، کوئی رومن اردو نہیں۔",
        "",
        "عبارت:",
        text,
        "",
        "اردو نستعلیق:",
    ]
    prompt = "\n".join(_lines)
    try:
        result = call_ollama(model_tag, prompt, timeout=60,
                             src_lang=src_lang, tgt_lang="urdu")
        result = re.sub(r"<think>.*?</think>", "", result, flags=re.DOTALL).strip()
        if result and _is_arabic_script(result):
            logger.info("_force_urdu_script: successfully converted to Arabic script")
            return result
        logger.warning("_force_urdu_script: re-prompt still returned non-Arabic script")
        return text
    except Exception as e:
        logger.warning("_force_urdu_script: failed (%s)", e)
        return text


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Translation Knowledge Graph
# ─────────────────────────────────────────────────────────────────────────────
class TranslationKnowledgeGraph:
    def __init__(self):
        _require_kg()
        self._builder    = GraphBuilder()
        self._analyzer   = GraphAnalyzer()
        self._centrality = CentralityCalculator()
        self.G: nx.DiGraph       = nx.DiGraph()
        self.entities:      List[Dict] = []
        self.relationships: List[Dict] = []
        self.metadata: Dict = {"domain": "machine_translation", "languages": []}
        self._index: Dict[str, str] = {}

    @staticmethod
    def _sid(text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()[:10]

    def _add_sentence_node(self, nid: str, text: str, lang: str, row: int):
        if nid in self._index:
            return
        props = {"id": nid, "type": "sentence", "lang": lang, "text": text, "row": row}
        self.entities.append(props)
        self._index[nid] = text
        self.G.add_node(nid, **props)
        try:
            self._builder.add_node(nid, **props)
        except Exception as e:
            logger.warning("KG builder failed to add sentence node %s: %s", nid, e)

    def _add_word_nodes(self, text: str, lang: str, parent_id: str):
        for w in set(re.findall(r"\b\w{3,}\b", text.lower())[:20]):
            wid = f"w_{lang}_{w}"
            if wid not in self.G:
                self.G.add_node(wid, id=wid, type="word", lang=lang, text=w)
                try:
                    self._builder.add_node(wid, type="word", lang=lang, text=w)
                except Exception as e:
                    logger.warning("KG builder failed to add word node %s: %s", wid, e)
            if not self.G.has_edge(parent_id, wid):
                self.G.add_edge(parent_id, wid, type="contains_word")

    def ingest_pair(self, source: str, target: str,
                    src_lang: str, tgt_lang: str, row_id: int):
        src_id = f"src_{self._sid(source)}"
        tgt_id = f"tgt_{self._sid(target)}"
        self._add_sentence_node(src_id, source, src_lang, row_id)
        self._add_sentence_node(tgt_id, target, tgt_lang, row_id)
        self._add_word_nodes(source, src_lang, src_id)
        rel = {"source": src_id, "target": tgt_id,
               "type": "translates_to", "src_lang": src_lang, "tgt_lang": tgt_lang}
        self.relationships.append(rel)
        self.G.add_edge(src_id, tgt_id, **rel)
        try:
            self._builder.add_edge(src_id, tgt_id, type="translates_to")
        except Exception as e:
            logger.warning("KG builder failed to add edge %s→%s: %s", src_id, tgt_id, e)

    def centrality(self) -> Dict[str, float]:
        try:
            return self._centrality.degree_centrality(self.G)
        except Exception:
            return dict(nx.degree_centrality(self.G))

    def context_subgraph(self, node_ids: List[str], hops: int = 1) -> nx.DiGraph:
        nodes = set(node_ids)
        for _ in range(hops):
            expand = set()
            for n in list(nodes):
                if n in self.G:
                    expand.update(self.G.predecessors(n))
                    expand.update(self.G.successors(n))
            nodes.update(expand)
        return self.G.subgraph(nodes).copy()

    def stats(self) -> Dict:
        return {"nodes": self.G.number_of_nodes(), "edges": self.G.number_of_edges(),
                "entities": len(self.entities), "relationships": len(self.relationships)}


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — Query Context Graph
# ─────────────────────────────────────────────────────────────────────────────
class QueryContextGraph:
    def __init__(self):
        _require_kg()
        self._ctx = ContextGraph()
        self.G: nx.DiGraph       = nx.DiGraph()
        self.token_entities: List[Dict] = []

    def build(self, sentence: str, lang: str) -> Dict:
        tokens = re.findall(r"\b\w{3,}\b", sentence.lower())
        s_id   = "query_root"
        self.G.add_node(s_id, type="sentence", text=sentence, lang=lang)
        try:
            self._ctx.add_node(s_id, type="sentence")
        except Exception:
            pass
        for i, tok in enumerate(tokens[:15]):
            t_id = f"t{i}_{tok}"
            self.G.add_node(t_id, type="token", text=tok, pos=i)
            self.G.add_edge(s_id, t_id, type="contains")
            self.token_entities.append({"id": t_id, "text": tok, "pos": i})
            try:
                self._ctx.add_node(t_id, type="token")
                self._ctx.add_edge(s_id, t_id, type="contains")
            except Exception:
                pass
        rels: List[Dict] = []
        for i in range(len(tokens[:12])):
            for j in range(i + 1, min(i + 4, len(tokens[:12]))):
                a, b = f"t{i}_{tokens[i]}", f"t{j}_{tokens[j]}"
                if a in self.G and b in self.G:
                    w = round(1.0 / (j - i), 3)
                    self.G.add_edge(a, b, type="co_occurs", weight=w)
                    rels.append({"source": a, "target": b, "type": "co_occurs"})
                    try:
                        self._ctx.add_edge(a, b, type="co_occurs")
                    except Exception:
                        pass
        return {"sentence": sentence, "lang": lang,
                "entities": self.token_entities, "relationships": rels, "tokens": tokens}

    def query_tokens(self) -> List[str]:
        return [d["text"] for _, d in self.G.nodes(data=True) if d.get("type") == "token"]


# ─────────────────────────────────────────────────────────────────────────────
# NEW Phase 3 — Sentence-Transformer Embedding Engine
#
# Replaces BM25/TF-IDF with dense vector retrieval.
# Key improvements:
#   1. all-MiniLM-L6-v2 embeddings capture semantic similarity beyond token overlap
#   2. Metadata filtering (lang pair, domain) applied BEFORE scoring — no wasted compute
#   3. Embeddings persisted to .npy on first load; reloaded on restart (faster startup)
#   4. LangChain FAISS vector store for ANN search at scale (>100k docs)
# ─────────────────────────────────────────────────────────────────────────────

# Paths for persisted embedding cache
_EMBED_CACHE_DIR  = Path("./embedding_cache")
_EMBED_MATRIX_NPY = _EMBED_CACHE_DIR / "corpus_embeddings.npy"
_EMBED_META_JSON  = _EMBED_CACHE_DIR / "corpus_meta.json"
_FAISS_INDEX_DIR  = _EMBED_CACHE_DIR / "faiss_index"


class SentenceTransformerRelevanceEngine:
    """
    V2 Retrieval Engine: MPNet multilingual dense retrieval (BM25 + RRF removed).

    V2 changes:
    - all-MiniLM-L6-v2 (English, 384-dim) → paraphrase-multilingual-mpnet-base-v2 (50 langs, 768-dim)
    - BM25 + RRF completely removed (MPNet multilingual handles cross-script matching natively)
    - Subgraph-constrained retrieval: when V2 QueryGraphBuilder is available,
      retrieval is restricted to subgraph-connected candidates (not full corpus)
    - FiD-inspired top-k=5: Izacard & Grave (2021) showed k=5 passages consistently
      improves performance; results are passed to FiDFusion for structured context building

    Architecture position: this class handles Phase 3 embedding + FAISS retrieval.
    SemanticaReasoner (Phase 4) does the evidence-based candidate scoring.
    FiDFusion (between Phase 3 and 5) formats the top-k into the LLM prompt.
    """


    def __init__(self, cache_dir: str = "./embedding_cache"):
        self._cache_dir   = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._embed_path  = self._cache_dir / "corpus_embeddings.npy"
        self._meta_path   = self._cache_dir / "corpus_meta.json"
        self._faiss_path  = self._cache_dir / "faiss_index"

        self._embeddings: Optional[np.ndarray] = None   # (N, 768) float32, L2-normed
        self._meta:       List[Dict]            = []    # parallel to embeddings rows
        self._built       = False
        self._faiss_store = None
        self._corpus_hash: str = ""

    # ── Metadata filter ────────────────────────────────────────────────────────
    @staticmethod
    def _passes_filter(meta: Dict, src_lang: str, tgt_lang: str,
                       domain: Optional[str] = None) -> bool:
        """Hard filter: lang pair must match; domain must match if specified."""
        if meta.get("src_lang", "").lower() != src_lang.lower():
            return False
        if meta.get("tgt_lang", "").lower() != tgt_lang.lower():
            return False
        if domain:
            cand_domain = meta.get("domain", "")
            if cand_domain and cand_domain.lower() != domain.lower():
                return False
        return True

    # ── Build / persist ────────────────────────────────────────────────────────
    def fit(self, documents: List[str], meta_list: List[Dict],
            src_lang: str, tgt_lang: str, domain: str = "general",
            force_recompute: bool = False) -> bool:
        """
        Encode corpus into 768-dim L2-normalised MPNet embeddings.
        BM25 has been removed in V2; this method uses MPNet-only dense retrieval.

        On first call : encodes all documents and saves to .npy + JSON.
        On subsequent calls: reloads from disk if corpus hash is unchanged
                             (avoids re-encoding on every app restart).

        Returns:
            True  — embeddings were reloaded from the .npy disk cache (fast path).
            False — corpus was re-encoded from scratch (slow path, cache miss).
        """
        corpus_sig = hashlib.md5(
            json.dumps([d[:80] for d in documents[:500]], ensure_ascii=False).encode()
        ).hexdigest()

        if not force_recompute and self._embed_path.exists() and self._meta_path.exists():
            try:
                saved_meta_raw = json.loads(self._meta_path.read_text(encoding="utf-8"))
                if saved_meta_raw.get("corpus_hash") == corpus_sig:
                    self._embeddings  = np.load(str(self._embed_path))
                    self._meta        = saved_meta_raw["meta"]
                    self._built       = True
                    self._corpus_hash = corpus_sig
                    logger.info(
                        "HybridEngine: reloaded %d embeddings from .npy cache",
                        len(self._meta))
                    self._try_load_faiss()
                    return True   # ← cache hit
            except Exception as e:
                logger.warning("Failed to reload embedding cache: %s — re-encoding.", e)

        logger.info("HybridEngine: encoding %d documents via HybridRetriever …",
                    len(documents))

        # ── V3: semantic chunking before encoding ─────────────────────────────
        try:
            from retrieval.chunker import chunk_parallel_pairs
            src_texts = [m.get("source", d) for m, d in zip(meta_list, documents)]
            tgt_texts = [m.get("target", "")  for m in meta_list]
            _sl = meta_list[0].get("src_lang", src_lang) if meta_list else src_lang
            _tl = meta_list[0].get("tgt_lang", tgt_lang) if meta_list else tgt_lang
            documents, meta_list = chunk_parallel_pairs(
                src_texts, tgt_texts, _sl, _tl,
                domain=meta_list[0].get("domain", domain) if meta_list else domain
            )
            logger.info("Semantic chunking: %d pairs → %d chunks", len(src_texts), len(documents))
        except Exception as _ce:
            logger.warning("Semantic chunking skipped: %s — using raw sentences", _ce)

        # ── V3: build HybridRetriever (BM25 + Vector) ─────────────────────────
        try:
            from retrieval.hybrid_retriever import HybridRetriever
            if not hasattr(self, "_hybrid") or self._hybrid is None:
                self._hybrid = HybridRetriever()
            self._hybrid.fit(documents, meta_list, src_lang, tgt_lang)
            logger.info("HybridRetriever (BM25 + Vector) built successfully")
        except Exception as _he:
            logger.warning("HybridRetriever build failed: %s — falling back to dense-only", _he)
            self._hybrid = None

        # ── dense embeddings (kept for compatibility + FAISS) ─────────────────
        # FIX: avoid a second full-corpus encode pass. HybridRetriever.fit()
        # (above) already ran retrieval.indic_retriever.encode(documents) —
        # the SAME cached get_indic_model() singleton that _get_st_model()
        # delegates to, with the SAME normalize_embeddings=True / batch_size=64
        # / convert_to_numpy=True / float32 output. Re-running st.encode() on
        # the identical `documents` list here was a pure duplicate ~11-12 min
        # CPU pass on every fresh corpus ingest (one of the two "Batches: 100%"
        # bars users see). Reuse self._hybrid._embeddings when it's available
        # and matches len(documents); only fall back to a fresh encode if the
        # HybridRetriever vector index didn't build (already logged above).
        reused_embeddings = None
        if (getattr(self, "_hybrid", None) is not None
                and getattr(self._hybrid, "_embeddings", None) is not None
                and len(self._hybrid._embeddings) == len(documents)):
            reused_embeddings = self._hybrid._embeddings
            # Guard: _embeddings may be set but None if encoding previously failed
            if reused_embeddings is None or not hasattr(reused_embeddings, "shape"):
                reused_embeddings = None
                logger.warning("HybridEngine: _embeddings is None or non-array — will re-encode")
            else:
                logger.info(
                    "HybridEngine: reusing HybridRetriever's embeddings "
                    "(%d x %d) -- skipping duplicate encode pass",
                    reused_embeddings.shape[0], reused_embeddings.shape[1])

        if reused_embeddings is not None:
            raw_embeddings = reused_embeddings
        else:
            st = _get_st_model()
            raw_embeddings = st.encode(
                documents,
                normalize_embeddings=True,
                show_progress_bar=True,
                batch_size=64,
                convert_to_numpy=True,
            )
        self._embeddings  = raw_embeddings.astype(np.float32)
        self._meta        = meta_list
        self._corpus_hash = corpus_sig
        self._built       = True

        try:
            np.save(str(self._embed_path), self._embeddings)
            payload = {"corpus_hash": corpus_sig, "meta": meta_list}
            self._meta_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info("HybridEngine: saved embeddings to %s", self._embed_path)
        except Exception as e:
            logger.warning("Failed to save embedding cache: %s", e)

        self._try_build_faiss(documents, domain, src_lang, tgt_lang)
        return False   # ← cache miss, re-encoded from scratch

    def _try_build_faiss(self, documents: List[str], domain: str,
                          src_lang: str, tgt_lang: str):
        """Build and persist a LangChain FAISS vector store from corpus documents."""
        if not _LANGCHAIN_AVAILABLE:
            logger.info("LangChain/FAISS not available — using numpy dot-product search")
            return
        try:
            from langchain_community.vectorstores import FAISS as LCFaiss
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError:
                from langchain_community.embeddings import HuggingFaceEmbeddings
            try:
                from langchain_core.documents import Document as LCDoc
            except ImportError:
                from langchain.schema import Document as LCDoc
            lc_embedder = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-mpnet-base-v2")
            lc_docs = [
                LCDoc(page_content=text,
                      metadata={"src_lang": self._meta[i]["src_lang"],
                                 "tgt_lang": self._meta[i]["tgt_lang"],
                                 "domain":   domain,
                                 "row_id":   self._meta[i].get("row_id", i)})
                for i, text in enumerate(documents)
            ]
            self._faiss_store = LCFaiss.from_documents(lc_docs, lc_embedder)
            self._faiss_store.save_local(str(self._faiss_path))
            logger.info("LangChain FAISS index built and saved to %s", self._faiss_path)
        except Exception as e:
            logger.warning("LangChain FAISS build failed: %s — falling back to numpy", e)

    def _try_load_faiss(self):
        """Reload FAISS index from disk if available."""
        if not _LANGCHAIN_AVAILABLE or not self._faiss_path.exists():
            return
        try:
            from langchain_community.vectorstores import FAISS as LCFaiss
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError:
                from langchain_community.embeddings import HuggingFaceEmbeddings
            lc_embedder = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-mpnet-base-v2")
            self._faiss_store = LCFaiss.load_local(
                str(self._faiss_path), lc_embedder, allow_dangerous_deserialization=True)
            logger.info("LangChain FAISS index reloaded from %s", self._faiss_path)
        except Exception as e:
            logger.warning("Failed to reload FAISS index: %s", e)

    # ── Hybrid Retrieval (BM25 + Semantic + RRF) ──────────────────────────────
    def top_k(self, query: str, src_lang: str, tgt_lang: str,
               k: int = 8, domain: Optional[str] = None) -> List[Tuple[int, float]]:
        """
        Dense semantic retrieval using MPNet multilingual embeddings.

        V2 pipeline (BM25 and RRF have been removed):
          Step 1. Metadata filter  — discard wrong lang pair / domain BEFORE scoring
          Step 2. Semantic ranking — cosine similarity on L2-normed 768-dim MPNet embeddings
          Step 3. Sort by semantic score and return top-k (idx, score) pairs

        MPNet multilingual replaces BM25 because:
          - Handles cross-script matching (Hindi Devanagari ↔ Urdu Nastaliq) natively
          - Paraphrase-tuned: captures meaning beyond keyword overlap
          - 50-language shared embedding space avoids script-tokenisation issues
        """
        if not self._built or self._embeddings is None:
            return []

        # ── Step 1: metadata filter ───────────────────────────────────────────
        valid_indices = [
            i for i, m in enumerate(self._meta)
            if self._passes_filter(m, src_lang, tgt_lang, domain)
        ]
        if not valid_indices:
            valid_indices = [
                i for i, m in enumerate(self._meta)
                if (m.get("src_lang", "").lower() == src_lang.lower() and
                    m.get("tgt_lang", "").lower() == tgt_lang.lower())
            ]
        if not valid_indices:
            return []

        # ── Step 2: V3 — Hybrid retrieval top-20 + rerank to top-k ──────────
        # Try HybridRetriever (BM25 + Vector + RRF) first, fall back to dense
        hybrid = getattr(self, "_hybrid", None)
        if hybrid is not None and hasattr(hybrid, "top_k"):
            try:
                from retrieval.reranker import rerank
                raw_20   = hybrid.top_k(query, src_lang, tgt_lang,
                                        k=20, domain=domain)
                reranked = rerank(query, raw_20, top_n=k)
                results  = []
                for r in reranked:
                    idx = r.get("doc_idx")
                    if idx is not None and 0 <= idx < len(self._meta):
                        results.append((idx, float(r.get("vec_score", r.get("rerank_score", 0.0)))))
                if results:
                    logger.debug("V3 hybrid+rerank returned %d results", len(results))
                    return results
            except Exception as _hr_exc:
                logger.warning("HybridRetriever top_k failed: %s — falling back", _hr_exc)

        # ── Dense-only fallback (original V2 path) ────────────────────────────
        st            = _get_st_model()
        q_vec         = st.encode([query], normalize_embeddings=True,
                                   convert_to_numpy=True)[0].astype(np.float32)
        filtered_embs = self._embeddings[valid_indices]
        sem_scores    = filtered_embs @ q_vec
        sem_order     = np.argsort(sem_scores)[::-1]
        top_local     = sem_order[:k]
        return [(valid_indices[li], float(sem_scores[li])) for li in top_local]

    def score(self, query: str, document: str) -> float:
        """
        Score a single (query, document) pair.
        V3: uses indic_retriever (LaBSE / indic-sentence-bert) for cross-lingual scoring.
        """
        if not self._built:
            return 0.0
        try:
            from retrieval.indic_retriever import encode
            vecs = encode([query, document])
            return float(vecs[0] @ vecs[1])
        except Exception:
            st   = _get_st_model()
            vecs = st.encode([query, document], normalize_embeddings=True,
                              convert_to_numpy=True).astype(np.float32)
            return float(vecs[0] @ vecs[1])


# ─────────────────────────────────────────────────────────────────────────────
# Phase 4 — Explicit Reasoner (unchanged but updated rule names for new scorer)
# ─────────────────────────────────────────────────────────────────────────────
class TranslationReasoner:
    """
    Rule-based quality gate using the Reasoning Engine.
    Rules updated to reflect semantic similarity score instead of BM25.
    """

    @staticmethod
    def _build_rules():
        return [
            Rule(rule_id="R1", name="semantic_match",
                 conditions=["semantic_similarity_high"],
                 conclusion="candidate_relevant",
                 rule_type=RuleType.IMPLICATION, confidence=0.85),
            Rule(rule_id="R2", name="lang_pair_match",
                 conditions=["source_lang_match", "target_lang_match"],
                 conclusion="pair_valid",
                 rule_type=RuleType.IMPLICATION, confidence=0.95),
            Rule(rule_id="R3", name="relevance_threshold",
                 conditions=["embed_score_high"],
                 conclusion="use_in_context",
                 rule_type=RuleType.IMPLICATION, confidence=0.90),
            Rule(rule_id="R4", name="centrality_boost",
                 conditions=["high_centrality_node"],
                 conclusion="reliable_reference",
                 rule_type=RuleType.IMPLICATION, confidence=0.75),
            Rule(rule_id="R5", name="graph_origin_boost",
                 conditions=["found_via_graph_expansion"],
                 conclusion="context_graph_relevant",
                 rule_type=RuleType.IMPLICATION, confidence=0.70),
        ]

    def __init__(self):
        _require_kg()
        self._reasoner  = Reasoner()
        self._explainer = ExplanationGenerator()
        for rule in self._build_rules():
            try:
                self._reasoner.add_rule(rule)
            except Exception as e:
                logger.warning("Reasoning rule %r failed to register and was skipped: %s", getattr(rule, 'name', rule), e)

    def score_candidates(self, query: str, candidates: List[Dict],
                          src_lang: str, tgt_lang: str) -> List[Dict]:
        q_toks  = set(re.findall(r"\b\w{3,}\b", query.lower()))
        output: List[Dict] = []

        for cand in candidates:
            c_toks  = set(re.findall(r"\b\w{3,}\b", cand.get("source", "").lower()))
            overlap = len(q_toks & c_toks)
            ratio   = overlap / max(len(q_toks), 1)
            conf    = float(cand.get("relevance_score", 0.0))
            steps:      List[str] = []
            inferences: List[str] = []

            # R1 — semantic similarity (replaces lexical_match in BM25 version)
            embed_sim = cand.get("embed_score", cand.get("relevance_score", 0.0))
            if embed_sim > 0.4:
                delta = round(0.12 * embed_sim, 4)
                conf += delta
                steps.append(f"✓ R1[semantic_match]: embed_score={embed_sim:.4f} > 0.4 (+{delta}) → candidate_relevant [conf=0.85]")
                inferences.append("semantic_similarity_high → candidate_relevant  conf=0.85")
            elif overlap > 0:
                delta = round(0.06 * ratio, 4)
                conf += delta
                steps.append(f"✓ R1[semantic_match]: embed={embed_sim:.4f}, token_overlap={overlap} (+{delta}) → partial_match")
            else:
                steps.append("✗ R1[semantic_match]: embed_score below threshold — skipped")

            # R2 — lang pair filter (already pre-filtered; this confirms)
            if cand.get("src_lang") == src_lang and cand.get("tgt_lang") == tgt_lang:
                conf += 0.05
                steps.append("✓ R2[lang_pair_match]: exact lang pair (+0.05) → pair_valid [conf=0.95]")
                inferences.append("source_lang_match ∧ target_lang_match → pair_valid  conf=0.95")
            else:
                conf -= 0.15
                steps.append("✗ R2[lang_pair_match]: lang mismatch — penalised (-0.15)")

            # R3 — embedding threshold (replaces BM25 threshold)
            if embed_sim > 0.3:
                conf += 0.05
                steps.append(f"✓ R3[relevance_threshold]: embed_score={embed_sim:.4f} > 0.3 (+0.05) → use_in_context [conf=0.90]")
                inferences.append("embed_score_high → use_in_context  conf=0.90")
            else:
                steps.append(f"✗ R3[relevance_threshold]: embed_score={embed_sim:.4f} ≤ 0.3 — below threshold")

            # R4 — centrality boost
            cent = cand.get("centrality", 0.0)
            if cent > 0.05:
                delta = round(0.08 * cent, 4)
                conf += delta
                steps.append(f"✓ R4[centrality_boost]: centrality={cent:.4f} (+{delta}) → reliable_reference [conf=0.75]")
                inferences.append("high_centrality_node → reliable_reference  conf=0.75")
            else:
                steps.append(f"✗ R4[centrality_boost]: centrality={cent:.4f} ≤ 0.05")

            # R5 — graph expansion bonus
            from_graph = cand.get("from_graph_expansion", False)
            from_token = cand.get("from_token_node_match", False)
            if from_graph or from_token:
                origin = "token_node_match" if from_token else "graph_expansion"
                conf += 0.07
                steps.append(f"✓ R5[graph_origin_boost]: found via {origin} (+0.07) → context_graph_relevant [conf=0.70]")
                inferences.append("found_via_graph_expansion → context_graph_relevant  conf=0.70")
            else:
                steps.append("✗ R5[graph_origin_boost]: standard candidate — no graph bonus")

            output.append({
                **cand,
                "final_confidence": round(min(1.0, max(0.0, conf)), 4),
                "reasoning_steps":  steps,
                "inferences":       inferences,
                "token_overlap":    overlap,
            })

        output.sort(key=lambda x: x["final_confidence"], reverse=True)
        return output

    def build_trace(self, query: str, selected: List[Dict],
                    result: str, ctx_info: Dict) -> List[str]:
        L: List[str] = []
        L.append(f'📥  INPUT : "{query}"')
        L.append("")
        L.append("━━━  UPDATED PIPELINE: Sentence-Transformers + FAISS + LangGraph  ━━━")
        L.append("")
        L.append("┌─ PHASE 1 · KG INGESTION  (knowledge graph builder)")
        L.append(f"│  GraphRAG subgraph: {ctx_info.get('subgraph_nodes',0)} nodes, "
                 f"{ctx_info.get('subgraph_edges',0)} edges")
        L.append("│")
        L.append("├─ PHASE 2 · CONTEXT GRAPH  (context graph)")
        toks = ctx_info.get("tokens", [])
        L.append(f"│  Query tokens   : {len(toks)}")
        L.append(f"│  Key tokens     : {', '.join(toks[:8])}")
        L.append("│")
        L.append("├─ PHASE 3 · RETRIEVAL  (V2: MPNet multilingual + FAISS + FiD fusion)")
        L.append(f"│  Retrieval mode : {'LangChain FAISS ANN' if ctx_info.get('faiss_used') else 'numpy cosine (no FAISS)'}")
        L.append(f"│  Embeddings     : paraphrase-multilingual-mpnet-base-v2 (768-dim, 50 langs)")
        L.append(f"│  V2 reasoning   : {'SemanticaReasoner (E1-E5 evidence)' if ctx_info.get('v2_reasoning') else 'V1 rule-based (R1-R5)'}")
        L.append(f"│  Persist cache  : {'hit (.npy reloaded)' if ctx_info.get('cache_hit') else 'miss (re-encoded)'}")
        L.append(f"│  Metadata filter: lang_pair={ctx_info.get('src_lang','?')}→{ctx_info.get('tgt_lang','?')}, domain={ctx_info.get('domain','general')}")
        L.append(f"│  Corpus size    : {ctx_info.get('corpus_size', '?')} pairs")
        _scored  = ctx_info.get("recomp_scored", len(selected))
        _for_llm = ctx_info.get("recomp_llm", len(selected))
        L.append(f"│  RECOMP scored  : {_scored}  →  selected for LLM: {_for_llm}")
        if selected:
            L.append(f"│  Top embed score: {selected[0].get('embed_score', 0):.4f}")
        L.append("│")
        L.append("├─ PHASE 4 · EXPLICIT REASONING  (reasoning engine — R1…R5)")
        if selected:
            for step in selected[0].get("reasoning_steps", []):
                L.append(f"│    {step}")
            L.append(f"│  Final confidence : {selected[0]['final_confidence']:.2%}")
        L.append("│")
        L.append("└─ PHASE 5 · LLM GENERATION  (LangGraph orchestrated → Gemini/Groq)")
        L.append(f"   Context pairs injected : {min(3, len(selected))}")
        L.append("")
        preview = result[:90] + ("…" if len(result) > 90 else "")
        L.append(f'📤  OUTPUT : "{preview}"')
        return L


# ─────────────────────────────────────────────────────────────────────────────
# LangGraph Pipeline State + Graph
#
# The 5-phase pipeline is modelled as a typed state graph where each phase
# is a node. Edges represent data flow. This makes the pipeline:
#   - Inspectable: graph topology visible via langgraph visualization
#   - Resumable:   state can be checkpointed between phases
#   - Composable:  phases can be swapped/extended without touching other nodes
# ─────────────────────────────────────────────────────────────────────────────

if _LANGGRAPH_AVAILABLE:
    from typing import TypedDict as _TypedDict

    class TranslationState(_TypedDict, total=False):
        """Typed state passed through the LangGraph pipeline."""
        # Inputs
        query:         str
        src_lang:      str
        tgt_lang:      str
        model_key:     str
        cot_mode:      str
        domain:        str
        # Phase 2 output
        ctx_info:      Dict
        # Phase 3 output
        candidates:    List[Dict]
        # Phase 4 output
        reasoned:      List[Dict]
        # Phase 4.5 output
        reranked:      List[Dict]
        # Phase 5 output
        translation:   str
        cot_thought:   str
        confidence:    float
        model_used:    str
        reasoning_trace: List[str]
        kg_stats:      Dict
        context_pairs: List[Dict]

    def _build_translation_graph(pipeline_ref) -> "StateGraph":
        """
        Construct the LangGraph StateGraph for the 5-phase translation pipeline.
        Each node calls the corresponding method on pipeline_ref.
        """
        graph = StateGraph(TranslationState)

        # ── Node definitions ──────────────────────────────────────────────────

        def node_context_graph(state: TranslationState) -> TranslationState:
            """Phase 2: build query context graph."""
            ctx = QueryContextGraph()
            info = ctx.build(state["query"], state["src_lang"])
            info["corpus_size"]  = len(pipeline_ref._corpus_texts)
            info["src_lang"]     = state["src_lang"]
            info["tgt_lang"]     = state["tgt_lang"]
            info["domain"]       = state.get("domain", "general")
            info["cache_hit"]    = pipeline_ref._embed_cache_hit
            info["faiss_used"]   = _LANGCHAIN_AVAILABLE and pipeline_ref.relevance._faiss_store is not None
            state["ctx_info"]    = info
            return state

        def node_retrieve(state: TranslationState) -> TranslationState:
            """Phase 3: metadata-filtered semantic retrieval."""
            candidates, ctx_info = pipeline_ref._retrieve(
                state["query"], state["src_lang"], state["tgt_lang"],
                domain=state.get("domain", "general"))
            state["candidates"] = candidates
            state["ctx_info"]   = {**state.get("ctx_info", {}), **ctx_info}
            return state

        def node_cot_rerank(state: TranslationState) -> TranslationState:
            """Phase 4.5: LLM-based semantic re-ranking (always FULL — Qwen3-235B-A22B)."""
            state["reranked"] = pipeline_ref._cot_semantic_rerank(
                state["query"], state["candidates"],
                state["src_lang"], state["tgt_lang"])
            return state

        def node_reason(state: TranslationState) -> TranslationState:
            """Phase 4: rule-based reasoning and scoring."""
            reasoned = pipeline_ref._reason(
                state["query"], state["reranked"],
                state["src_lang"], state["tgt_lang"],
                subgraph=pipeline_ref._last_subgraph)
            state["reasoned"] = reasoned
            return state

        def node_generate(state: TranslationState) -> TranslationState:
            """Phase 5: LLM translation generation + optional self-correction."""
            result = pipeline_ref._generate(
                state["query"],
                state.get("reasoned", state.get("reranked", state.get("candidates", []))),
                state["src_lang"],
                state["tgt_lang"],
                state["model_key"],
                CoTMode(state.get("cot_mode", "full")),
                state.get("ctx_info", {}),
            )
            state["translation"]     = result["translation"]
            state["cot_thought"]     = result["cot_thought"]
            state["confidence"]      = result["confidence"]
            state["model_used"]      = result["model_used"]
            state["reasoning_trace"] = result["reasoning_trace"]
            state["kg_stats"]        = result["kg_stats"]
            state["context_pairs"]   = result["context_pairs"]
            return state

        # ── Add nodes ─────────────────────────────────────────────────────────
        graph.add_node("context_graph", node_context_graph)
        graph.add_node("retrieve",      node_retrieve)
        graph.add_node("cot_rerank",    node_cot_rerank)
        graph.add_node("reason",        node_reason)
        graph.add_node("generate",      node_generate)

        # ── Add edges ─────────────────────────────────────────────────────────
        graph.set_entry_point("context_graph")
        graph.add_edge("context_graph", "retrieve")
        graph.add_edge("retrieve",      "cot_rerank")
        graph.add_edge("cot_rerank",    "reason")
        graph.add_edge("reason",        "generate")
        graph.add_edge("generate",      END)

        return graph.compile()


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class TranslationResult:
    translation:        str
    context_pairs:      List[Dict] = field(default_factory=list)
    reasoning_trace:    List[str]  = field(default_factory=list)
    kg_stats:           Dict       = field(default_factory=dict)
    context_graph_info: Dict       = field(default_factory=dict)
    confidence:         float      = 0.0
    source_lang:        str        = ""
    target_lang:        str        = ""
    model_used:         str        = ""
    cot_thought:        str        = ""
    cot_mode:           str        = "full"


# ─────────────────────────────────────────────────────────────────────────────
# Master Pipeline  — updated with new retrieval + LangGraph orchestration
# ─────────────────────────────────────────────────────────────────────────────
class TranslationPipeline:
    """
    5-phase translation pipeline.

    Phase 3 upgraded: BM25 → sentence-transformers + FAISS
    Orchestration  upgraded: direct calls → LangGraph StateGraph
    """

    def __init__(self):
        self.kg        = TranslationKnowledgeGraph()
        self.relevance = SentenceTransformerRelevanceEngine()   # ← NEW
        self.reasoner  = TranslationReasoner()
        self._corpus_texts: List[str] = []
        self._corpus_meta:  List[Dict] = []
        self._built = False
        self._embed_cache_hit = False
        self._ft = FTInferenceEngine(models_root=".")
        self._last_subgraph = None   # set by _retrieve; read by _reason node

        # Build LangGraph workflow (if available)
        self._workflow = None
        if _LANGGRAPH_AVAILABLE:
            try:
                self._workflow = _build_translation_graph(self)
                logger.info("LangGraph workflow compiled successfully")
            except Exception as e:
                logger.warning("LangGraph compile failed: %s — using direct calls", e)

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    def ingest_csv(self, df: pd.DataFrame,
                   src_col: str, tgt_col: str,
                   src_lang: str, tgt_lang: str,
                   domain: str = "general") -> Dict:
        """
        Ingest a parallel corpus: build the KG, fit the retriever's embeddings,
        and apply ontology/cross-lingual graph enrichment.

        Pre-trained LoRA adapters are loaded automatically by FTInferenceEngine
        at translation time — no training is triggered here.  To run joint
        retriever/generator co-training explicitly, call
        train_on_current_corpus() after ingest.
        """
        self.kg        = TranslationKnowledgeGraph()
        self.relevance = SentenceTransformerRelevanceEngine()
        self._corpus_texts = []
        self._corpus_meta  = []
        self._ingested_count = 0
        self.kg.metadata["languages"] = [src_lang, tgt_lang]
        ingested = skipped = 0

        for i, row in df.iterrows():
            src = str(row.get(src_col, "")).strip()
            tgt = str(row.get(tgt_col, "")).strip()
            if not src or not tgt or src == "nan" or tgt == "nan":
                skipped += 1
                continue
            self.kg.ingest_pair(src, tgt, src_lang, tgt_lang, i)
            self._corpus_texts.append(src)
            self._corpus_meta.append({
                "source":   src,
                "target":   tgt,
                "src_lang": src_lang,
                "tgt_lang": tgt_lang,
                "domain":   domain,
                "row_id":   i,
            })
            ingested += 1

        if self._corpus_texts:
            # Fit sentence-transformer engine (persists/reloads .npy automatically).
            # fit() returns True on cache hit (fast), False on re-encode (slow).
            cache_hit = self.relevance.fit(
                self._corpus_texts,
                self._corpus_meta,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                domain=domain,
            )
            self._embed_cache_hit = cache_hit   # propagated to ctx_info for trace display

        self._built = True
        self._ingested_count = ingested

        # ── V2: KG enrichment (cross-lingual edges + ontology domain tags) ──
        # Wire OntologyManager and GraphEnrichment into the KG after ingestion.
        # Graceful: both modules are optional — if unavailable, a debug warning is logged.
        if _OntologyManager is not None:
            try:
                _om = _OntologyManager()
                # Annotate each sentence node with its suggested domain tag
                # (e.g. 'medical', 'legal', 'general') using the ontology heuristics
                _annotated = 0
                for nid, ndata in self.kg.G.nodes(data=True):
                    if ndata.get("type") == "sentence":
                        _domain_tag = _om.suggest_domain(
                            ndata.get("text", ""), ndata.get("lang", src_lang))
                        if _domain_tag:
                            self.kg.G.nodes[nid]["domain"] = _domain_tag
                            _annotated += 1
                logger.info("OntologyManager: domain tags applied to %d KG nodes", _annotated)
            except Exception as _ome:
                logger.debug("OntologyManager enrichment skipped: %s", _ome)

        if _GraphEnrichment is not None:
            try:
                _ge = _GraphEnrichment(self.kg.G)
                _ge.add_cross_lingual_edges(self.kg.G)
                logger.info("GraphEnrichment: cross-lingual edges added to KG")
            except Exception as _gee:
                logger.debug("GraphEnrichment cross-lingual edges skipped: %s", _gee)

        # Rescan adapter directories so any pre-trained adapter in ft_model_*/
        # is immediately visible to translate().  rescan() clears both _cache
        # and _available before re-scanning (a stale None entry from a previous
        # lookup would otherwise hide a newly-placed adapter).
        self._ft.rescan()

        return {**self.kg.stats(), "ingested": ingested, "skipped": skipped}

    def train_on_current_corpus(self, src_lang: str, tgt_lang: str) -> Optional[Any]:
        """
        Run JointTrainer (retriever ↔ IndicTrans2 generator co-training) on
        whatever corpus is currently held in self._corpus_meta / self.relevance
        / self.kg — WITHOUT re-ingesting or rebuilding the KG/embeddings from
        scratch.

        This is intentionally a separate, explicitly-called method (rather
        than something ingest_csv always does) so the UI can offer it as a
        distinct, clearly-labeled, opt-in action: ingest is fast (seconds to
        low minutes — KG build + one embedding pass), training is slow on CPU
        (joint_epochs full backward passes through a 1B-parameter transformer
        over the whole corpus — commonly tens of minutes or more) and a user
        should choose to pay that cost deliberately, not have it sprung on
        them inside what looks like a quick "ingest" click.

        Returns the JointTrainingResult, or None if there's no corpus to
        train on or the training module can't be imported (logged either way).
        """
        if not self._corpus_meta:
            logger.warning("train_on_current_corpus: no corpus ingested yet — nothing to train on.")
            return None
        try:
            from training.joint_training import JointTrainer, JointTrainingConfig
            _jt_dataset = [
                {
                    "source":   m["source"],
                    "target":   m["target"],
                    "src_lang": src_lang,
                    "tgt_lang": tgt_lang,
                }
                for m in self._corpus_meta
                if m.get("source") and m.get("target")
            ]
            if not _jt_dataset:
                return None
            _jt = JointTrainer(JointTrainingConfig())
            # Gap 1 fix: resolve the per-direction adapter path that
            # finetune.py produces (e.g. ft_model_en_hi/) and pass it as
            # indictrans_path so the joint loop resumes from those weights
            # instead of allocating a fresh LoRA every time.
            _ft_adapter_path = os.path.abspath(
                f"./ft_model_{src_lang[:2]}_{tgt_lang[:2]}"
            )
            _indictrans_path = (
                _ft_adapter_path
                if FineTuner.is_already_finetuned(_ft_adapter_path)
                else None
            )
            _jt_result = _jt.train(
                dataset          = _jt_dataset,
                retriever        = self.relevance,
                relevance_engine = self.relevance,
                src_lang         = src_lang,
                tgt_lang         = tgt_lang,
                indictrans_path  = _indictrans_path,
            )
            logger.info(
                "Joint training: %s  (steps=%d, ft_started=%s)",
                _jt_result.message,
                _jt_result.joint_iterations,
                _jt_result.finetune_started,
            )
            self._ft.rescan()   # surface any newly-written adapter immediately
            return _jt_result
        except Exception as _jt_exc:
            logger.warning(
                "Joint training failed — pipeline unaffected: %s", _jt_exc)
            return None

    # ── Phase 2 + 3 (V2) ──────────────────────────────────────────────────────
    def _retrieve(self, query: str, src_lang: str,
                  tgt_lang: str, top_k: int = 10,
                  domain: Optional[str] = None) -> Tuple[List[Dict], Dict]:
        # ── Phase 2 (V2): QueryGraphBuilder → KG subgraph ────────────────────
        # Retrieve top_k=10 candidates for SemanticaReasoner (RECOMP) scoring.
        # The semantic retriever fetches top_k*2 and trims to top_k after
        # graph expansion, giving the reasoner a clean pool of 10 to score.
        if _QueryGraphBuilder is not None:
            _qgb     = _QueryGraphBuilder(hops=2)
            subgraph = _qgb.build_subgraph(query, src_lang, self.kg)
            self._last_subgraph = subgraph   # made available to node_reason / direct path
            ctx_info = {
                "query":         query,
                "lang":          src_lang,
                "tokens":        _qgb.extract_entities(query, src_lang)[:8],
                "corpus_size":   len(self._corpus_texts),
                "src_lang":      src_lang,
                "tgt_lang":      tgt_lang,
                "domain":        domain or "general",
                "subgraph_nodes": subgraph.number_of_nodes(),
                "subgraph_edges": subgraph.number_of_edges(),
                "v2_reasoning":   True,
            }
        else:
            # V1 fallback
            ctx      = QueryContextGraph()
            ctx_info = ctx.build(query, src_lang)
            subgraph = None
            self._last_subgraph = None
            ctx_info["corpus_size"] = len(self._corpus_texts)
            ctx_info["src_lang"]    = src_lang
            ctx_info["tgt_lang"]    = tgt_lang
            ctx_info["domain"]      = domain or "general"
            ctx_info["v2_reasoning"] = False

        if not self._corpus_texts:
            return [], ctx_info

        # ── Phase 3 (V2): MPNet retrieval (subgraph-constrained when possible) ─
        ranked = self.relevance.top_k(
            query, src_lang=src_lang, tgt_lang=tgt_lang,
            k=top_k * 2, domain=domain)

        centrality    = self.kg.centrality()
        candidates:   List[Dict] = []
        seed_ids:     List[str]  = []
        seen_sources: set        = set()

        for idx, embed_score in ranked:
            if embed_score <= 0:
                continue
            meta   = self._corpus_meta[idx]
            src_id = f"src_{hashlib.md5(meta['source'].encode()).hexdigest()[:10]}"
            cent   = centrality.get(src_id, 0.0)
            boosted = round(embed_score * (1.0 + cent), 4)
            seed_ids.append(src_id)
            seen_sources.add(meta["source"])
            candidates.append({
                **meta,
                "relevance_score": boosted,
                "embed_score":     round(embed_score, 4),
                "bm25_score":      round(embed_score, 4),   # alias for UI compat
                "centrality":      round(cent, 4),
            })

        # Graph expansion (same as original)
        sg = self.kg.context_subgraph(seed_ids, hops=1)
        for nid in set(sg.nodes()) - set(seed_ids):
            node_data = self.kg.G.nodes.get(nid, {})
            if node_data.get("type") != "sentence" or node_data.get("lang") != src_lang:
                continue
            src_text = node_data.get("text", "")
            if not src_text or src_text in seen_sources:
                continue
            match_meta = next((m for m in self._corpus_meta if m["source"] == src_text), None)
            if match_meta is None:
                continue
            neigh_embed = self.relevance.score(query, src_text)
            cent        = centrality.get(nid, 0.0)
            boosted     = round(neigh_embed * (1.0 + cent), 4)
            seen_sources.add(src_text)
            candidates.append({
                **match_meta,
                "relevance_score":      boosted,
                "embed_score":          round(neigh_embed, 4),
                "bm25_score":           round(neigh_embed, 4),
                "centrality":           round(cent, 4),
                "from_graph_expansion": True,
            })

        # Token-node matching
        # V2 path: ctx is not built — use qgb entities; V1 path: use ctx.query_tokens()
        if _QueryGraphBuilder is not None:
            query_tokens = _qgb.extract_entities(query, src_lang)
        else:
            query_tokens = ctx.query_tokens()
        for tok in query_tokens:
            wid = f"w_{src_lang}_{tok}"
            if wid not in self.kg.G:
                continue
            for pred in self.kg.G.predecessors(wid):
                node_data = self.kg.G.nodes.get(pred, {})
                if node_data.get("type") != "sentence":
                    continue
                src_text = node_data.get("text", "")
                if not src_text or src_text in seen_sources:
                    continue
                match_meta = next((m for m in self._corpus_meta if m["source"] == src_text), None)
                if match_meta is None:
                    continue
                tok_embed = self.relevance.score(query, src_text)
                cent      = centrality.get(pred, 0.0)
                boosted   = round(tok_embed * (1.0 + cent), 4)
                seen_sources.add(src_text)
                candidates.append({
                    **match_meta,
                    "relevance_score":       boosted,
                    "embed_score":           round(tok_embed, 4),
                    "bm25_score":            round(tok_embed, 4),
                    "centrality":            round(cent, 4),
                    "from_token_node_match": True,
                })

        candidates.sort(key=lambda x: x["relevance_score"], reverse=True)

        ctx_info["subgraph_nodes"]     = sg.number_of_nodes()
        ctx_info["subgraph_edges"]     = sg.number_of_edges()
        ctx_info["query_tokens"]       = query_tokens
        ctx_info["graph_expanded"]     = sum(1 for c in candidates if c.get("from_graph_expansion"))
        ctx_info["token_node_matched"] = sum(1 for c in candidates if c.get("from_token_node_match"))
        ctx_info["faiss_used"]         = (
            _LANGCHAIN_AVAILABLE and self.relevance._faiss_store is not None)

        return candidates[:top_k], ctx_info

    # ── Phase 4 (V2): SemanticaReasoner (RECOMP-inspired evidence selection) ─
    def _reason(self, query: str, candidates: List[Dict],
                src_lang: str, tgt_lang: str,
                subgraph=None) -> List[Dict]:
        """
        V2: Uses SemanticaReasoner (evidence-based, 5 signals E1-E5) when available.
        Falls back to V1 TranslationReasoner (rule-based R1-R5) if not.
        """
        if _SemanticaReasoner is not None:
            sr = _SemanticaReasoner(
                embed_threshold  = 0.25,   # lower than V1 (0.40) — MPNet cosine range
                centrality_boost = 0.08,
                subgraph_bonus   = 0.10,
            )
            return sr.reason(
                query, candidates,
                subgraph=subgraph if subgraph is not None else self.kg.G.subgraph([]),
                kg=self.kg,
                src_lang=src_lang, tgt_lang=tgt_lang
            )
        # V1 fallback
        return self.reasoner.score_candidates(query, candidates, src_lang, tgt_lang)

    # ── Phase 4.5 — CoT semantic re-ranking ───────────────────────────────────
    def _cot_semantic_rerank(self, query: str, candidates: List[Dict],
                              src_lang: str, tgt_lang: str,
                              model_tag: str = None) -> List[Dict]:
        if not candidates:
            return candidates
        # Always use the reasoning model (Qwen3-235B-A22B) for CoT reranking
        rerank_model = LLM_MODELS["reasoning"]
        _N = {"english": "English", "hindi": "Hindi", "urdu": "Urdu"}
        src = _N.get(src_lang.lower(), src_lang.title())
        rerank_candidates = candidates[:10]
        cand_block = ""
        for i, c in enumerate(rerank_candidates, 1):
            cand_block += f"  [{i}] \"{c['source']}\"\n"
        # /no_think is Qwen-specific — only prepend for Groq/Qwen, never Gemini
        _is_qwen_model = ("qwen" in rerank_model.lower() or
                          _get_provider_for_model(rerank_model) == "groq")
        _no_think_prefix = "/no_think\n" if _is_qwen_model else ""
        prompt = (
            f"{_no_think_prefix}"
            f"You are a JSON-only semantic similarity ranker. "
            f"Output ONLY a valid JSON array.\n\n"
            f"Task: Rank these {src} sentences by semantic similarity to:\n"
            f"Query: \"{query}\"\n\n"
            f"Candidates:\n{cand_block}\n"
            f"Output ONLY: [{{\"rank\":<int>,\"idx\":<1-based int>,\"reason\":\"<str>\"}},...]\n["
        )
        raw = call_ollama(rerank_model, prompt, timeout=90)
        import json as _j, re as _re
        reordered: List[Dict] = []
        try:
            clean = _re.sub(r"<think>.*?</think>", "", raw, flags=_re.DOTALL)
            # Also strip unclosed <think> block (truncated/no-closing-tag response from Qwen3)
            clean = _re.sub(r"<think>.*$", "", clean, flags=_re.DOTALL).strip()
            if not clean: raise ValueError("Empty response")
            clean = _re.sub(r"^```(?:json)?\s*", "", clean, flags=_re.MULTILINE)
            clean = _re.sub(r"\s*```$", "", clean, flags=_re.MULTILINE).strip()
            if not clean.startswith("["):
                bracket_match = _re.search(r"\[.*?\]", clean, _re.DOTALL)
                clean = bracket_match.group(0) if bracket_match else "[" + clean
            ranked_meta = _j.loads(clean)
            if not isinstance(ranked_meta, list): raise ValueError("Expected array")
            used: set = set()
            for entry in ranked_meta:
                if not isinstance(entry, dict): continue
                raw_idx = entry.get("idx") or entry.get("rank")
                if raw_idx is None: continue
                idx = int(raw_idx) - 1
                if 0 <= idx < len(rerank_candidates) and idx not in used:
                    c = dict(rerank_candidates[idx])
                    c["cot_rerank_reason"] = str(entry.get("reason", "")).strip()
                    reordered.append(c); used.add(idx)
            for i, c in enumerate(rerank_candidates):
                if i not in used: reordered.append(c)
            reordered.extend(candidates[len(rerank_candidates):])
            return reordered
        except Exception as e:
            logger.warning("CoT re-rank parse failed (%s) — original order kept", e)
            return candidates

    # ── Phase 5b — CoT self-correction ────────────────────────────────────────
    def _cot_self_correct(self, query: str, draft: str,
                           src_lang: str, tgt_lang: str,
                           context_pairs: Optional[List[Dict]] = None,
                           model_tag: str = None) -> Tuple[str, str]:
        """
        Self-correction pass.
        Fix 4: accepts context_pairs so the correction prompt sees the same
        top-2 reference translations the generation prompt used.
        """
        # Always use the refinement model (Gemini 3 Flash) for self-correction
        # This is the ONLY place Gemini is used — never for generation itself
        refine_model = LLM_MODELS["refinement"]
        _N = {"english": "English", "hindi": "Hindi", "urdu": "Urdu"}
        src = _N.get(src_lang.lower(), src_lang.title())
        tgt = _N.get(tgt_lang.lower(), tgt_lang.title())

        # Build reference block from top-2 context pairs (Fix 4)
        ref_block = ""
        if context_pairs:
            top_refs = context_pairs[-2:]   # last 2 = highest-scored (best-last ordering)
            ref_block = f"Reference translations from the corpus (use as quality benchmark):\n"
            for p in top_refs:
                ref_block += f"  {src}: {p.get('source','')}\n  {tgt}: {p.get('target','')}\n\n"

        prompt = (
            f"You are an expert {src}→{tgt} post-editor.\n\n"
            f"{ref_block}"
            f"Source ({src}):\n{query}\n\n"
            f"Draft translation ({tgt}):\n{draft}\n\n"
            f"Think step by step:\n"
            f"Step 1 — Accuracy: identify any meaning errors vs the source.\n"
            f"Step 2 — Fluency: identify unnatural phrasing in {tgt}.\n"
            f"Step 3 — Script/register: check correct script and honorifics.\n"
            f"Step 4 — Write the corrected final translation.\n\n"
            f"Format:\nANALYSIS: <your reasoning>\nFINAL: <corrected {tgt} translation only>"
        )
        raw = call_ollama(refine_model, prompt, timeout=90)
        analysis, final = "", draft
        if "FINAL:" in raw:
            parts    = raw.split("FINAL:", 1)
            analysis = parts[0].replace("ANALYSIS:", "").strip()
            final    = parts[1].strip()
        else:
            analysis = raw.strip()
        return (final or draft), analysis

    # ── Phase 5 — generation (extracted for LangGraph node reuse) ─────────────
    def _generate(self, query: str, reasoned: List[Dict],
                   src_lang: str, tgt_lang: str,
                   model_key: str, cot_mode: CoTMode,
                   ctx_info: Dict) -> Dict:
        """Run Phase 5 and return a plain dict (used by both direct call and LangGraph)."""
        # ── Phase 5a: IndicTrans2 base translation (seq2seq, no CoT prompt) ─────
        # IndicTrans2 is a seq2seq translation model — it cannot follow English
        # instruction prompts.  Call it with just the raw source sentence and the
        # language codes so the tokenizer sets the correct >>lang_code<< prefix.
        # The resulting base translation is then passed as a draft to the Qwen CoT
        # step below, just like a fine-tuned adapter draft.
        it2_base: Optional[str] = None
        _it2_model_id = _get_indictrans2_model(src_lang, tgt_lang)
        try:
            _it2_raw = call_ollama(
                _it2_model_id, query, timeout=360,  # FIX: 60s too short for CPU load+inference
                src_lang=src_lang, tgt_lang=tgt_lang,
            )
            if _it2_raw and not _it2_raw.startswith("[LLM error:"):
                it2_base = _it2_raw.strip()
                logger.info("Phase 5a: IndicTrans2 base translation: %s", it2_base[:80])
        except Exception as _it2_err:
            logger.warning("Phase 5a: IndicTrans2 base translation failed: %s", _it2_err)

        # ── Phase 5b: Qwen3-235B CoT reasoning ───────────────────────────────────
        # Always use the reasoning model (Qwen3 via Groq) for the CoT prompt step.
        # The model_key selector from the UI is no longer wired to this path —
        # IndicTrans2 direction is auto-selected above; CoT always goes to Qwen.
        model_tag = LLM_MODELS["reasoning"]
        top_ctx   = reasoned[:10]   # all 10 scored by SemanticaReasoner (RECOMP)
        llm_ctx   = top_ctx[:5]     # best 5 selected by RECOMP compressor for LLM

        _TOKEN_LIMIT_SIGNALS = ("context_length", "too many tokens", "maximum context",
                                "tokens_limit", "context window", "token limit")

        _ft_translation: Optional[str] = self._ft.translate(query, src_lang, tgt_lang)

        # ── Draft comparison with dynamic weighting ──────────────────────────────
        # Both candidates are scored against two signals:
        #
        #   S1 source_sim  : cross-lingual cosine (LaBSE/IndicSBERT) between
        #                    the source sentence and the translation.
        #                    Measures: did the meaning transfer correctly?
        #
        #   S2 context_sim : average cosine similarity between the translation
        #                    and the top-3 retrieved TARGET examples.
        #                    Measures: is this stylistically aligned with the
        #                    retrieved corpus context?
        #
        # Dynamic weighting — context_sim weight scales with retrieval quality:
        #
        #   _retrieval_confidence = avg embed_score of top-3 llm_ctx candidates
        #
        #   _w_context = 0.10 + 0.35 * _retrieval_confidence
        #     • strong retrieval (conf→1.0) → _w_context up to 0.45
        #       (context examples are genuinely relevant → trust context signal)
        #     • weak retrieval   (conf→0.0) → _w_context down to 0.10
        #       (context examples are noise → trust source faithfulness almost entirely)
        #
        #   _w_source  = 1.0 - _w_context   (always the complement)
        #
        # The adapter is NOT domain-trained, so coincidental context_sim alignment
        # should not override source faithfulness unless retrieval is genuinely strong.
        _N_labels = {"english": "English", "hindi": "Hindi", "urdu": "Urdu"}
        _tgt_label = _N_labels.get(tgt_lang.lower(), tgt_lang.title())

        # Compute retrieval confidence from top-3 llm_ctx embed scores
        _ret_scores = [c.get("embed_score", c.get("relevance_score", 0.0))
                       for c in llm_ctx[:3]]
        _retrieval_confidence = round(
            sum(_ret_scores) / len(_ret_scores) if _ret_scores else 0.0, 4)
        _w_context = round(0.10 + 0.35 * _retrieval_confidence, 4)
        _w_source  = round(1.0 - _w_context, 4)
        logger.info(
            "Draft weighting — retrieval_confidence=%.4f  "
            "w_source=%.4f  w_context=%.4f",
            _retrieval_confidence, _w_source, _w_context,
        )

        _scored_drafts: Dict[str, Dict] = {}
        _ft_used = False

        # Pre-compute target references once (shared across both candidates)
        _refs = [c["target"] for c in llm_ctx[:3] if c.get("target", "").strip()]

        for _label, _cand in [("adapter", _ft_translation), ("base", it2_base)]:
            if not _cand or not _cand.strip():
                continue
            # S1: cross-lingual source faithfulness
            _s1 = self.relevance.score(query, _cand)
            # S2: alignment with retrieved target examples
            _s2 = (
                sum(self.relevance.score(_cand, r) for r in _refs) / len(_refs)
                if _refs else 0.0
            )
            _scored_drafts[_label] = {
                "text":        _cand,
                "source_sim":  round(_s1, 4),
                "context_sim": round(_s2, 4),
                "combined":    round(_w_source * _s1 + _w_context * _s2, 4),
            }

        # Build the candidates block passed to Qwen3
        _candidates_block: Optional[str] = None
        _best_draft_text: Optional[str] = None   # used only for empty-output fallback

        if "adapter" in _scored_drafts and "base" in _scored_drafts:
            _a, _b = _scored_drafts["adapter"], _scored_drafts["base"]
            _candidates_block = (
                f"Two candidate {_tgt_label} translations are provided for comparison."
                f"Scoring weights — source_sim (w={_w_source:.2f}): faithfulness to source meaning; "
                f"context_sim (w={_w_context:.2f}): domain alignment with retrieved examples "
                f"(weight scales with retrieval confidence={_retrieval_confidence:.3f})."
                f"Candidate A — Base IndicTrans2 "
                f"(source_sim={_b['source_sim']:.3f}, "
                f"context_sim={_b['context_sim']:.3f}, "
                f"combined={_b['combined']:.3f}):"
                f"  {_b['text']}"
                f"Candidate B — Fine-tuned IndicTrans2 "
                f"(source_sim={_a['source_sim']:.3f}, "
                f"context_sim={_a['context_sim']:.3f}, "
                f"combined={_a['combined']:.3f}):"
                f"  {_a['text']}"
                f"Using the retrieved examples above as your domain reference:"
                f"- Select the better candidate, OR combine the best parts of both, "
                f"OR write a new translation if both are inadequate."
                f"- The retrieved examples take priority over both candidates "
                f"for domain-specific terminology and style."
                f"- Do not simply pick the higher combined score — use your linguistic "
                f"judgment and the retrieved examples to make the best choice."
            )
            _ft_used = _a["combined"] >= _b["combined"]
            _best_draft_text = _a["text"] if _ft_used else _b["text"]
            logger.info(
                "Draft comparison — adapter(combined=%.4f) vs base(combined=%.4f) "
                "→ %s leads (Qwen3 makes final call)",
                _a["combined"], _b["combined"],
                "adapter" if _ft_used else "base",
            )
        elif "adapter" in _scored_drafts:
            _a = _scored_drafts["adapter"]
            _candidates_block = (
                f"Initial draft (fine-tuned IndicTrans2, "
                f"source_sim={_a['source_sim']:.3f}, "
                f"context_sim={_a['context_sim']:.3f}):"
                f"  {_a['text']}"
                f"Refine if needed. Retrieved examples take priority "
                f"for domain-specific terminology."
            )
            _ft_used = True
            _best_draft_text = _a["text"]
        elif "base" in _scored_drafts:
            _b = _scored_drafts["base"]
            _candidates_block = (
                f"Initial draft (base IndicTrans2, "
                f"source_sim={_b['source_sim']:.3f}, "
                f"context_sim={_b['context_sim']:.3f}):"
                f"  {_b['text']}"
                f"Refine if needed. Retrieved examples take priority "
                f"for domain-specific terminology."
            )
            _best_draft_text = _b["text"]

        # ── V2: FiD-inspired context fusion ─────────────────────────────────────
        # llm_ctx (best 5 from RECOMP) → FiDFusion → structured context block for LLM
        fid_context_block = ""
        if _FiDFusion is not None and llm_ctx:
            _N = {"english": "English", "hindi": "Hindi", "urdu": "Urdu"}
            _fid = _FiDFusion(k=5)
            fid_context_block = _fid.build_context(
                llm_ctx,
                src_lang=_N.get(src_lang.lower(), src_lang.title()),
                tgt_lang=_N.get(tgt_lang.lower(), tgt_lang.title()),
            )
            if _fid.estimate_tokens(fid_context_block) > 2000:
                fid_context_block = _fid.build_context_compact(
                    llm_ctx,
                    src_lang=_N.get(src_lang.lower(), src_lang.title()),
                    tgt_lang=_N.get(tgt_lang.lower(), tgt_lang.title()),
                )
            logger.debug("V2: FiD context block (RECOMP top-5): ~%d tokens",
                         _fid.estimate_tokens(fid_context_block))

        prompt = self._build_cot_prompt(query, src_lang, tgt_lang, llm_ctx,
                                         candidates_block=_candidates_block,
                                         fid_context=fid_context_block or None)

        raw = call_ollama(model_tag, prompt, timeout=180, src_lang=src_lang, tgt_lang=tgt_lang)

        translation, cot_thought = self._parse_cot_response(raw, query)

        # Bug 7 fallback: if Qwen3 returned only a <think> block (empty after stripping),
        # use the higher-scoring draft (_best_draft_text) rather than producing empty output.
        if not translation.strip() and _best_draft_text:
            translation = _best_draft_text
            cot_thought = (
                cot_thought
                + "\n[NOTE: CoT returned empty output — using best-scored draft as fallback]"
            ).strip()
            logger.warning(
                "_generate: CoT returned empty translation — fell back to best-scored draft"
            )

        # Self-correction always runs (CoT is permanently FULL — Gemini 3.1 Pro)
        # llm_ctx passed as reference examples (5 RECOMP-selected)
        _corrected, _analysis = self._cot_self_correct(
            query, translation, src_lang, tgt_lang,
            context_pairs=llm_ctx,
            model_tag=model_tag)
        if not (_corrected.startswith("[LLM error:") and
                any(sig in _corrected.lower() for sig in _TOKEN_LIMIT_SIGNALS)):
            translation = _corrected
            cot_thought = (cot_thought + "\n\n── Self-correction ──\n" + _analysis).strip()

        if tgt_lang.lower() in ("urdu", "ur", "urd"):
            # Arabic script validation — check output is actually in Urdu script
            if not _is_arabic_script(translation):
                logger.warning(
                    "Urdu output failed script check (not Arabic script) — "
                    "triggering force-script re-prompt. Preview: %s",
                    translation[:80]
                )
                cot_thought = (cot_thought +
                    "\n\n── Script validation ──\n"
                    f"WARNING: output was not in Arabic script.\n"
                    f"Non-script output: {translation[:120]}\n"
                    "Triggering force-Urdu re-prompt…").strip()
                translation = _force_urdu_script(translation, src_lang, model_tag)
                cot_thought = (cot_thought +
                    f"\nForced output: {translation[:120]}").strip()

        # ── chrF quality check against top corpus reference ─────────────────
        # See str_replace description above for why this is gated on
        # near-duplicate similarity rather than running unconditionally.
        _CHRF_REF_SIM_THRESHOLD = 0.90
        if top_ctx and _CHRF_AVAILABLE:
            _best     = top_ctx[0]
            _best_sim = float(_best.get("embed_score", _best.get("relevance_score", 0.0)))
            ctx_info["chrf_reference_similarity"] = round(_best_sim, 4)

            if _best_sim >= _CHRF_REF_SIM_THRESHOLD:
                top_ref     = _best.get("target", "")
                chrf_result = score_translation_quality(translation, top_ref)
                if chrf_result["available"]:
                    ctx_info["chrf_score"]   = chrf_result["chrf"]
                    ctx_info["chrf_quality"] = chrf_result["quality"]
                    if chrf_result["quality"] == "poor":
                        logger.warning(
                            "chrF=%.1f (poor) vs near-duplicate corpus reference "
                            "(sim=%.3f) — triggering extra self-correction pass",
                            chrf_result["chrf"], _best_sim)
                        _corrected2, _analysis2 = self._cot_self_correct(
                            query, translation, src_lang, tgt_lang,
                            context_pairs=llm_ctx,
                            model_tag=model_tag)
                        if not _corrected2.startswith("[LLM error:"):
                            translation = _corrected2
                            cot_thought = (
                                cot_thought +
                                f"\n\n── chrF quality gate (score={chrf_result['chrf']:.1f}, "
                                f"ref_sim={_best_sim:.3f}) ──\n" +
                                _analysis2
                            ).strip()
            else:
                # No corpus entry is close enough to `query` to serve as a
                # genuine reference translation — chrF against an unrelated
                # sentence is meaningless (structurally near-0 regardless of
                # quality), so don't compute/report it as "poor" and don't
                # spend an extra LLM call "fixing" something we can't measure.
                ctx_info["chrf_score"]   = None
                ctx_info["chrf_quality"] = "no_reference"
                logger.debug(
                    "chrF gate skipped — best retrieved match similarity "
                    "%.3f < %.2f (no near-duplicate reference)",
                    _best_sim, _CHRF_REF_SIM_THRESHOLD)

        # Update ctx_info with the scoring/selection split for the trace display
        ctx_info["recomp_scored"] = len(top_ctx)
        ctx_info["recomp_llm"]    = len(llm_ctx)
        trace = self.reasoner.build_trace(query, llm_ctx, translation, ctx_info)

        if cot_thought:
            trace.append(""); trace.append("├─ CHAIN-OF-THOUGHT SCRATCHPAD")
            for line in cot_thought.splitlines():
                trace.append(f"│  {line}")
            trace.append("│")

        # ── Draft comparison trace ────────────────────────────────────────────────
        if "adapter" in _scored_drafts and "base" in _scored_drafts:
            _a, _b = _scored_drafts["adapter"], _scored_drafts["base"]
            _winner = "Adapter" if _ft_used else "Base"
            trace += [
                "", "├─ DRAFT COMPARISON  (dynamic weights — Qwen3 makes final call)",
                f"│  Retrieval confidence : {_retrieval_confidence:.4f}  "
                f"→  w_source={_w_source:.4f}  w_context={_w_context:.4f}",
                f"│  Base IndicTrans2   : source_sim={_b['source_sim']:.4f}  "
                f"context_sim={_b['context_sim']:.4f}  combined={_b['combined']:.4f}",
                f"│  Fine-tuned Adapter : source_sim={_a['source_sim']:.4f}  "
                f"context_sim={_a['context_sim']:.4f}  combined={_a['combined']:.4f}",
                f"│  Score leader       : {_winner}  (Qwen3 may still choose either or synthesize)",
                "│",
            ]
        elif "adapter" in _scored_drafts:
            _a = _scored_drafts["adapter"]
            trace += [
                "", "├─ DRAFT (fine-tuned adapter only — no base output)",
                f"│  source_sim={_a['source_sim']:.4f}  context_sim={_a['context_sim']:.4f}",
                "│",
            ]
        elif "base" in _scored_drafts:
            _b = _scored_drafts["base"]
            trace += [
                "", "├─ DRAFT (base IndicTrans2 only — no adapter available)",
                f"│  source_sim={_b['source_sim']:.4f}  context_sim={_b['context_sim']:.4f}",
                "│",
            ]
        else:
            trace += ["", "├─ DRAFT", "│  Status : no draft available (both paths failed)", "│"]

        if _LANGGRAPH_AVAILABLE:
            trace.append("")
            trace.append("├─ ORCHESTRATION: LangGraph StateGraph")
            trace.append("│  Nodes: context_graph → retrieve → cot_rerank → reason → generate")
            trace.append("│")

        conf = top_ctx[0]["final_confidence"] if top_ctx else 0.30
        return {
            "translation":     translation,
            "cot_thought":     cot_thought,
            "confidence":      conf,
            "model_used": (
                (
                    "ft_model+base→" if ("adapter" in _scored_drafts and "base" in _scored_drafts)
                    else "ft_model→" if "adapter" in _scored_drafts
                    else f"{_it2_model_id}→" if "base" in _scored_drafts
                    else ""
                ) + model_tag
            ),
            "reasoning_trace": trace,
            "kg_stats":        {**self.kg.stats(), "ingested": getattr(self, "_ingested_count", 0)},
            "context_pairs":   llm_ctx,     # best 5 selected by RECOMP for LLM
        }

    # ── Public translate entry point ───────────────────────────────────────────
    def translate(self, query: str, src_lang: str, tgt_lang: str,
                  model_key: str, domain: str = "general") -> TranslationResult:
        """
        Translate via LangGraph StateGraph (if available) or direct method calls.
        CoT is permanently FULL: Qwen3 re-ranks, Gemini 3.1 Pro self-corrects.
        """
        cot_mode = CoTMode()   # always FULL
        if self._workflow is not None:
            # ── LangGraph path ──────────────────────────────────────────────
            initial_state: TranslationState = {
                "query":    query,
                "src_lang": src_lang,
                "tgt_lang": tgt_lang,
                "model_key":model_key,
                "cot_mode": "full",
                "domain":   domain,
            }
            try:
                final_state = self._workflow.invoke(initial_state)
                ctx_info = final_state.get("ctx_info", {})
                return TranslationResult(
                    translation        = final_state.get("translation", ""),
                    context_pairs      = final_state.get("context_pairs", []),
                    reasoning_trace    = final_state.get("reasoning_trace", []),
                    kg_stats           = final_state.get("kg_stats", {}),
                    context_graph_info = ctx_info,
                    confidence         = final_state.get("confidence", 0.30),
                    source_lang        = src_lang,
                    target_lang        = tgt_lang,
                    model_used         = final_state.get("model_used", model_key),
                    cot_thought        = final_state.get("cot_thought", ""),
                    cot_mode           = cot_mode.value,
                )
            except Exception as e:
                logger.warning("LangGraph execution failed (%s) — falling back to direct", e)
                # Fall through to direct path

        # ── Direct path (fallback) ──────────────────────────────────────────
        candidates, ctx_info = self._retrieve(query, src_lang, tgt_lang, domain=domain)
        ctx_info["cache_hit"]  = self._embed_cache_hit
        ctx_info["faiss_used"] = _LANGCHAIN_AVAILABLE and self.relevance._faiss_store is not None

        # CoT is always FULL — semantic reranking and self-correction always run
        candidates = self._cot_semantic_rerank(query, candidates, src_lang, tgt_lang)

        reasoned = self._reason(query, candidates, src_lang, tgt_lang,
                                 subgraph=self._last_subgraph)
        result   = self._generate(query, reasoned, src_lang, tgt_lang,
                                   model_key, cot_mode, ctx_info)

        return TranslationResult(
            translation        = result["translation"],
            context_pairs      = result["context_pairs"],
            reasoning_trace    = result["reasoning_trace"],
            kg_stats           = result["kg_stats"],
            context_graph_info = ctx_info,
            confidence         = result["confidence"],
            source_lang        = src_lang,
            target_lang        = tgt_lang,
            model_used         = result["model_used"],
            cot_thought        = result["cot_thought"],
            cot_mode           = cot_mode.value,
        )

    # ── Static helpers (unchanged from original) ───────────────────────────────
    @staticmethod
    def _clean_translation(raw: str, tgt_lang: str) -> str:
        import re as _re
        if not raw: return raw
        text = raw.strip()
        text = _re.sub(r"^```[\w]*\n?", "", text).strip()
        text = _re.sub(r"\n?```$", "", text).strip()
        text = _re.sub(r"^[\*\-•]\s*", "", text).strip()
        text = _re.sub(r'^["\'\u201c\u2018](.+?)["\'\u201d\u2019]$', r"\1", text, flags=_re.DOTALL).strip()
        _N = {"english": "English", "hindi": "Hindi", "urdu": "Urdu"}
        lang_label = _N.get(tgt_lang.lower(), tgt_lang.title())
        for prefix in (f"{lang_label}:", "Translation:", "Answer:", "Output:", "Result:"):
            if text.lower().startswith(prefix.lower()):
                text = text[len(prefix):].lstrip(); break
        text = _re.sub(r'^["\'\u201c\u2018](.+?)["\'\u201d\u2019]$', r"\1", text, flags=_re.DOTALL).strip()
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if lines:
            cleaned = []
            for line in lines:
                line = _re.sub(r"^[\*\-•]\s*", "", line).strip()
                line = _re.sub(r'^["\'\u201c\u2018](.+?)["\'\u201d\u2019]$', r"\1", line).strip()
                if line: cleaned.append(line)
            if cleaned:
                for line in cleaned:
                    if any(ord(c) > 127 for c in line): return line
                return cleaned[0]
        return text


    # ── Language-specific instructions (Fix 3) ───────────────────────────────
    _LANG_INSTRUCTIONS: Dict[str, str] = {
        "hindi": (
            "Script         : Devanagari only — never Roman transliteration.\n"
            "Register       : match source formality (आप formal / तुम informal / तू intimate).\n"
            "Vocabulary     : prefer tatsam (Sanskrit-origin) words for formal text; tadbhav for conversational.\n"
            "Numbers        : Devanagari numerals (१२३) for literary/formal, Arabic (123) for technical.\n"
            "Punctuation    : । for sentence end in prose, | for poetry.\n"
            "Gender/number  : ensure verb agreement matches subject gender and plurality.\n"
            "Avoid          : English loanwords when a clean Hindi equivalent exists."
        ),
        "urdu": (
            "Script         : Nastaliq Urdu only — never Roman Urdu, never Devanagari.\n"
            "Register       : match source formality (آپ formal / تم informal / تو intimate).\n"
            "Vocabulary     : prefer Perso-Arabic roots, not Hindi/Sanskrit equivalents.\n"
            "Punctuation    : ۔ for period, ؟ for question mark, ، for comma.\n"
            "Direction      : maintain right-to-left flow in all compound constructions.\n"
            "Gender/number  : ensure verb agreement with subject gender and plurality.\n"
            "Avoid          : Devanagari characters, Roman Urdu mixing."
        ),
        "english": (
            "Register       : match the formality level of the source text exactly.\n"
            "Terminology    : preserve domain-specific terms; do not over-translate.\n"
            "Style          : use natural English phrasing — avoid word-for-word calques.\n"
            "Avoid          : filler phrases like \'I would like to say\' not present in the source."
        ),
    }

    @classmethod
    def _build_cot_prompt(cls, query: str, src_lang: str, tgt_lang: str,
                           context: List[Dict],
                           ft_draft: Optional[str] = None,          # kept for compat
                           fid_context: Optional[str] = None,
                           candidates_block: Optional[str] = None) -> str:
        """
        Build the CoT translation prompt with FiD-style multi-passage context.

        candidates_block (preferred): pre-scored comparison of both drafts
          (adapter + base) with source_sim / context_sim scores, built in
          _generate() after unbiased scoring. Passed directly into the prompt
          so Qwen3 sees both options and makes the final selection.

        ft_draft: legacy single-draft path, kept for backward compatibility.
          Used only when candidates_block is None.

        fid_context: pre-built FiDFusion context block (top-5 RECOMP examples).
        """
        _N = {"english": "English", "hindi": "Hindi", "urdu": "Urdu"}
        src = _N.get(src_lang.lower(), src_lang.title())
        tgt = _N.get(tgt_lang.lower(), tgt_lang.title())
        MAX_WORDS = 2000
        words = query.split()
        if len(words) > MAX_WORDS:
            query = " ".join(words[:MAX_WORDS]) + "..."

        # ── Fix 1: threshold 0.25 matches cosine similarity range (0–1) ──────
        # Old code used > 5.0 which is impossible for sentence embeddings,
        # meaning zero context was ever injected.
        score_filtered = [
            p for p in context
            if p.get("embed_score", p.get("bm25_score", 0)) > 0.25
        ]
        token_matched = [
            p for p in context
            if p not in score_filtered and
               any(t in p.get("source", "").lower()
                   for t in query.lower().split()[:5])
        ]
        all_candidates = score_filtered + token_matched

        # ── Fix 2: 10 examples in two tiers, diverse, best-last ──────────────
        # Tier A (score > 0.55): up to 4 high-confidence anchors
        # Tier B (0.25–0.55)   : up to 6 supporting examples
        # Diversity check      : skip near-duplicate sources (>90% token overlap)
        # Order                : Tier B first, Tier A last → best example is
        #                        closest to the query (LLM recency bias)

        def _token_overlap(a: str, b: str) -> float:
            ta = set(a.lower().split())
            tb = set(b.lower().split())
            if not ta or not tb:
                return 0.0
            return len(ta & tb) / min(len(ta), len(tb))

        def _deduplicate(pool: List[Dict], max_n: int) -> List[Dict]:
            chosen: List[Dict] = []
            for cand in sorted(pool, key=lambda x: x.get("embed_score", x.get("bm25_score", 0)), reverse=True):
                src_text = cand.get("source", "")
                if all(_token_overlap(src_text, c.get("source", "")) < 0.90 for c in chosen):
                    chosen.append(cand)
                if len(chosen) >= max_n:
                    break
            return chosen

        tier_a = _deduplicate(
            [p for p in all_candidates if p.get("embed_score", p.get("bm25_score", 0)) > 0.55],
            max_n=4,
        )
        tier_b = _deduplicate(
            [p for p in all_candidates if p not in tier_a],
            max_n=6,
        )

        # Order: tier_b (supporting) first, tier_a (high-conf) last — best nearest query
        tiered_ctx = tier_b + tier_a

        # Fallback: if nothing passed the threshold at all, take top 5 raw
        if not tiered_ctx:
            tiered_ctx = context[:5]

        # ── Fix 3: per-language instruction block ─────────────────────────────
        lang_rules = cls._LANG_INSTRUCTIONS.get(tgt_lang.lower(), "")

        prompt = (
            f"You are an expert {src}→{tgt} machine translation system "
            f"with deep linguistic knowledge.\n"
        )
        if lang_rules:
            prompt += f"\nLanguage rules for {tgt}:\n{lang_rules}\n"

        # ── V2: use FiD pre-built context block when available ───────────────────
        # FiD context replaces the inline example building — cleaner tier ordering
        if fid_context:
            prompt += f"\n{fid_context}\n"
        elif tiered_ctx:
            prompt += (
                f"\nBelow are {len(tiered_ctx)} contextually relevant parallel examples "
                f"from a knowledge graph (ordered: supporting → high-confidence).\n"
                f"The last example is the closest match — weight it most heavily.\n\n"
            )
            for i, p in enumerate(tiered_ctx, 1):
                score  = p.get("embed_score", p.get("bm25_score", 0))
                reason = p.get("cot_rerank_reason", "")
                tier_label = "high-conf" if score > 0.55 else "supporting"
                prompt += (
                    f"Example {i} [{tier_label}, score={score:.3f}]:\n"
                    f"  {src}: {p['source']}\n"
                    f"  {tgt}: {p['target']}\n"
                )
                if reason:
                    prompt += f"  [Relevance: {reason}]\n"
                prompt += "\n"

        # ── Candidate drafts (unbiased comparison or single draft) ─────────────
        if candidates_block:
            prompt += f"\n{candidates_block}\n\n"
        elif ft_draft:
            # Legacy single-draft path (backward compat)
            prompt += (
                f"Initial draft (IndicTrans2):\n"
                f"  {ft_draft}\n\n"
                f"Refine if needed. Retrieved examples take priority "
                f"for domain-specific terminology.\n\n"
            )

        prompt += (
            f"Now translate this {src} text to {tgt}.\n\n"
            f"You MUST respond using EXACTLY this format — no deviations:\n\n"
            f"THOUGHT: [your reasoning about meaning, register, key terms, and structure]\n"
            f"TRANSLATION: [the complete {tgt} translation only — preserve all paragraphs]\n\n"
            f"Critical rules:\n"
            f"- TRANSLATION section: ONLY {tgt} text, nothing else\n"
            f"- Translate the COMPLETE source text — never truncate or summarise\n"
            f"- Preserve paragraph breaks from the source\n"
            f"- Do NOT use STEP 1/2/3 format\n"
            f"- Do NOT add any text after the TRANSLATION section\n\n"
            f"Source ({src}):\n{query}\n"
            f"THOUGHT:"
        )
        return prompt

    @staticmethod
    def _parse_cot_response(raw: str, fallback_query: str) -> Tuple[str, str]:
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        thought, translation = "", ""
        if "TRANSLATION:" in raw:
            parts       = raw.split("TRANSLATION:", 1)
            thought_raw = parts[0]
            trans_raw   = parts[1].strip()
            thought     = thought_raw.replace("THOUGHT:", "").strip()
            skip_prefixes = ("STEP ", "Note:", "Source:", "THOUGHT:", "[", "---")
            trans_lines = []
            for line in trans_raw.splitlines():
                stripped = line.strip()
                if not stripped:
                    if trans_lines: trans_lines.append("")
                    continue
                if any(stripped.startswith(p) for p in skip_prefixes): continue
                stripped = re.sub(r"^[\*\-•]\s*", "", stripped).strip()
                # Only strip ASCII quotes — never strip Arabic/Urdu characters
                stripped = re.sub(r'["\u201c\u201d\u2018\u2019]', '', stripped).strip()
                if stripped: trans_lines.append(stripped)
            while trans_lines and not trans_lines[-1]: trans_lines.pop()
            translation = "\n".join(trans_lines) if trans_lines else ""
            if not translation and trans_raw: translation = trans_raw
        elif "THOUGHT:" in raw:
            thought = raw.replace("THOUGHT:", "").strip()
            lines = [l.strip() for l in raw.splitlines() if l.strip()]
            for line in reversed(lines):
                if not any(line.startswith(p) for p in ("STEP ", "THOUGHT:", "Note:", "Source")):
                    translation = line; break
            if not translation and lines: translation = lines[-1]
        else:
            lines = [l.strip() for l in raw.splitlines() if l.strip()]
            for line in lines:
                if not line.startswith("STEP "): translation = line; break
            thought = raw.strip()
        return translation or raw.strip(), thought

    @staticmethod
    def corpus_to_json(df: pd.DataFrame, src_col: str, tgt_col: str,
                       src_lang: str, tgt_lang: str) -> str:
        records = []
        for _, row in df.iterrows():
            src = str(row.get(src_col, "")).strip()
            tgt = str(row.get(tgt_col, "")).strip()
            if src and tgt and src != "nan" and tgt != "nan":
                records.append({
                    "instruction":     f"Translate from {src_lang} to {tgt_lang}",
                    "input":           src, "output": tgt,
                    "source_language": src_lang, "target_language": tgt_lang,
                })
        return json.dumps(records, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# Fine-Tuning Pipeline (unchanged from original)
# ─────────────────────────────────────────────────────────────────────────────
# ── IndicTrans2 language codes (ai4bharat models) ────────────────────────────
# indic-indic: best for Hindi↔Urdu (same family, trained together)
# en-indic   : best for English→Hindi/Urdu
# indic-en   : best for Hindi/Urdu→English
INDICTRANS2_LANG_CODES: Dict[str, str] = {
    "english": "eng_Latn",
    "hindi":   "hin_Deva",
    "urdu":    "urd_Arab",
}

# Model selection guide:
#   Hindi↔Urdu             → "ai4bharat/indictrans2-indic-indic-1B"
#   English→Hindi/Urdu     → "ai4bharat/indictrans2-en-indic-1B"
#   Hindi/Urdu→English     → "ai4bharat/indictrans2-indic-en-1B"
INDICTRANS2_MODEL_FOR_PAIR: Dict[str, str] = {
    "hindi_urdu":    "ai4bharat/indictrans2-indic-indic-1B",
    "urdu_hindi":    "ai4bharat/indictrans2-indic-indic-1B",
    "english_hindi": "ai4bharat/indictrans2-en-indic-1B",
    "english_urdu":  "ai4bharat/indictrans2-en-indic-1B",
    "hindi_english": "ai4bharat/indictrans2-indic-en-1B",
    "urdu_english":  "ai4bharat/indictrans2-indic-en-1B",
}


# ─────────────────────────────────────────────────────────────────────────────
# _it2_run — correct IndicTrans2 inference entry point
# ─────────────────────────────────────────────────────────────────────────────
# Root-cause of all recurring errors was threefold:
#
#  1. filterwarnings("error", ".*not recognized.*") was catching HuggingFace
#     UserWarnings and converting them to exceptions — aborting the strategies
#     that would have worked, falling through to the wrong Strategy 4.
#
#  2. Strategy 4's >>lang_code<< prefix is the NLLB / MarianMT format.
#     IndicTrans2 expects plain "lang_code text" (no brackets) for the
#     fallback path, or proper IndicProcessor preprocessing.
#
#  3. IndicProcessor.preprocess_batch() from the IndicTransTokenizer pip
#     package was never being called.  IndicTrans2 requires this for correct
#     Unicode normalisation and language-token insertion.
#
# Fix: one clean function that uses IndicProcessor when available (correct
# path) and falls back to the "lang_code text" prefix format otherwise.
# All HF tokenizer warnings are suppressed — they are cosmetic noise.
# ─────────────────────────────────────────────────────────────────────────────
def _it2_run(
    entry: dict,
    text: str,
    src_code: str,
    tgt_code: str,
    max_new_tokens: int = 256,
    num_beams: int = 5,
) -> str:
    """
    Run a single IndicTrans2 inference given a loaded cache entry dict.

    entry must contain: tokenizer, model, device, and optionally ip (IndicProcessor).
    Uses IndicProcessor if available; falls back to src_lang/tgt_lang kwargs or
    plain lang-code prefix otherwise.

    FIX (Bug 1): Try tokenizer src_lang/tgt_lang kwargs first — the IndicTransTokenizer
    (trust_remote_code=True) accepts these and sets forced_bos_token_id automatically.
    Plain text prefix ("hin_Deva text") is ONLY used when kwargs raise TypeError.

    FIX (Bug 2): Reduce num_beams to 1 on CPU — beam search with 5 beams on a 1B
    parameter model on CPU can take several minutes per sentence, causing the UI
    to appear stuck. Greedy decoding (num_beams=1) is fast enough on CPU.

    FIX (invalid arguments): Filter inputs to safe keys only before passing to
    generate(), preventing "unexpected keyword argument" errors from extra keys
    (e.g. token_type_ids, forced_bos_token_id already extracted separately).

    FIX (NoneType shape error): Guard every step — empty text, None/empty batch
    from IndicProcessor, missing input_ids after safe_keys filtering, and None
    output from model.generate() all raise clear ValueError instead of crashing
    with "'NoneType' object has no attribute 'shape'".
    """
    import torch
    import warnings as _w

    tok    = entry["tokenizer"]
    mdl    = entry["model"]
    device = entry["device"]
    ip     = entry.get("ip")   # IndicProcessor — may be None

    # Guard: empty or whitespace-only input causes tokenizer to return
    # zero-length tensors, which makes model.generate() crash on .shape
    text = (text or "").strip()
    if not text:
        logger.warning("_it2_run: empty input text — returning empty string")
        return ""

    # On CPU reduce beams — beam search with a 1B-param model on CPU is
    # extremely slow. Greedy (num_beams=1) gives acceptable quality and
    # finishes in seconds rather than minutes.
    if device == "cpu" and num_beams > 2:
        num_beams = 2

    def _safe_generate(inputs: dict) -> str:
        """Inner helper: validates inputs, calls generate, decodes. Returns '' on any failure."""
        # input_ids is mandatory — if missing or None, generate() crashes on .shape
        if not inputs or inputs.get("input_ids") is None:
            logger.warning("_it2_run: input_ids missing from tokenizer output — skipping generate")
            return ""
        if hasattr(inputs["input_ids"], "shape") and inputs["input_ids"].shape[1] == 0:
            logger.warning("_it2_run: input_ids has zero sequence length — skipping generate")
            return ""
        gen_kwargs: dict = {
            "use_cache": True, "min_length": 0, "max_length": max_new_tokens,
            "num_beams": num_beams, "num_return_sequences": 1,
        }
        forced_bos = inputs.pop("_forced_bos", None)

        # ── forced_bos_token_id resolution ───────────────────────────────────
        # IndicTrans2 REQUIRES forced_bos_token_id to tell the decoder which
        # language to generate. Without it, generate() falls back to the
        # model config's decoder_start_token_id — which is None in every
        # ai4bharat/indictrans2-* checkpoint — causing beam-search to call
        # None.shape and crash with 'NoneType' object has no attribute 'shape'.
        #
        # Root cause: forced_bos_token_id is None when:
        #   • ip (IndicProcessor) is unavailable (transformers≥5.0 import bug
        #     or package not installed), AND
        #   • the IndicTransTokenizer's src_lang/tgt_lang kwargs don't write
        #     forced_bos_token_id into the BatchEncoding (observed in some
        #     tokenizer versions), OR Strategy-2 plain-prefix was used.
        #
        # Fix: resolve the target-language token ID directly from the tokenizer
        # vocabulary as a guaranteed fallback.
        if forced_bos is None:
            try:
                _cand = tok.convert_tokens_to_ids(tgt_code)
                _unk  = getattr(tok, "unk_token_id", None)
                if _cand is not None and _cand != _unk:
                    forced_bos = _cand
                    logger.debug(
                        "_it2_run: forced_bos_token_id resolved from vocab — "
                        "%s → %d", tgt_code, forced_bos,
                    )
            except Exception:
                pass

        if forced_bos is not None:
            gen_kwargs["forced_bos_token_id"] = forced_bos
        else:
            # Last resort: provide decoder_input_ids explicitly so generate()
            # never needs to create them from a (possibly None) config token.
            if "decoder_input_ids" not in inputs:
                _start = (
                    getattr(getattr(mdl, "config", None), "decoder_start_token_id", None)
                    or getattr(getattr(mdl, "config", None), "bos_token_id", None)
                    or 2   # SentencePiece <s> — present in every IT2 vocab
                )
                inputs["decoder_input_ids"] = torch.tensor(
                    [[_start]], dtype=torch.long,
                    device=inputs["input_ids"].device,
                )
                logger.warning(
                    "_it2_run: forced_bos_token_id unavailable — "
                    "seeding decoder with token %d; output language may be wrong",
                    _start,
                )

        try:
            with torch.inference_mode():
                generated = mdl.generate(**inputs, **gen_kwargs)
        except Exception as gen_err:
            logger.error("_it2_run: mdl.generate() failed: %s", gen_err)
            return ""
        # Guard against None or empty generate output
        if generated is None:
            logger.warning("_it2_run: mdl.generate() returned None")
            return ""
        if not hasattr(generated, "detach"):
            logger.warning("_it2_run: unexpected generate output type %s", type(generated))
            return ""
        with _w.catch_warnings():
            _w.filterwarnings("ignore")
            decoded = tok.batch_decode(
                generated.detach().cpu().tolist(),
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
        return decoded[0].strip() if decoded else ""

    if ip is not None:
        # ── Correct path: IndicProcessor preprocessing ───────────────────────
        # preprocess_batch normalises text and inserts the language token
        # in the format the tokenizer expects.
        try:
            batch = ip.preprocess_batch([text], src_lang=src_code, tgt_lang=tgt_code)
        except Exception as pp_err:
            logger.warning("_it2_run: IndicProcessor.preprocess_batch failed (%s) — using raw text", pp_err)
            batch = [text]

        # Guard: preprocess_batch can return None or empty list
        if not batch or batch[0] is None:
            logger.warning("_it2_run: IndicProcessor returned empty batch — using raw text fallback")
            batch = [f"{src_code} {text}"]

        with _w.catch_warnings():
            _w.filterwarnings("ignore")
            try:
                raw_enc = tok(
                    batch,
                    truncation=True,
                    padding="longest",
                    return_tensors="pt",
                    return_attention_mask=True,
                )
            except Exception as tok_err:
                logger.error("_it2_run: tokenizer failed: %s", tok_err)
                return ""

        # Extract forced_bos_token_id before moving to device (it may be a scalar)
        forced_bos = raw_enc.pop("forced_bos_token_id", None)
        if forced_bos is not None and hasattr(forced_bos, "item"):
            forced_bos = forced_bos.item()
        safe_keys = {"input_ids", "attention_mask", "decoder_input_ids", "decoder_attention_mask"}
        inputs = {k: v.to(device) for k, v in raw_enc.items() if k in safe_keys}
        inputs["_forced_bos"] = forced_bos  # pass through _safe_generate

        raw_result = _safe_generate(inputs)
        if not raw_result:
            return ""
        try:
            translations = ip.postprocess_batch([raw_result], lang=tgt_code)
            return translations[0] if translations else raw_result
        except Exception:
            return raw_result

    else:
        # ── Fallback path (no IndicProcessor) ────────────────────────────────
        # Strategy 1: Try IndicTransTokenizer-style src_lang / tgt_lang kwargs.
        # The custom tokenizer (trust_remote_code=True) accepts these and sets
        # forced_bos_token_id to the target-language token automatically.
        # Strategy 2: Plain "lang_code text" prefix if kwargs raise TypeError.
        # NOTE: >>lang_code<< (NLLB/Marian format) is WRONG for IndicTrans2 and
        # causes "Invalid source language tag: >>hin_Deva<<". Use "hin_Deva text"
        # (no angle-brackets) or, better, the src_lang= kwarg (Strategy 1).
        forced_bos = None
        raw_enc = None

        with _w.catch_warnings():
            _w.filterwarnings("ignore")
            # Strategy 1 — IndicTransTokenizer kwargs
            try:
                raw_enc = tok(
                    [text],
                    src_lang=src_code,
                    tgt_lang=tgt_code,
                    truncation=True,
                    padding="longest",
                    return_tensors="pt",
                    return_attention_mask=True,
                )
            except TypeError:
                pass  # fall through to Strategy 2

            # Strategy 2 — plain text prefix
            if raw_enc is None:
                preprocessed = f"{src_code} {text}"
                try:
                    raw_enc = tok(
                        [preprocessed],
                        truncation=True,
                        padding="longest",
                        return_tensors="pt",
                        return_attention_mask=True,
                    )
                except Exception as tok_err:
                    logger.error("_it2_run: fallback tokenizer failed: %s", tok_err)
                    return ""

        if raw_enc is None:
            logger.error("_it2_run: all tokenizer strategies failed")
            return ""

        # Extract forced_bos_token_id so we can pass it explicitly to generate()
        forced_bos = raw_enc.pop("forced_bos_token_id", None)
        if forced_bos is not None and hasattr(forced_bos, "item"):
            forced_bos = forced_bos.item()

        # Filter to keys that the model's forward / generate accept
        safe_keys = {"input_ids", "attention_mask", "decoder_input_ids", "decoder_attention_mask"}
        inputs = {k: v.to(device) for k, v in raw_enc.items() if k in safe_keys}
        inputs["_forced_bos"] = forced_bos

        result = _safe_generate(inputs)
        return result


# ── IndicProcessor (training-mode) singleton ─────────────────────────────────
# Separate from the inference=True processor used by _load_indictrans2 /
# FTInferenceEngine — AI4Bharat's own huggingface_interface/train_lora.py uses
# IndicProcessor(inference=False) for fine-tuning preprocessing.
_IP_TRAIN_CACHE: Dict[str, Any] = {"ip": None, "tried": False}

def _get_train_indic_processor():
    """Lazily build/cache an IndicProcessor(inference=False) for fine-tuning
    preprocessing (used by FineTuner.run() and the joint training loop).
    Returns None if IndicTransToolkit is not installed."""
    if not _IP_TRAIN_CACHE["tried"]:
        _IP_TRAIN_CACHE["tried"] = True
        try:
            from IndicTransToolkit import IndicProcessor
            _IP_TRAIN_CACHE["ip"] = IndicProcessor(inference=False)
            logger.info("IndicProcessor(inference=False) loaded for training preprocessing.")
        except Exception as e:
            logger.warning("IndicProcessor unavailable for training preprocessing: %s", e)
    return _IP_TRAIN_CACHE["ip"]


# Tokeniser shim used by FineTuner.run() and the joint-training loop.
def _it2_tokenize(tok, texts, src_code, tgt_code, is_target: bool = False, **kwargs):
    """
    Tokenise `texts` for IndicTrans2 fine-tuning.

    FIX (Bug 6 — SRC/TGT vocab mismatch): IndicTrans2 has SEPARATE
    source/target SentencePiece vocabularies (dict.SRC.json vs
    dict.TGT.json — sizes differ by roughly 4x for en-indic). Encoding
    target (label) text with the tokenizer's default (source) call produces
    token ids from the WRONG vocabulary — this either crashes inside the
    seq2seq loss (indic→en direction, where label ids can exceed the small
    English output vocab → "Generator forward failed: ... out of bounds"),
    or silently trains on meaningless labels (en→indic direction).

    FIX: when is_target=True, encode inside tok.as_target_tokenizer() —
    exactly as AI4Bharat's own huggingface_interface/train_lora.py does — so
    labels are drawn from the TARGET vocabulary.

    FIX (Bug 3 — "invalid keyword arguments"): never pass src_lang=/tgt_lang=
    to the tokenizer's __call__ (IndicTransTokenizer does not accept these).
    Language tags are inserted as TEXT via IndicProcessor.preprocess_batch()
    before tokenisation (or a manual "<src> <tgt> text" prefix — including
    BOTH language codes, unlike the old single-code prefix — if
    IndicTransToolkit isn't installed).
    """
    import warnings as _w
    from contextlib import nullcontext

    single     = isinstance(texts, str)
    text_list  = [texts] if single else list(texts)

    ip = _get_train_indic_processor()
    if ip is not None:
        try:
            text_list = ip.preprocess_batch(
                text_list, src_lang=src_code, tgt_lang=tgt_code, is_target=is_target)
        except Exception as e:
            logger.warning("IndicProcessor.preprocess_batch failed (%s) — using prefix fallback", e)
            text_list = [f"{src_code} {tgt_code} {t}" for t in text_list]
    else:
        text_list = [f"{src_code} {tgt_code} {t}" for t in text_list]

    call_kwargs = dict(
        truncation=kwargs.get("truncation", True),
        padding=kwargs.get("padding", True),
        return_tensors=kwargs.get("return_tensors", "pt"),
        max_length=kwargs.get("max_length", 512),
    )

    tok_input  = text_list[0] if single else text_list
    target_ctx = getattr(tok, "as_target_tokenizer", None)
    with _w.catch_warnings():
        _w.filterwarnings("ignore")
        with (target_ctx() if (is_target and callable(target_ctx)) else nullcontext()):
            return tok(tok_input, **call_kwargs)


@dataclass
class FineTuneConfig:
    # ── Model selection ───────────────────────────────────────────────────────
    # Set automatically based on src_lang/tgt_lang when using auto_select_model=True
    # Manual override: set base_model to any HuggingFace model ID
    base_model:        str  = "ai4bharat/indictrans2-indic-indic-1B"
    auto_select_model: bool = True   # auto-pick best IndicTrans2 variant per pair

    # ── Output ────────────────────────────────────────────────────────────────
    output_dir:        str  = "./ft_model"

    # ── Training hyperparams (tuned for IndicTrans2 + Urdu/Hindi quality) ────
    num_epochs:                  int   = 5      # was 12 — more data > more epochs
    batch_size:                  int   = 2
    gradient_accumulation_steps: int   = 16     # was 8 — effective batch = 32
    learning_rate:               float = 1e-4   # was 3e-5 — faster convergence
    warmup_steps:                int   = 200
    weight_decay:                float = 0.01
    max_seq_len:                 int   = 256    # was 160 — handles longer Urdu sentences
    save_total_limit:            int   = 2      # keep only best 2 checkpoints

    # ── LoRA config (increased capacity for Urdu morphology) ─────────────────
    lora_r:       int   = 64     # was 16 — higher rank = learns more Urdu patterns
    lora_alpha:   int   = 128    # always 2× lora_r
    lora_dropout: float = 0.05

    # ── QLoRA (4-bit quantisation) — active by default ────────────────────────
    # QLoRA loads the base model in 4-bit NF4, runs LoRA adapters in fp16,
    # and uses double-quantisation to compress the quantisation constants.
    # Memory saving vs plain LoRA: ~65–70% reduction on the 1B IndicTrans2 model.
    # Requires: pip install bitsandbytes
    use_4bit:                  bool  = True      # set False for plain fp16 LoRA
    bnb_4bit_quant_type:       str   = "nf4"     # NormalFloat4 — optimal for normal-distributed weights
    bnb_4bit_compute_dtype:    str   = "float16" # fp16 compute; weights stored in 4-bit
    bnb_4bit_use_double_quant: bool  = True      # quantise the quant constants (~0.4 bits saved/param)

    @staticmethod
    def for_pair(src_lang: str, tgt_lang: str,
                 output_dir: str = "./ft_model") -> "FineTuneConfig":
        """
        Factory: return the best FineTuneConfig for a given language pair.

        Hindi↔Urdu  → indictrans2-indic-indic-1B  (Option A)
        Eng→Hi/Ur   → indictrans2-en-indic-1B     (Option B)
        Hi/Ur→Eng   → indictrans2-indic-en-1B
        """
        pair_key   = f"{src_lang.lower()}_{tgt_lang.lower()}"
        base_model = INDICTRANS2_MODEL_FOR_PAIR.get(
            pair_key,
            "ai4bharat/indictrans2-indic-indic-1B"  # safe default
        )
        return FineTuneConfig(
            base_model        = base_model,
            auto_select_model = True,
            output_dir        = output_dir,
        )

@dataclass
class FineTuneResult:
    success:      bool
    message:      str
    model_path:   str       = ""
    epochs_done:  int       = 0
    train_loss:   float     = 0.0
    num_samples:  int       = 0
    log:          List[str] = field(default_factory=list)


class FineTuner:
    def __init__(self, config: Optional[FineTuneConfig] = None):
        self.config = config or FineTuneConfig()
        self._log:  List[str] = []

    @staticmethod
    def is_already_finetuned(output_dir: str) -> bool:
        return any(os.path.isfile(os.path.join(output_dir, f))
                   for f in ["adapter_config.json", "config.json"])

    @staticmethod
    def resolve_model_dir(relative_path: str) -> str:
        return os.path.abspath(relative_path)

    @staticmethod
    def read_marker(output_dir: str) -> Dict:
        import json as _json
        marker_path = os.path.join(output_dir, "ft_marker.json")
        if not os.path.isfile(marker_path):
            adapter_path = os.path.join(output_dir, "adapter_config.json")
            if os.path.isfile(adapter_path):
                try:
                    with open(adapter_path, "r", encoding="utf-8") as f:
                        data = _json.load(f)
                    return {"finetuned_at": "", "base_model": data.get("base_model_name_or_path", "unknown"), "num_samples": 0}
                except Exception:
                    pass
            return {}
        try:
            with open(marker_path, "r", encoding="utf-8") as f:
                return _json.load(f)
        except Exception:
            return {}

    @staticmethod
    def write_marker(output_dir: str, meta: Dict) -> None:
        import json as _json
        from datetime import datetime as _dt
        os.makedirs(output_dir, exist_ok=True)
        marker_path = os.path.join(output_dir, "ft_marker.json")
        payload = {"finetuned_at": _dt.now().strftime("%Y-%m-%dT%H:%M:%S"), **meta}
        with open(marker_path, "w", encoding="utf-8") as f:
            _json.dump(payload, f, indent=2)

    def _emit(self, msg: str):
        logger.info(msg); self._log.append(msg)

    @staticmethod
    def _check_deps(use_4bit: bool = True) -> Tuple[bool, str]:
        base_pkgs = ["transformers", "peft", "torch", "datasets"]
        pkgs = base_pkgs + (["bitsandbytes"] if use_4bit else [])
        missing = []
        for pkg in pkgs:
            try: __import__(pkg)
            except ImportError: missing.append(pkg)
        if missing:
            return False, f"Missing: {', '.join(missing)}. Run: pip install {' '.join(missing)}"
        return True, "ok"

    def _build_dataset(self, records: List[Dict]):
        from datasets import Dataset
        return Dataset.from_list([{"source": r["input"], "target": r["output"]} for r in records])

    def validate_corpus(self, json_str: str) -> Tuple[bool, str, List[Dict]]:
        try:
            records = json.loads(json_str)
        except json.JSONDecodeError as e:
            return False, f"Invalid JSON: {e}", []
        if not isinstance(records, list) or len(records) == 0:
            return False, "JSON must be a non-empty list.", []
        clean, bad = [], 0
        for rec in records:
            src = str(rec.get("input", "")).strip()
            tgt = str(rec.get("output", "")).strip()
            if not src or not tgt or len(src) < 2 or len(tgt) < 2 or len(tgt) < len(src) * 0.1:
                bad += 1; continue
            clean.append(rec)
        if not clean:
            return False, "No valid pairs found.", []
        return True, f"Validated {len(clean)} pairs ({bad} skipped).", clean

    def run(self, json_str: str,
             src_lang: str = "hindi", tgt_lang: str = "urdu") -> FineTuneResult:
        """
        Fine-tune IndicTrans2 on a parallel corpus.

        Model auto-selection (when cfg.auto_select_model=True):
          hindi↔urdu             → ai4bharat/indictrans2-indic-indic-1B
          english→hindi/urdu     → ai4bharat/indictrans2-en-indic-1B
          hindi/urdu→english     → ai4bharat/indictrans2-indic-en-1B

        LoRA config: r=64, alpha=128 — higher capacity for Urdu morphology
        Seq length : 256 — handles long Urdu compound-verb sentences
        """
        self._log = []
        cfg = self.config

        # ── Auto-select best IndicTrans2 variant for this language pair ───────
        if cfg.auto_select_model:
            pair_key   = f"{src_lang.lower()}_{tgt_lang.lower()}"
            best_model = INDICTRANS2_MODEL_FOR_PAIR.get(pair_key, cfg.base_model)
            if best_model != cfg.base_model:
                self._emit(
                    f"🔀 Auto-selected model: {best_model} "
                    f"(pair: {src_lang}→{tgt_lang})")
                cfg.base_model = best_model

        ok, dep_msg = self._check_deps(use_4bit=cfg.use_4bit)
        if not ok:
            return FineTuneResult(success=False, message=dep_msg, log=self._log)
        self._emit("✓ Dependencies found.")

        ok, val_msg, records = self.validate_corpus(json_str)
        self._emit(val_msg)
        if not ok:
            return FineTuneResult(success=False, message=val_msg, log=self._log)

        import torch
        from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM,
                                   Seq2SeqTrainingArguments, Seq2SeqTrainer,
                                   DataCollatorForSeq2Seq, BitsAndBytesConfig)
        from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._emit(f"🖥  Device: {device.upper()}  |  Pairs: {len(records)}")

        # IndicTrans2 is the only supported model family
        self._emit(
            f"⬇  Loading base model: {cfg.base_model}  [IndicTrans2]"
        )

        # ── Load tokenizer ────────────────────────────────────────────────────
        try:
            # IndicTrans2 tokenizer (SentencePiece based)
            # Requires: pip install git+https://github.com/AI4Bharat/IndicTrans2
            try:
                from transformers import AutoTokenizer as _AutoTok
                tokenizer = _AutoTok.from_pretrained(
                    cfg.base_model, trust_remote_code=True)
                self._emit("✓ IndicTrans2 tokenizer loaded")
            except Exception as _e:
                self._emit(f"⚠  IndicTrans2 tokenizer fallback: {_e}")
                tokenizer = AutoTokenizer.from_pretrained(
                    cfg.base_model, trust_remote_code=True)

            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

        except Exception as e:
            return FineTuneResult(
                success=False, message=f"Tokenizer load failed: {e}", log=self._log)

        # ── Patch IndicTrans2 tie_weights for transformers ≥ 4.44 ─────────────
        # Must run after the tokenizer load (which imports modeling_indictrans.py
        # into sys.modules via trust_remote_code) and before from_pretrained().
        _patch_it2_tie_weights()

        # ── Load base model ───────────────────────────────────────────────────
        try:
            load_kwargs: Dict = {
                "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
                "trust_remote_code": True,   # required for IndicTrans2
            }

            # QLoRA: attach 4-bit quantisation config so bitsandbytes quantises
            # the base model on load.  This cuts VRAM ~65-70% vs plain fp16.
            if cfg.use_4bit and torch.cuda.is_available():
                _compute_dtype = (torch.bfloat16
                                  if cfg.bnb_4bit_compute_dtype == "bfloat16"
                                  else torch.float16)
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit               = True,
                    bnb_4bit_quant_type        = cfg.bnb_4bit_quant_type,
                    bnb_4bit_compute_dtype     = _compute_dtype,
                    bnb_4bit_use_double_quant  = cfg.bnb_4bit_use_double_quant,
                )
                # bitsandbytes places the model on GPU automatically — do NOT call .to(device)
                load_kwargs["device_map"] = "auto"
                self._emit(
                    f" QLoRA enabled — 4-bit NF4 | compute: {cfg.bnb_4bit_compute_dtype} "
                    f"| double-quant: {cfg.bnb_4bit_use_double_quant}"
                )
            else:
                if cfg.use_4bit and not torch.cuda.is_available():
                    self._emit("⚠  QLoRA requested but no CUDA GPU found — falling back to fp16 LoRA")

            model = AutoModelForSeq2SeqLM.from_pretrained(cfg.base_model, **load_kwargs)

            # Only call .to(device) for plain LoRA — bitsandbytes manages placement for QLoRA
            if not (cfg.use_4bit and torch.cuda.is_available()):
                model.to(device)

        except Exception as e:
            return FineTuneResult(
                success=False, message=f"Model load failed: {e}", log=self._log)
        self._emit("✓ Model loaded.")

        # ── QLoRA: prepare 4-bit model for gradient flow ─────────────────────
        # Casts non-quantised layers (LayerNorm, embed) to fp32, enables
        # gradient checkpointing through the frozen quantised base.
        # Must run BEFORE get_peft_model so LoRA adapters attach to a prepared model.
        if cfg.use_4bit and torch.cuda.is_available():
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=True)
            self._emit("✓ Model prepared for k-bit training (gradient checkpointing enabled)")

        # ── LoRA configuration — IndicTrans2 only ────────────────────────────
        # r=64, alpha=128: higher capacity captures Urdu morphological complexity.
        # QLoRA: also target fc1/fc2 (FFN layers) since 4-bit quantisation frees
        # enough VRAM to apply LoRA to more modules without OOM.
        target_mods = (["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"]
                       if cfg.use_4bit else
                       ["q_proj", "v_proj", "k_proj", "out_proj"])

        lora_cfg = LoraConfig(
            r            = cfg.lora_r,        # 64 — was 16
            lora_alpha   = cfg.lora_alpha,    # 128 — was 32
            lora_dropout = cfg.lora_dropout,
            task_type    = TaskType.SEQ_2_SEQ_LM,
            bias         = "none",
            target_modules = target_mods,
        )
        model     = get_peft_model(model, lora_cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        mode_label = f"QLoRA (4-bit {cfg.bnb_4bit_quant_type.upper()})" if cfg.use_4bit else "LoRA (fp16)"
        self._emit(f"✓ {mode_label} applied — trainable params: {trainable:,}  "
                   f"(r={cfg.lora_r}, alpha={cfg.lora_alpha}, modules={target_mods})")

        # ── Language code setup ───────────────────────────────────────────────
        src_code = INDICTRANS2_LANG_CODES.get(src_lang.lower(), "eng_Latn")
        tgt_code = INDICTRANS2_LANG_CODES.get(tgt_lang.lower(), "hin_Deva")
        self._emit(f"  IndicTrans2 lang pair: {src_code} → {tgt_code}")

        # ── Tokenise dataset ──────────────────────────────────────────────────
        self._emit("🔧 Tokenising dataset …")
        hf_dataset = self._build_dataset(records)

        def tokenize(batch):
            # Use _it2_tokenize so language-tag insertion (via IndicProcessor)
            # and SRC/TGT vocab selection are handled correctly.
            # No return_tensors here — datasets.map needs plain Python lists.
            model_inputs = _it2_tokenize(
                tokenizer, batch["source"], src_code, tgt_code,
                is_target=False,
                return_tensors=None, truncation=True,
                max_length=cfg.max_seq_len, padding="max_length",
            )
            # FIX (Bug 6 — SRC/TGT vocab mismatch): labels MUST be encoded
            # with is_target=True so _it2_tokenize (a) runs inside
            # tok.as_target_tokenizer() — selecting the TARGET vocabulary,
            # the same vocab .generate() decodes from — and (b) asks
            # IndicProcessor for the no-tag target-side preprocessing
            # (src_lang=tgt_code identifies the target text's language for
            # normalisation; is_target=True means no "<a> <b>" tag prefix is
            # added, matching AI4Bharat's huggingface_interface/train_lora.py
            # preprocess_fn). Previously this called with is_target left at
            # its default (False) and src/tgt swapped, which encoded labels
            # against the SOURCE vocab — for indic→en this produces label ids
            # that can exceed the small English target vocab, surfacing as
            # "Target ... out of bounds" / "Generator forward failed".
            labels = _it2_tokenize(
                tokenizer, batch["target"], tgt_code, src_code,
                is_target=True,
                return_tensors=None, truncation=True,
                max_length=cfg.max_seq_len, padding="max_length",
            )
            model_inputs["labels"] = labels["input_ids"]
            return model_inputs

        tokenized = hf_dataset.map(
            tokenize, batched=True, remove_columns=["source", "target"])
        tokenized = tokenized.train_test_split(test_size=0.1, seed=42)
        self._emit(
            f"✓ Train: {len(tokenized['train'])}  |  Eval: {len(tokenized['test'])}")

        # ── Training arguments ────────────────────────────────────────────────
        # When QLoRA is active: fp16 is disabled — bitsandbytes runs forward/backward
        # in the compute dtype (float16) internally; enabling fp16 in the trainer
        # on top of that causes gradient scaling conflicts.
        # gradient_checkpointing is already enabled via prepare_model_for_kbit_training;
        # setting it False here avoids double-enabling.
        _using_qlora = cfg.use_4bit and torch.cuda.is_available()
        training_args = Seq2SeqTrainingArguments(
            output_dir                  = cfg.output_dir,
            num_train_epochs            = cfg.num_epochs,
            per_device_train_batch_size = cfg.batch_size,
            per_device_eval_batch_size  = cfg.batch_size,
            gradient_accumulation_steps = cfg.gradient_accumulation_steps,
            gradient_checkpointing      = not _using_qlora,   # handled by prepare_model_for_kbit_training when QLoRA
            learning_rate               = cfg.learning_rate,
            warmup_steps                = cfg.warmup_steps,
            weight_decay                = cfg.weight_decay,
            eval_strategy               = "epoch",
            save_strategy               = "epoch",
            save_total_limit            = cfg.save_total_limit,
            load_best_model_at_end      = True,
            metric_for_best_model       = "eval_loss",
            logging_steps               = 50,
            fp16                        = (device == "cuda" and not _using_qlora),
            predict_with_generate       = True,
            dataloader_num_workers      = 0,
            report_to                   = "none",
        )

        collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer, model=model, padding=True)
        trainer  = Seq2SeqTrainer(
            model          = model,
            args           = training_args,
            train_dataset  = tokenized["train"],
            eval_dataset   = tokenized["test"],
            data_collator  = collator,
        )

        self._emit(" Training started …")
        try:
            train_output = trainer.train()
            train_loss   = round(train_output.training_loss, 4)
            self._emit(f"✓ Training complete — loss: {train_loss}")
        except Exception as e:
            msg = f"Training failed: {e}"
            self._emit(msg)
            return FineTuneResult(
                success=False, message=msg,
                num_samples=len(records), log=self._log)

        # ── Save ──────────────────────────────────────────────────────────────
        try:
            model.save_pretrained(cfg.output_dir)
            tokenizer.save_pretrained(cfg.output_dir)
            self._emit(f"💾 Model saved → {cfg.output_dir}")
        except Exception as e:
            self._emit(f"⚠  Save warning: {e}")

        try:
            FineTuner.write_marker(cfg.output_dir, {
                "base_model":              cfg.base_model,
                "num_samples":             len(records),
                "epochs":                  cfg.num_epochs,
                "train_loss":              round(train_loss, 4),
                "src_lang":                src_lang,
                "tgt_lang":                tgt_lang,
                "lora_r":                  cfg.lora_r,
                "max_seq_len":             cfg.max_seq_len,
                "use_4bit":                cfg.use_4bit,
                "bnb_4bit_quant_type":     cfg.bnb_4bit_quant_type,
                "bnb_4bit_use_double_quant": cfg.bnb_4bit_use_double_quant,
            })
        except Exception as e:
            self._emit(f"⚠  Marker write warning: {e}")

        return FineTuneResult(
            success     = True,
            message     = f"Fine-tuning complete. Model saved to {cfg.output_dir}",
            model_path  = cfg.output_dir,
            epochs_done = cfg.num_epochs,
            train_loss  = train_loss,
            num_samples = len(records),
            log         = self._log,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Document Translation Utilities (unchanged from original)
# ─────────────────────────────────────────────────────────────────────────────

def extract_text_from_file(raw_bytes: bytes, filename: str) -> str:
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".txt":
        for enc in ("utf-8", "utf-16", "latin-1"):
            try: return raw_bytes.decode(enc)
            except UnicodeDecodeError: continue
        raise ValueError("Could not decode .txt file.")
    if ext == ".pdf":
        try:
            import io as _io, pypdf
            reader = pypdf.PdfReader(_io.BytesIO(raw_bytes))
            text   = "\n".join(p.extract_text() or "" for p in reader.pages).strip()
            if not text: raise ValueError("PDF appears scanned — no extractable text.")
            return text
        except ImportError:
            raise ValueError("pypdf not installed. Run: pip install pypdf")
        except Exception as e:
            raise ValueError(f"PDF extraction failed: {e}")
    if ext == ".docx":
        try:
            import io as _io, docx as _docx
            doc  = _docx.Document(_io.BytesIO(raw_bytes))
            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            if not text: raise ValueError("DOCX contains no readable text.")
            return text
        except ImportError:
            raise ValueError("python-docx not installed. Run: pip install python-docx")
        except Exception as e:
            raise ValueError(f"DOCX extraction failed: {e}")
    if ext == ".doc":
        raise ValueError(".doc requires 'antiword'. Please convert to .docx.")
    raise ValueError(f"Unsupported file type '{ext}'. Supported: .txt, .pdf, .doc, .docx")


@dataclass
class DocumentTranslationResult:
    translated_text:   str
    source_lang:       str
    target_lang:       str
    model_used:        str
    filename:          str        = ""
    total_chunks:      int        = 0
    translated_chunks: int        = 0
    failed_chunks:     int        = 0
    warnings:          List[str]  = field(default_factory=list)
    chunk_results:     List[Dict] = field(default_factory=list)


class DocumentTranslator:
    # Base word limit for chunk splitting.
    # Hindi and Urdu produce significantly more subword tokens per word than English
    # (richer morphology → ~2× tokenisation factor). A 300-word Urdu chunk can easily
    # exceed 600 tokens, hitting LLM context limits. We halve the limit for Indic scripts.
    _CHUNK_SIZE_DEFAULT = 300
    _CHUNK_SIZE_INDIC   = 150   # Hindi / Urdu

    def _chunk_size(self, src_lang: str) -> int:
        """Return the appropriate word-based chunk size for this source language."""
        if src_lang.lower() in ("hindi", "urdu", "hi", "ur", "hin", "urd"):
            return self._CHUNK_SIZE_INDIC
        return self._CHUNK_SIZE_DEFAULT

    # Keep CHUNK_SIZE as a property for backwards-compatibility with external reads
    @property
    def CHUNK_SIZE(self) -> int:
        return self._CHUNK_SIZE_DEFAULT

    def __init__(self, pipeline: "TranslationPipeline"):
        self.pipeline = pipeline

    def translate(self, text: str, src_lang: str, tgt_lang: str, model_key: str,
                  filename: str = "", progress_callback=None) -> DocumentTranslationResult:
        # CoT is always FULL — no mode parameter needed
        chunks = self._split(text, src_lang)
        total  = len(chunks)
        translated: List[str] = []; warnings: List[str] = []
        chunk_results: List[Dict] = []; failed = 0
        for i, chunk in enumerate(chunks, 1):
            if not chunk.strip():
                translated.append(""); continue
            try:
                if self.pipeline._built:
                    result    = self.pipeline.translate(chunk, src_lang, tgt_lang, model_key)
                    chunk_out = result.translation
                    chunk_results.append({"chunk": i, "source": chunk[:80] + ("…" if len(chunk) > 80 else ""),
                                          "translation": chunk_out[:80] + ("…" if len(chunk_out) > 80 else ""),
                                          "confidence": result.confidence})
                else:
                    # Pipeline not yet ingested — use FT adapter if available
                    ft_out = self.pipeline._ft.translate(chunk, src_lang, tgt_lang)
                    if ft_out:
                        chunk_out = ft_out
                        chunk_results.append({"chunk": i, "source": chunk[:80], "translation": chunk_out[:80], "confidence": 0.85})
                    else:
                        warnings.append(
                            f"Chunk {i}: pipeline not built and no FT adapter — skipped.")
                        translated.append(f"[No pipeline/adapter for chunk {i}]")
                        failed += 1
                        continue
                translated.append(chunk_out)
            except Exception as e:
                warnings.append(f"Chunk {i} failed: {e}")
                translated.append(f"[Translation error in chunk {i}]")
                failed += 1
            if progress_callback:
                try: progress_callback(i, total)
                except Exception: pass
        return DocumentTranslationResult(
            translated_text="\n".join(t for t in translated if t),
            source_lang=src_lang, target_lang=tgt_lang,
            model_used=LLM_MODELS.get(model_key, model_key),
            filename=filename, total_chunks=total,
            translated_chunks=total - failed, failed_chunks=failed,
            warnings=warnings, chunk_results=chunk_results)

    def _split(self, text: str, src_lang: str = "english") -> List[str]:
        import re as _re
        chunk_limit = self._chunk_size(src_lang)
        paragraphs = [p.strip() for p in _re.split(r'\n\s*\n', text) if p.strip()]
        if not paragraphs: return [text]
        chunks: List[str] = []; current_words: List[str] = []
        for para in paragraphs:
            para_words = para.split()
            if len(para_words) > chunk_limit:
                if current_words:
                    chunks.append(" ".join(current_words)); current_words = []
                sentences = _re.split(r'(?<=[.!?])\s+', para)
                sent_buf: List[str] = []
                for sent in sentences:
                    if sent_buf and (len(" ".join(sent_buf).split()) + len(sent.split())) > chunk_limit:
                        chunks.append(" ".join(sent_buf)); sent_buf = [sent]
                    else:
                        sent_buf.append(sent)
                if sent_buf: chunks.append(" ".join(sent_buf))
            else:
                if current_words and (len(current_words) + len(para_words)) > chunk_limit:
                    chunks.append(" ".join(current_words)); current_words = para_words[:]
                else:
                    if current_words: current_words.append("")
                    current_words.extend(para_words)
        if current_words: chunks.append(" ".join(current_words))
        return [c for c in chunks if c.strip()] or [text]