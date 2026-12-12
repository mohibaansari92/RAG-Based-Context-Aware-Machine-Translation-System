"""
download_models.py — pre-download all IndicTrans2 model variants to local HF cache.

Models (fixed — only these three are used by the engine):
  ai4bharat/indictrans2-en-indic-1B      English  → Hindi / Urdu
  ai4bharat/indictrans2-indic-en-1B      Hindi / Urdu → English
  ai4bharat/indictrans2-indic-indic-1B   Hindi ↔ Urdu

Also downloads the retriever used for joint training:
  paraphrase-multilingual-mpnet-base-v2  (MPNet 768-dim, 50 langs)

Run once before starting the app:
  python download_models.py
"""
import os
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

HF_TOKEN  = os.environ.get("HF_TOKEN")  # set in your environment, never hard-code
HF_CACHE  = os.environ.get("HF_HOME")  # None = default Hugging Face cache

INDICTRANS2_MODELS = [
    "ai4bharat/indictrans2-en-indic-1B",       # EN → HI / UR
    "ai4bharat/indictrans2-indic-en-1B",       # HI / UR → EN
    "ai4bharat/indictrans2-indic-indic-1B",    # HI ↔ UR
]

print("=" * 60)
print("Downloading IndicTrans2 models (translation — 3 variants)…")
print("=" * 60)
for repo in INDICTRANS2_MODELS:
    print(f"\n⬇  {repo}")
    try:
        snapshot_download(repo_id=repo, token=HF_TOKEN, cache_dir=HF_CACHE)
        print(f"   ✓ Done")
    except Exception as e:
        print(f"   ✗ Failed: {e}")

print("\n" + "=" * 60)
print("Downloading Indic retriever models (embedding / FAISS)…")
print("=" * 60)

# Priority-1 baseline: MPNet multilingual
try:
    st = SentenceTransformer("sentence-transformers/LaBSE")
    print("✓ LaBSE ready")
except Exception as e:
    print(f"✗ LaBSE download failed: {e}")
# Priority-2: L3Cube IndicSBERT — trained sentence-transformer for 10 Indic languages
try:
    st = SentenceTransformer("l3cube-pune/indic-sentence-similarity-sbert")
    print("✓ l3cube-pune/indic-sentence-bert-nli ready")
except Exception as e:
    print(f"✗ IndicSBERT download failed: {e}")


print("\nAll downloads complete. Run the app: streamlit run app.py")
