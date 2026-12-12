# RAG-Based Context-Aware Machine Translation

**English · Hindi · Urdu, in all six directions**

A translation system that looks up similar sentences in a parallel corpus and uses them as context, with a translation knowledge graph, hybrid retrieval, IndicTrans2 and Gemini, in a Streamlit app.

▶️ **[Watch the 60-second demo](docs/demo.mp4)**

## Results

### Hindi → Urdu
![Hindi to Urdu translation in the app](docs/hindi-to-urdu.png)

### English → Urdu
![English to Urdu translation in the app](docs/english-to-urdu.png)

## Features

- All six directions between English, Hindi and Urdu
- Knowledge graph built from your own parallel corpus
- Hybrid retrieval: sentence embeddings (FAISS) + BM25, fused with Reciprocal Rank Fusion
- Reasoning module that scores retrieved examples
- LoRA/QLoRA fine-tuning
- Full-document translation

## How it works

```mermaid
flowchart LR
    A[Parallel corpus] --> B[Knowledge graph]
    C[Input sentence] --> D[Query context graph]
    B --> E[Hybrid retrieval]
    D --> E
    E --> F[Reasoning and scoring]
    F --> G[IndicTrans2 and Gemini]
    G --> H[Translation]
```

| Upload a corpus | Explore the word graph |
|---|---|
| ![Corpus upload screen](docs/upload.png) | ![Token co-occurrence graph](docs/word-graph.png) |

## Quick start

Python 3.10 is recommended.

```bash
pip install -r requirements.txt
```

Set your own keys as environment variables:

| Variable | Used for |
|---|---|
| `HF_TOKEN` | IndicTrans2 download (accept the model terms on Hugging Face first) |
| `GEMINI_API_KEY` | Gemini |
| `GROQ_API_KEY` | Groq-hosted reasoning models |

```bash
python download_models.py
streamlit run app.py
```

Then:

1. Choose the source and target languages.
2. Upload a CSV with two aligned columns, or two line-aligned TXT files.
3. Click **Ingest Corpus & Build Graph**.
4. Enter text or upload a document, and translate.

## Fine-tuning

A GPU with at least 8 GB of VRAM is needed. Put the corpus files in the folder named below (see the top of `finetune.py` for file names), then run for example:

```bash
python finetune.py --direction hi_ur --hi_ur_dir Hi-Ur
```

## Project structure

| Path | Contents |
|---|---|
| `app.py` | Streamlit interface |
| `translation_engine.py` | Translation pipeline |
| `kg/` | Knowledge graph |
| `retrieval/` | Chunking, hybrid retrieval, re-ranking |
| `reasoning/` | Query graph and reasoning |
| `training/`, `finetune.py` | Training and fine-tuning |
| `rag_eval_page.py` | Evaluation metrics |

## Data

The ILCI and PIB corpora used in this research are not included. Obtain them from their providers and follow their terms.

## Limitations

- Names that are missing from the corpus can be mistranslated.
- Gender agreement in Hindi and Urdu can be wrong.
- Short, generic sentences may retrieve poor examples.
- Some scores shown in the app are proxy estimates or compare against a retrieved example instead of a human reference. They are not benchmark results.

## Author

**Mohiba Ansari**, M.Sc. Data Science, Banasthali Vidyapith

Supervised by Dr. Nisheeth Joshi, Department of Computer Science
