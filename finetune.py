"""
finetune.py — Fine-tune IndicTrans2 on your real corpus, one direction at a time.

Upgraded from NLLB-200-distilled-600M to IndicTrans2 (ai4bharat):
  Hindi↔Urdu             → ai4bharat/indictrans2-indic-indic-1B  (Option A)
  English→Hindi/Urdu     → ai4bharat/indictrans2-en-indic-1B     (Option B)
  Hindi/Urdu→English     → ai4bharat/indictrans2-indic-en-1B

Updated hyperparams:
  lora_r      : 64    (was 16  — higher capacity for Urdu morphology)
  lora_alpha  : 128   (was 32  — always 2× lora_r)
  num_epochs  : 5     (was 12  — more data > more epochs)
  max_seq_len : 256   (was 160 — handles long Urdu compound-verb sentences)
  grad_accum  : 16    (was 8   — effective batch = 32)
  lr          : 1e-4  (was 3e-5 — faster convergence on IndicTrans2)

──────────────────────────────────────────────────────────────────────────────
DATASET FILES  (same corpus files as before)
──────────────────────────────────────────────────────────────────────────────

  En-Hi/
    tr_0001_En.txt  +  tr_0001_Hi_R1.txt    (20 020 pairs)
    tr_0002_En.txt  +  tr_0002_Hi_R1.txt    ( 1 600 pairs)

  en-ur/
    pib_train.en    +  pib_train.ur          (141 246 pairs)

  Hi-Ur/
    Tr_0004_Hi_R1.txt  +  Tr_0004_Ur_R1.txt (~19 978 pairs)

──────────────────────────────────────────────────────────────────────────────
ONE-TIME SETUP (run once before training)
──────────────────────────────────────────────────────────────────────────────

  pip install git+https://github.com/AI4Bharat/IndicTrans2
  pip install urduhack sacrebleu indic-transliteration rank-bm25
  python -c "import urduhack; urduhack.download()"

──────────────────────────────────────────────────────────────────────────────
ALL 6 DIRECTIONS  (same commands as before — model is auto-selected per pair)
──────────────────────────────────────────────────────────────────────────────

  Forward:
    python finetune.py --direction en_hi --en_hi_dir En-Hi
    python finetune.py --direction en_ur --en_ur_dir en-ur
    python finetune.py --direction hi_ur --hi_ur_dir Hi-Ur

  Reverse (same corpus folder, src/tgt swapped):
    python finetune.py --direction hi_en --en_hi_dir En-Hi
    python finetune.py --direction ur_en --en_ur_dir en-ur
    python finetune.py --direction ur_hi --hi_ur_dir Hi-Ur

  Quick test (500 pairs):
    python finetune.py --direction hi_ur --hi_ur_dir Hi-Ur --max_rows 500

  Force retrain even if adapter exists:
    python finetune.py --direction en_ur --en_ur_dir en-ur --force

──────────────────────────────────────────────────────────────────────────────
OUTPUT FOLDERS  (unchanged — app.py reads these automatically)
──────────────────────────────────────────────────────────────────────────────

  ft_model_en_hi/   English  → Hindi
  ft_model_en_ur/   English  → Urdu
  ft_model_hi_ur/   Hindi    → Urdu
  ft_model_hi_en/   Hindi    → English
  ft_model_ur_en/   Urdu     → English
  ft_model_ur_hi/   Urdu     → Hindi
"""

import os, sys, json, logging, argparse, pathlib
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

from translation_engine import (
    FineTuner, FineTuneConfig,
    INDICTRANS2_MODEL_FOR_PAIR,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger("finetune")

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="Fine-tune IndicTrans2 on your corpus — one language direction at a time.",
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
parser.add_argument(
    "--direction", required=True,
    choices=["en_hi", "en_ur", "hi_ur", "hi_en", "ur_en", "ur_hi"],
    help="Language direction: en_hi | en_ur | hi_ur | hi_en | ur_en | ur_hi",
)
parser.add_argument(
    "--en_hi_dir", default=None, metavar="DIR",
    help="Path to En-Hi folder (en_hi and hi_en directions)",
)
parser.add_argument(
    "--en_ur_dir", default=None, metavar="DIR",
    help="Path to en-ur folder (en_ur and ur_en directions)",
)
parser.add_argument(
    "--hi_ur_dir", default=None, metavar="DIR",
    help="Path to Hi-Ur folder (hi_ur and ur_hi directions)",
)
parser.add_argument(
    "--max_rows", type=int, default=None, metavar="N",
    help="Max sentence pairs to load (default: all)",
)
# Updated defaults to match new IndicTrans2 best-practice values
parser.add_argument(
    "--epochs", type=int, default=5,
    help="Training epochs (default: 5 — updated from 12; more data > more epochs)",
)
parser.add_argument(
    "--batch", type=int, default=2,
    help="Per-device batch size (default: 2)",
)
parser.add_argument(
    "--grad_accum", type=int, default=16,
    help="Gradient accumulation steps (default: 16 → effective batch=32; updated from 8)",
)
parser.add_argument(
    "--lr", type=float, default=1e-4,
    help="Learning rate (default: 1e-4 — updated from 3e-5 for IndicTrans2 convergence)",
)
parser.add_argument(
    "--lora_r", type=int, default=64,
    help="LoRA rank (default: 64 — updated from 16; higher capacity for Urdu morphology)",
)
parser.add_argument(
    "--max_seq_len", type=int, default=256,
    help="Max sequence length (default: 256 — updated from 160 for long Urdu sentences)",
)
parser.add_argument(
    "--force", action="store_true",
    help="Retrain even if an adapter already exists for this direction.",
)
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
# Direction config — all 6 directions
# ─────────────────────────────────────────────────────────────────────────────
DIRECTION_CFG = {
    # ── Forward ──────────────────────────────────────────────────────────────
    "en_hi": {
        "source_language": "english",
        "target_language": "hindi",
        "output_dir":      "ft_model_en_hi",
        "corpus_dir_arg":  args.en_hi_dir,
        "corpus_dir_flag": "--en_hi_dir",
        "corpus_loader":   "en_hi",
    },
    "en_ur": {
        "source_language": "english",
        "target_language": "urdu",
        "output_dir":      "ft_model_en_ur",
        "corpus_dir_arg":  args.en_ur_dir,
        "corpus_dir_flag": "--en_ur_dir",
        "corpus_loader":   "en_ur",
    },
    "hi_ur": {
        "source_language": "hindi",
        "target_language": "urdu",
        "output_dir":      "ft_model_hi_ur",
        "corpus_dir_arg":  args.hi_ur_dir,
        "corpus_dir_flag": "--hi_ur_dir",
        "corpus_loader":   "hi_ur",
    },
    # ── Reverse ──────────────────────────────────────────────────────────────
    "hi_en": {
        "source_language": "hindi",
        "target_language": "english",
        "output_dir":      "ft_model_hi_en",
        "corpus_dir_arg":  args.en_hi_dir,
        "corpus_dir_flag": "--en_hi_dir",
        "corpus_loader":   "hi_en",
    },
    "ur_en": {
        "source_language": "urdu",
        "target_language": "english",
        "output_dir":      "ft_model_ur_en",
        "corpus_dir_arg":  args.en_ur_dir,
        "corpus_dir_flag": "--en_ur_dir",
        "corpus_loader":   "ur_en",
    },
    "ur_hi": {
        "source_language": "urdu",
        "target_language": "hindi",
        "output_dir":      "ft_model_ur_hi",
        "corpus_dir_arg":  args.hi_ur_dir,
        "corpus_dir_flag": "--hi_ur_dir",
        "corpus_loader":   "ur_hi",
    },
}

dcfg       = DIRECTION_CFG[args.direction]
src_lang   = dcfg["source_language"]
tgt_lang   = dcfg["target_language"]
output_dir = pathlib.Path(os.path.abspath(dcfg["output_dir"]))
corpus_dir = dcfg["corpus_dir_arg"]

# Validate corpus dir
if not corpus_dir:
    log.error("You must pass %s when using --direction %s",
              dcfg["corpus_dir_flag"], args.direction)
    sys.exit(1)

corpus_path = pathlib.Path(corpus_dir)
if not corpus_path.exists():
    log.error("Corpus directory not found: %s", corpus_path.resolve())
    sys.exit(1)

# Guard: skip if already trained
if not args.force and FineTuner.is_already_finetuned(str(output_dir)):
    log.info("=" * 60)
    log.info("Adapter already exists at: %s", output_dir)
    log.info("Skipping. Use --force to retrain.")
    log.info("Run the app:  streamlit run app.py")
    log.info("=" * 60)
    sys.exit(0)

# ─────────────────────────────────────────────────────────────────────────────
# Corpus readers  (unchanged — same file formats as before)
# ─────────────────────────────────────────────────────────────────────────────

def read_lines(path: pathlib.Path) -> list:
    text  = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines


def build_records(src_lines, tgt_lines, src_lang, tgt_lang,
                  label, max_rows=None) -> list:
    n    = min(len(src_lines), len(tgt_lines))
    diff = abs(len(src_lines) - len(tgt_lines))
    if diff > 0:
        log.warning("[%s] Line-count mismatch by %d — truncating to %d pairs",
                    label, diff, n)
    if max_rows:
        n = min(n, max_rows)

    records, skipped = [], 0
    for i in range(n):
        src, tgt = src_lines[i], tgt_lines[i]
        if len(src) < 3 or len(tgt) < 3:
            skipped += 1
            continue
        records.append({
            "instruction":     f"Translate from {src_lang} to {tgt_lang}",
            "input":           src,
            "output":          tgt,
            "source_language": src_lang,
            "target_language": tgt_lang,
        })

    log.info("[%s]  %d pairs loaded  (%d skipped)  [%s → %s]",
             label, len(records), skipped, src_lang, tgt_lang)
    return records


# ── Forward loaders ───────────────────────────────────────────────────────────

def load_en_hi(d: pathlib.Path, max_rows) -> list:
    en_files = sorted(d.glob("tr_*_En.txt")) + sorted(d.glob("Tr_*_En.txt"))
    if not en_files:
        log.error("[EN-HI] No 'tr_*_En.txt' files found in %s", d); sys.exit(1)
    log.info("[EN-HI] Found %d document pair(s) in %s", len(en_files), d)
    all_records = []
    for en_file in en_files:
        doc_id  = en_file.stem.replace("_En", "")
        hi_file = d / f"{doc_id}_Hi_R1.txt"
        if not hi_file.exists():
            log.warning("  Skipping %s — no matching Hindi file (%s)",
                        en_file.name, hi_file.name)
            continue
        en_lines = read_lines(en_file)
        hi_lines = read_lines(hi_file)
        log.info("  %s : %d EN / %d HI lines", doc_id, len(en_lines), len(hi_lines))
        recs = build_records(en_lines, hi_lines, "english", "hindi",
                             f"EN-HI/{doc_id}", max_rows)
        all_records.extend(recs)
        if max_rows and len(all_records) >= max_rows:
            all_records = all_records[:max_rows]; break
    log.info("[EN-HI] Total pairs: %d", len(all_records))
    return all_records


def load_en_ur(d: pathlib.Path, max_rows) -> list:
    en_file = d / "pib_train.en"
    ur_file = d / "pib_train.ur"
    for f in (en_file, ur_file):
        if not f.exists():
            log.error("[EN-UR] File not found: %s", f); sys.exit(1)
    log.info("[EN-UR] Reading from %s ...", d)
    en_lines = read_lines(en_file)
    ur_lines = read_lines(ur_file)
    log.info("  English: %d lines  |  Urdu: %d lines", len(en_lines), len(ur_lines))
    return build_records(en_lines, ur_lines, "english", "urdu", "EN-UR", max_rows)


def load_hi_ur(d: pathlib.Path, max_rows) -> list:
    hi_files = sorted(d.glob("Tr_*_Hi_R1.txt")) + sorted(d.glob("tr_*_Hi_R1.txt"))
    if not hi_files:
        log.error("[HI-UR] No 'Tr_*_Hi_R1.txt' files found in %s", d); sys.exit(1)
    log.info("[HI-UR] Found %d document pair(s) in %s", len(hi_files), d)
    all_records = []
    for hi_file in hi_files:
        ur_file = pathlib.Path(str(hi_file).replace("_Hi_R1.txt", "_Ur_R1.txt"))
        if not ur_file.exists():
            log.warning("  Skipping %s — no matching Urdu file (%s)",
                        hi_file.name, ur_file.name)
            continue
        doc_id   = hi_file.stem.replace("_Hi_R1", "")
        hi_lines = read_lines(hi_file)
        ur_lines = read_lines(ur_file)
        log.info("  %s : %d HI / %d UR lines", doc_id, len(hi_lines), len(ur_lines))
        recs = build_records(hi_lines, ur_lines, "hindi", "urdu",
                             f"HI-UR/{doc_id}", max_rows)
        all_records.extend(recs)
        if max_rows and len(all_records) >= max_rows:
            all_records = all_records[:max_rows]; break
    log.info("[HI-UR] Total pairs: %d", len(all_records))
    return all_records


# ── Reverse loaders ───────────────────────────────────────────────────────────

def load_hi_en(d: pathlib.Path, max_rows) -> list:
    en_files = sorted(d.glob("tr_*_En.txt")) + sorted(d.glob("Tr_*_En.txt"))
    if not en_files:
        log.error("[HI-EN] No 'tr_*_En.txt' files found in %s", d); sys.exit(1)
    all_records = []
    for en_file in en_files:
        doc_id  = en_file.stem.replace("_En", "")
        hi_file = d / f"{doc_id}_Hi_R1.txt"
        if not hi_file.exists(): continue
        en_lines = read_lines(en_file)
        hi_lines = read_lines(hi_file)
        recs = build_records(hi_lines, en_lines, "hindi", "english",
                             f"HI-EN/{doc_id}", max_rows)
        all_records.extend(recs)
        if max_rows and len(all_records) >= max_rows:
            all_records = all_records[:max_rows]; break
    log.info("[HI-EN] Total pairs: %d", len(all_records))
    return all_records


def load_ur_en(d: pathlib.Path, max_rows) -> list:
    en_file = d / "pib_train.en"
    ur_file = d / "pib_train.ur"
    for f in (en_file, ur_file):
        if not f.exists():
            log.error("[UR-EN] File not found: %s", f); sys.exit(1)
    en_lines = read_lines(en_file)
    ur_lines = read_lines(ur_file)
    return build_records(ur_lines, en_lines, "urdu", "english", "UR-EN", max_rows)


def load_ur_hi(d: pathlib.Path, max_rows) -> list:
    hi_files = sorted(d.glob("Tr_*_Hi_R1.txt")) + sorted(d.glob("tr_*_Hi_R1.txt"))
    if not hi_files:
        log.error("[UR-HI] No 'Tr_*_Hi_R1.txt' files found in %s", d); sys.exit(1)
    all_records = []
    for hi_file in hi_files:
        ur_file = pathlib.Path(str(hi_file).replace("_Hi_R1.txt", "_Ur_R1.txt"))
        if not ur_file.exists(): continue
        doc_id   = hi_file.stem.replace("_Hi_R1", "")
        hi_lines = read_lines(hi_file)
        ur_lines = read_lines(ur_file)
        recs = build_records(ur_lines, hi_lines, "urdu", "hindi",
                             f"UR-HI/{doc_id}", max_rows)
        all_records.extend(recs)
        if max_rows and len(all_records) >= max_rows:
            all_records = all_records[:max_rows]; break
    log.info("[UR-HI] Total pairs: %d", len(all_records))
    return all_records


LOADERS = {
    "en_hi": load_en_hi, "en_ur": load_en_ur, "hi_ur": load_hi_ur,
    "hi_en": load_hi_en, "ur_en": load_ur_en, "ur_hi": load_ur_hi,
}

# ─────────────────────────────────────────────────────────────────────────────
# Auto-select best IndicTrans2 model for this language pair
# ─────────────────────────────────────────────────────────────────────────────
pair_key    = f"{src_lang}_{tgt_lang}"
auto_model  = INDICTRANS2_MODEL_FOR_PAIR.get(
    pair_key, "ai4bharat/indictrans2-indic-indic-1B")

log.info("=" * 60)
log.info("Direction  : %s → %s", src_lang.upper(), tgt_lang.upper())
log.info("Base model : %s", auto_model)
log.info("  (auto-selected for this language pair)")
if "indic-indic" in auto_model:
    log.info("  → Option A: best for Hindi↔Urdu (same language family)")
elif "en-indic" in auto_model:
    log.info("  → Option B: best for English→Hindi/Urdu")
elif "indic-en" in auto_model:
    log.info("  → Option C: best for Hindi/Urdu→English")
log.info("Corpus dir : %s", corpus_path.resolve())
log.info("Max rows   : %s", str(args.max_rows) if args.max_rows else "all")
log.info("Output dir : %s", output_dir)
log.info("=" * 60)

records = LOADERS[dcfg["corpus_loader"]](corpus_path, args.max_rows)

if not records:
    log.error("No training pairs loaded — aborting.")
    sys.exit(1)

log.info("=" * 60)
log.info("Total training pairs : %d", len(records))
log.info("Estimated steps      : %d  (pairs / batch × epochs)",
         (len(records) // args.batch + 1) * args.epochs)
log.info("=" * 60)

# ─────────────────────────────────────────────────────────────────────────────
# Fine-tune config — IndicTrans2 with updated hyperparams
#
# Changes from old NLLB config:
#   base_model  : IndicTrans2 (auto-selected per pair) instead of NLLB-600M
#   lora_r      : 64    (was 16  — higher capacity for Urdu morphology)
#   lora_alpha  : 128   (was 32  — always 2× lora_r)
#   num_epochs  : 5     (was 12  — more data > more epochs)
#   max_seq_len : 256   (was 160 — handles long Urdu compound-verb sentences)
#   grad_accum  : 16    (was 8   — effective batch = batch × 16 = 32)
#   lr          : 1e-4  (was 3e-5 — faster convergence on IndicTrans2)
# ─────────────────────────────────────────────────────────────────────────────
cfg = FineTuneConfig(
    base_model                  = auto_model,
    auto_select_model           = False,      # already resolved above
    output_dir                  = str(output_dir),
    num_epochs                  = args.epochs,         # default 5
    batch_size                  = args.batch,          # default 2
    gradient_accumulation_steps = args.grad_accum,     # default 16
    learning_rate               = args.lr,             # default 1e-4
    warmup_steps                = 200,
    weight_decay                = 0.01,
    max_seq_len                 = args.max_seq_len,    # default 256
    lora_r                      = args.lora_r,         # default 64
    lora_alpha                  = args.lora_r * 2,     # always 2× lora_r = 128
    lora_dropout                = 0.05,
    use_4bit                    = False,
    save_total_limit            = 2,
)

log.info("Config:")
log.info("  Base model  : %s", cfg.base_model)
log.info("  Epochs      : %d", cfg.num_epochs)
log.info("  Batch size  : %d  (effective: %d via grad_accum=%d)",
         cfg.batch_size, cfg.batch_size * args.grad_accum, args.grad_accum)
log.info("  LR          : %g", cfg.learning_rate)
log.info("  Max seq len : %d", cfg.max_seq_len)
log.info("  LoRA rank   : %d  alpha=%d", cfg.lora_r, cfg.lora_alpha)
log.info("=" * 60)

# ─────────────────────────────────────────────────────────────────────────────
# Validate + run
# ─────────────────────────────────────────────────────────────────────────────
tuner    = FineTuner(cfg)
json_str = json.dumps(records, ensure_ascii=False, indent=2)

ok, val_msg, _ = tuner.validate_corpus(json_str)
log.info("Validation: %s", val_msg)
if not ok:
    log.error("Corpus validation failed — aborting.")
    sys.exit(1)

log.info("Starting fine-tune  (%d pairs, %d epochs, batch %d × accum %d = effective %d) ...",
         len(records), args.epochs, args.batch, args.grad_accum,
         args.batch * args.grad_accum)
log.info("Checkpoints saved every epoch — safe to interrupt and resume.")

# Pass src_lang and tgt_lang so run() can apply correct IndicTrans2 tokenisation
result = tuner.run(json_str, src_lang=src_lang, tgt_lang=tgt_lang)

print()
for line in result.log:
    print(line)
print()

if result.success:
    log.info("=" * 60)
    log.info("Done!  Adapter saved → %s", result.model_path)
    log.info("Epochs : %d  |  Loss : %.4f  |  Samples : %d",
             result.epochs_done, result.train_loss, result.num_samples)
    log.info("=" * 60)

    all_directions = {
        "en_hi": ("ft_model_en_hi", "English  → Hindi",  "--en_hi_dir En-Hi"),
        "en_ur": ("ft_model_en_ur", "English  → Urdu",   "--en_ur_dir en-ur"),
        "hi_ur": ("ft_model_hi_ur", "Hindi    → Urdu",   "--hi_ur_dir Hi-Ur"),
        "hi_en": ("ft_model_hi_en", "Hindi    → English","--en_hi_dir En-Hi"),
        "ur_en": ("ft_model_ur_en", "Urdu     → English","--en_ur_dir en-ur"),
        "ur_hi": ("ft_model_ur_hi", "Urdu     → Hindi",  "--hi_ur_dir Hi-Ur"),
    }
    still_needed = [
        (d, label, flag)
        for d, (d_dir, label, flag) in all_directions.items()
        if d != args.direction and not FineTuner.is_already_finetuned(
            os.path.abspath(d_dir))
    ]
    if still_needed:
        log.info("Remaining directions to fine-tune:")
        for d, label, flag in still_needed:
            log.info("  %-22s  python finetune.py --direction %s %s",
                     label, d, flag)
    else:
        log.info("All 6 directions complete!  Run:  streamlit run app.py")
    sys.exit(0)

else:
    log.error("Fine-tuning failed: %s", result.message)
    sys.exit(1)
