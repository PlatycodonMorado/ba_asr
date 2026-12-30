#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Public example pipeline.
#
# This script runs a small demo with example terms/templates.
# It does not use real VC recordings, private logs, generated
# full datasets, or trained adapter weights.
#
# Requirements:
#   - Irodori-TTS is installed separately.
#   - Set IRODORI_TTS_DIR if it is not located at ./Irodori-TTS.
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

IRODORI_TTS_DIR="${IRODORI_TTS_DIR:-$SCRIPT_DIR/Irodori-TTS}"

MIN_COUNT="${MIN_COUNT:-1}"
LIMIT="${LIMIT:-30}"
SYNTH_LIMIT="${SYNTH_LIMIT:-30}"
CFG_TEXT="${CFG_TEXT:-4.0}"
CFG_CAPTION="${CFG_CAPTION:-4.0}"
SEED="${SEED:-42}"

TEMPLATES="${TEMPLATES:-examples/prompts/example_templates.yaml}"
TERMS="${TERMS:-examples/terms/example_terms.json}"
EMOJIS="${EMOJIS:-examples/prompts/example_emoji_styles.json}"
VOICES="${VOICES:-examples/prompts/example_voice_styles.json}"
EMOTION_STYLES="${EMOTION_STYLES:-examples/prompts/example_emotion_styles.json}"

WORK_DIR="${WORK_DIR:-work/example}"
INTERMEDIATE_DIR="$WORK_DIR/intermediate"
TTS_DATASET_DIR="$WORK_DIR/tts_dataset"
ASR_MANIFEST_DIR="$WORK_DIR/asr_manifest"

SENTENCES_JSONL="$INTERMEDIATE_DIR/sentences.jsonl"
SENTENCES_KANA_JSONL="$INTERMEDIATE_DIR/sentences_with_kana.jsonl"
TERM_PLOT="$INTERMEDIATE_DIR/term_frequency.png"

mkdir -p "$INTERMEDIATE_DIR" "$TTS_DATASET_DIR" "$ASR_MANIFEST_DIR"

echo "=== Example run ==="
echo "MIN_COUNT=$MIN_COUNT"
echo "LIMIT=$LIMIT"
echo "SYNTH_LIMIT=$SYNTH_LIMIT"
echo "WORK_DIR=$WORK_DIR"
echo ""

echo "=== [1/4] generate example sentences ==="
python3 scripts/generate_sentences_lp_v3.py \
  --templates "$TEMPLATES" \
  --terms "$TERMS" \
  --emojis "$EMOJIS" \
  --output "$SENTENCES_JSONL" \
  --plot "$TERM_PLOT" \
  --min-count "$MIN_COUNT" \
  --limit "$LIMIT" \
  --seed "$SEED"

echo "=== [2/4] normalize reading ==="
python3 scripts/normalize_reading_v2.py \
  --input "$SENTENCES_JSONL" \
  --output "$SENTENCES_KANA_JSONL" \
  --terms "$TERMS"

echo "=== sample output ==="
head -3 "$SENTENCES_KANA_JSONL" || true
echo ""

echo "=== [3/4] synthesize speech ==="
if [ ! -d "$IRODORI_TTS_DIR" ]; then
  echo "Skip synthesis: Irodori-TTS directory not found: $IRODORI_TTS_DIR"
  echo "Set IRODORI_TTS_DIR=/path/to/Irodori-TTS to enable synthesis."
  exit 0
fi

project_path() {
  case "$1" in
    /*|[A-Za-z]:[/\\]*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$SCRIPT_DIR" "$1" ;;
  esac
}

(
  cd "$IRODORI_TTS_DIR"
  uv run python "$SCRIPT_DIR/scripts/synthesize_v3.py" \
    --input "$(project_path "$SENTENCES_KANA_JSONL")" \
    --voices "$(project_path "$VOICES")" \
    --emotion-styles "$(project_path "$EMOTION_STYLES")" \
    --output-dir "$(project_path "$TTS_DATASET_DIR")" \
    --resume \
    --limit "$SYNTH_LIMIT" \
    --cfg-scale-text "$CFG_TEXT" \
    --cfg-scale-caption "$CFG_CAPTION" \
    --seed-base "$SEED"
)

echo "=== [4/4] build deduplicated 16kHz Colab bundle ==="
python3 scripts/prepare_colab_bundle.py \
  --dataset-root "$TTS_DATASET_DIR" \
  --audio-format flac \
  --output "$WORK_DIR/example_bundle.tar" \
  --seed "$SEED"

echo ""
echo "=== done ==="
echo "sentences : $SENTENCES_JSONL"
echo "normalized: $SENTENCES_KANA_JSONL"
echo "tts data  : $TTS_DATASET_DIR"
echo "bundle    : $WORK_DIR/example_bundle.tar"
