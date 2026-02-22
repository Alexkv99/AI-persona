#!/bin/bash
# AI Persona Pipeline — LoRA Training Launcher
#
# Prerequisites:
#   1. Clone kohya-ss/sd-scripts: git clone https://github.com/kohya-ss/sd-scripts.git
#   2. Set up venv: cd sd-scripts && python -m venv venv && source venv/bin/activate
#   3. Install: pip install -r requirements.txt
#   4. Prepare training data with curate_character.py (images + .txt captions in training_data/)
#
# Usage:
#   chmod +x train_lora.sh
#   ./train_lora.sh
#
# Adjust paths below to match your setup.

set -e

# ── Configuration ──────────────────────────────
KOHYA_DIR="./sd-scripts"
TRAIN_DATA="./training_data/"
OUTPUT_DIR="./ComfyUI/models/lora/my_character/"
BASE_MODEL="./ComfyUI/models/checkpoints/RealVisXL_V5.0.safetensors"
OUTPUT_NAME="ohgirl_character"

RESOLUTION=1024
BATCH_SIZE=1
EPOCHS=20
LR="1e-4"
LR_SCHEDULER="cosine"
WARMUP_STEPS=100
NETWORK_DIM=32
NETWORK_ALPHA=16
REPEATS=10
SAVE_EVERY=5
SEED=42
TRIGGER_WORD="ohgirl"

# ── Derived paths ──────────────────────────────
# Kohya expects: train_data_dir/num_repeats_trigger_word/images
FORMATTED_DATA="${TRAIN_DATA}/${REPEATS}_${TRIGGER_WORD}"

# ── Setup ──────────────────────────────────────
echo "========================================"
echo "  AI Persona — LoRA Training"
echo "========================================"
echo "  Base model:   ${BASE_MODEL}"
echo "  Training data: ${FORMATTED_DATA}"
echo "  Output:        ${OUTPUT_DIR}/${OUTPUT_NAME}"
echo "  Resolution:    ${RESOLUTION}"
echo "  Epochs:        ${EPOCHS}"
echo "  Network dim:   ${NETWORK_DIM}"
echo "  Network alpha: ${NETWORK_ALPHA}"
echo "========================================"

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Create the formatted data directory if it doesn't exist
if [ ! -d "${FORMATTED_DATA}" ]; then
    echo "Creating formatted training directory: ${FORMATTED_DATA}"
    mkdir -p "${FORMATTED_DATA}"
    echo "Please copy your curated images + .txt captions to: ${FORMATTED_DATA}"
    echo "Or run: cp training_data/*.png training_data/*.txt ${FORMATTED_DATA}/"
    exit 1
fi

# ── Training ───────────────────────────────────
cd "${KOHYA_DIR}"
source venv/bin/activate

python sdxl_train_network.py \
    --pretrained_model_name_or_path="${BASE_MODEL}" \
    --train_data_dir="${TRAIN_DATA}" \
    --output_dir="${OUTPUT_DIR}" \
    --output_name="${OUTPUT_NAME}" \
    --resolution="${RESOLUTION}" \
    --train_batch_size="${BATCH_SIZE}" \
    --max_train_epochs="${EPOCHS}" \
    --learning_rate="${LR}" \
    --lr_scheduler="${LR_SCHEDULER}" \
    --lr_warmup_steps="${WARMUP_STEPS}" \
    --optimizer_type="AdamW8bit" \
    --mixed_precision="fp16" \
    --gradient_checkpointing \
    --network_module="networks.lora" \
    --network_dim="${NETWORK_DIM}" \
    --network_alpha="${NETWORK_ALPHA}" \
    --save_every_n_epochs="${SAVE_EVERY}" \
    --save_model_as="safetensors" \
    --enable_bucket \
    --min_bucket_reso=768 \
    --max_bucket_reso=1280 \
    --bucket_reso_steps=64 \
    --shuffle_caption \
    --keep_tokens=1 \
    --seed="${SEED}" \
    --caption_extension=".txt" \
    --max_grad_norm=1.0 \
    --cache_latents \
    --cache_latents_to_disk \
    --sdxl

echo ""
echo "========================================"
echo "  Training complete!"
echo "  Checkpoints saved to: ${OUTPUT_DIR}"
echo "  Test each epoch in ComfyUI by loading the LoRA."
echo "========================================"
