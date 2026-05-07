#!/usr/bin/env bash
# Train DL methods on VerSe2020 vertebra CT data sequentially.
# Estimated total: ~40 GPU-hours.
#
# Usage:
#   bash scripts/run_verse_dl_training.sh              # all methods
#   bash scripts/run_verse_dl_training.sh voxelmorph   # single method

set -euo pipefail
cd "$(dirname "$0")/.."

METHODS=(voxelmorph deepali_unet cyclemorph transmorph)
DATA="data/verse/verse_images.npy"
LOG_DIR="results/logs"
CKPT_DIR="results/checkpoints"

if [[ $# -ge 1 ]]; then
    METHODS=("$1")
fi

source .venv/bin/activate

for METHOD in "${METHODS[@]}"; do
    CKPT_OUT="$CKPT_DIR/${METHOD}_verse"
    LOG_FILE="$LOG_DIR/train_${METHOD}_verse.log"

    if [[ -f "${CKPT_OUT}/${METHOD}_best.pth" ]]; then
        echo "[verse-train] SKIP  ${METHOD}  (checkpoint exists)"
        continue
    fi

    mkdir -p "$CKPT_OUT"
    echo "[verse-train] START ${METHOD}  → $CKPT_OUT"
    echo "[verse-train]       log: $LOG_FILE"

    python scripts/train.py \
        --method "$METHOD" \
        --data "$DATA" \
        --output "$CKPT_OUT" \
        --seed 42 \
        2>&1 | tee "$LOG_FILE"

    echo "[verse-train] DONE  ${METHOD}"
    echo ""
done

echo "[verse-train] All methods complete."
