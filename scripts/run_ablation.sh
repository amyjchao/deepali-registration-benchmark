#!/usr/bin/env bash
# Run dataset-size ablation: 4 methods × 4 dataset sizes = 16 training runs.
# All runs are sequential (single GPU). Estimated total: 30–60 GPU-hours.
#
# Usage:
#   bash scripts/run_ablation.sh              # all methods & sizes
#   bash scripts/run_ablation.sh voxelmorph   # single method (all sizes)
#
# Outputs:
#   results/checkpoints/ablation/<method>_n<N>/
#   results/logs/ablation_<method>_n<N>.log

set -euo pipefail
cd "$(dirname "$0")/.."

METHODS=(voxelmorph deepali_unet cyclemorph transmorph)
SIZES=(50 100 200)
# n=578 is skipped — reuse existing checkpoints from results/checkpoints/<method>/

# If a method is given as argument, restrict to that method
if [[ $# -ge 1 ]]; then
    METHODS=("$1")
fi

LOG_DIR="results/logs"
CKPT_DIR="results/checkpoints/ablation"
DATA_DIR="data/ablation"
FULL_DATA="data/ixi_t2_affine.npy"

mkdir -p "$LOG_DIR" "$CKPT_DIR"

# Step 1 — create subset splits if not already present
echo "[ablation] Creating subset splits..."
source .venv/bin/activate
python scripts/make_ablation_splits.py
echo "[ablation] Splits ready."
echo ""

# Step 2 — train
for METHOD in "${METHODS[@]}"; do
    for N in "${SIZES[@]}"; do
        CKPT_OUT="$CKPT_DIR/${METHOD}_n${N}"
        LOG_FILE="$LOG_DIR/ablation_${METHOD}_n${N}.log"

        # Skip if best checkpoint already exists
        if [[ -f "${CKPT_OUT}/${METHOD}_best.pth" ]]; then
            echo "[ablation] SKIP  ${METHOD} n=${N}  (checkpoint exists)"
            continue
        fi

        if [[ "$N" -eq 578 ]]; then
            DATA_PATH="$FULL_DATA"
        else
            DATA_PATH="$DATA_DIR/ixi_n${N}.npy"
        fi

        mkdir -p "$CKPT_OUT"
        echo "[ablation] START ${METHOD} n=${N}  → $CKPT_OUT"
        echo "[ablation]       log: $LOG_FILE"

        python scripts/train.py \
            --method "$METHOD" \
            --data "$DATA_PATH" \
            --output "$CKPT_OUT" \
            --seed 42 \
            2>&1 | tee "$LOG_FILE"

        echo "[ablation] DONE  ${METHOD} n=${N}"
        echo ""
    done
done

echo "[ablation] All runs complete."
