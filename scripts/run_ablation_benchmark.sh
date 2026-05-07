#!/usr/bin/env bash
# Run IXI benchmark for all ablation checkpoints.
# Uses symlinks so run_benchmark.py can find checkpoints via --checkpoint-suffix.
#
# Output: results/benchmark_ablation/<method>_n<N>/
# Evaluate: results/benchmark_ablation/<method>_n<N>/metrics.csv

set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

METHODS=(voxelmorph deepali_unet transmorph cyclemorph)
SIZES=(50 100 200)
CKPT_DIR="results/checkpoints"
OUT_BASE="results/benchmark_ablation"

mkdir -p "$OUT_BASE"

# ---- Subset sizes (n=50/100/200) ----
for METHOD in "${METHODS[@]}"; do
    for N in "${SIZES[@]}"; do
        ABL_CKPT="${CKPT_DIR}/ablation/${METHOD}_n${N}"
        SUFFIX="_abl_n${N}"
        LINK="${CKPT_DIR}/${METHOD}${SUFFIX}"
        OUT="${OUT_BASE}/${METHOD}_n${N}"

        if [[ -d "$OUT" && -f "$OUT/$METHOD/${METHOD}_metrics.csv" ]]; then
            echo "[ablation-bench] SKIP ${METHOD} n=${N} (already evaluated)"
            continue
        fi

        echo "[ablation-bench] START ${METHOD} n=${N}"

        # Create symlink so run_benchmark.py can resolve the checkpoint
        ln -sfn "$(realpath "$ABL_CKPT")" "$LINK"

        python scripts/run_benchmark.py \
            --methods "$METHOD" \
            --checkpoint-suffix "$SUFFIX" \
            --output "$OUT" \
            --affine-prealign \
            --labels-dir data/ixi_labels_ants \
            2>&1 | tee "results/logs/ablation_bench_${METHOD}_n${N}.log"

        # Evaluate metrics
        python scripts/evaluate.py \
            --results "$OUT/$METHOD" \
            --output "$OUT/$METHOD/${METHOD}_metrics.csv" \
            --format csv \
            2>&1 | tee -a "results/logs/ablation_bench_${METHOD}_n${N}.log"

        # Remove symlink
        rm -f "$LINK"

        echo "[ablation-bench] DONE  ${METHOD} n=${N}"
        echo ""
    done
done

# ---- n=578: reuse existing full-dataset checkpoints ----
for METHOD in "${METHODS[@]}"; do
    # VoxelMorph has a dedicated ablation n=578 checkpoint; others reuse main checkpoint
    if [[ "$METHOD" == "voxelmorph" ]]; then
        ABL_CKPT="${CKPT_DIR}/ablation/voxelmorph_n578"
        SUFFIX="_abl_n578"
        LINK="${CKPT_DIR}/voxelmorph${SUFFIX}"
        ln -sfn "$(realpath "$ABL_CKPT")" "$LINK"
        EXTRA_SUFFIX="$SUFFIX"
    else
        EXTRA_SUFFIX=""  # use main checkpoint
    fi

    OUT="${OUT_BASE}/${METHOD}_n578"

    if [[ -d "$OUT" && -f "$OUT/$METHOD/${METHOD}_metrics.csv" ]]; then
        echo "[ablation-bench] SKIP ${METHOD} n=578 (already evaluated)"
        [[ -n "$EXTRA_SUFFIX" ]] && rm -f "${CKPT_DIR}/${METHOD}${EXTRA_SUFFIX}"
        continue
    fi

    echo "[ablation-bench] START ${METHOD} n=578 (full dataset checkpoint)"

    python scripts/run_benchmark.py \
        --methods "$METHOD" \
        --checkpoint-suffix "$EXTRA_SUFFIX" \
        --output "$OUT" \
        --affine-prealign \
        --labels-dir data/ixi_labels_ants \
        2>&1 | tee "results/logs/ablation_bench_${METHOD}_n578.log"

    python scripts/evaluate.py \
        --results "$OUT/$METHOD" \
        --output "$OUT/$METHOD/${METHOD}_metrics.csv" \
        --format csv \
        2>&1 | tee -a "results/logs/ablation_bench_${METHOD}_n578.log"

    [[ -n "$EXTRA_SUFFIX" ]] && rm -f "${CKPT_DIR}/${METHOD}${EXTRA_SUFFIX}"

    echo "[ablation-bench] DONE  ${METHOD} n=578"
    echo ""
done

echo "[ablation-bench] All benchmarks complete."
echo "Run scripts/plot_ablation_curves.py to generate learning curves."
