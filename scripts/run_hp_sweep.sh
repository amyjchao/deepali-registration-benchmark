#!/usr/bin/env bash
# Stage 5b — Hyperparameter sensitivity sweep.
#
# Phase A: Generate sweep YAML configs under configs/sweep/.
# Phase B: (Optional) Train VoxelMorph for each non-baseline λ / LR value
#          (100 epochs, n=50). Skip this phase if sweeping classical methods only.
# Phase C: Benchmark all sweep configs (50 pairs, ANTs affine + deformable).
# phase_c_classical: Benchmark FFD and SVF conditions only (no training needed).
# Phase D: Evaluate metrics (DSC, Jac) and write per-condition metrics CSVs.
#
# Recommended usage (classical sweep only — no training required):
#   bash scripts/run_hp_sweep.sh phase_a
#   bash scripts/run_hp_sweep.sh phase_c_classical
#   bash scripts/run_hp_sweep.sh phase_d
#   python scripts/plot_hp_sensitivity.py
#
# Full usage (includes VoxelMorph λ / LR sweep, ~90 h GPU):
#   bash scripts/run_hp_sweep.sh          # runs all phases A–D sequentially
#   bash scripts/run_hp_sweep.sh phase_b  # training only
#   bash scripts/run_hp_sweep.sh phase_c  # all benchmarks (classical + VoxelMorph)
#   bash scripts/run_hp_sweep.sh phase_d  # evaluate only

set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

PHASE="${1:-all}"

LOG_DIR="results/logs"
SWEEP_CKPT="results/checkpoints/sweep"
SWEEP_BENCH="results/hp_sweep"
DATA_N50="data/ablation/ixi_n50.npy"
NIFTI_DIR="data/ixi_t2_nifti"
LABELS_DIR="data/ixi_labels_ants"
PAIRS=50

mkdir -p "$LOG_DIR" "$SWEEP_CKPT" "$SWEEP_BENCH"

# ─── Phase A: generate sweep configs ────────────────────────────────────────
if [[ "$PHASE" == "all" || "$PHASE" == "phase_a" ]]; then
    echo "[sweep] Phase A: generating sweep configs..."
    python scripts/make_sweep_configs.py
    echo "[sweep] Configs ready."
    echo ""
fi

# ─── Phase B: VoxelMorph training (optional) ─────────────────────────────────
# Non-baseline λ values (baseline 0.01 reuses existing results/checkpoints/voxelmorph/)
VM_LAMBDA_TAGS=(lambda_0.0001 lambda_0.001 lambda_0.1)
# Non-baseline LR values (baseline 1e-4 reuses existing checkpoint)
VM_LR_TAGS=(lr_1e-5 lr_5e-5 lr_5e-4)
VM_TRAIN_TAGS=("${VM_LAMBDA_TAGS[@]}" "${VM_LR_TAGS[@]}")

if [[ "$PHASE" == "all" || "$PHASE" == "phase_b" ]]; then
    echo "[sweep] Phase B: VoxelMorph training runs (100 epochs, n=50)..."
    for TAG in "${VM_TRAIN_TAGS[@]}"; do
        CKPT_OUT="$SWEEP_CKPT/voxelmorph_$TAG"
        LOG_FILE="$LOG_DIR/sweep_voxelmorph_${TAG}.log"

        if [[ -f "${CKPT_OUT}/voxelmorph_best.pth" ]]; then
            echo "[sweep] SKIP  voxelmorph $TAG  (checkpoint exists)"
            continue
        fi

        mkdir -p "$CKPT_OUT"
        echo "[sweep] START voxelmorph $TAG  → $CKPT_OUT"
        python scripts/train.py \
            --method voxelmorph \
            --data "$DATA_N50" \
            --config "configs/sweep/voxelmorph_${TAG}.yaml" \
            --output "$CKPT_OUT" \
            --seed 42 \
            2>&1 | tee "$LOG_FILE"
        echo "[sweep] DONE  voxelmorph $TAG"
        echo ""
    done
    echo "[sweep] Phase B complete."
    echo ""
fi

# ─── Shared: FFD + SVF benchmark loops ───────────────────────────────────────
_bench_classical() {
    # ── FFD λ sweep ────────────────────────────────────────────────────────
    for LAM in 0.0001 0.001 0.01 0.1; do
        TAG="ffd_lambda_${LAM}"
        OUT="$SWEEP_BENCH/$TAG"
        LOG_FILE="$LOG_DIR/sweep_bench_${TAG}.log"
        [[ -d "$OUT/ffd" ]] && echo "[sweep] SKIP bench $TAG" && continue

        echo "[sweep] BENCH $TAG"
        python scripts/run_benchmark.py \
            --methods ffd \
            --pairs $PAIRS \
            --affine-prealign \
            --nifti-dir "$NIFTI_DIR" \
            --labels-dir "$LABELS_DIR" \
            --output "$OUT" \
            --config-dir "configs/sweep/$TAG" \
            --seed 42 \
            2>&1 | tee "$LOG_FILE"
    done

    # ── FFD spacing sweep ──────────────────────────────────────────────────
    for SP in 4 8 16 32; do
        TAG="ffd_spacing_${SP}"
        OUT="$SWEEP_BENCH/$TAG"
        LOG_FILE="$LOG_DIR/sweep_bench_${TAG}.log"
        [[ -d "$OUT/ffd" ]] && echo "[sweep] SKIP bench $TAG" && continue

        echo "[sweep] BENCH $TAG"
        python scripts/run_benchmark.py \
            --methods ffd \
            --pairs $PAIRS \
            --affine-prealign \
            --nifti-dir "$NIFTI_DIR" \
            --labels-dir "$LABELS_DIR" \
            --output "$OUT" \
            --config-dir "configs/sweep/$TAG" \
            --seed 42 \
            2>&1 | tee "$LOG_FILE"
    done

    # ── SVF λ sweep ────────────────────────────────────────────────────────
    for LAM in 0.0001 0.001 0.01 0.1; do
        TAG="svf_lambda_${LAM}"
        OUT="$SWEEP_BENCH/$TAG"
        LOG_FILE="$LOG_DIR/sweep_bench_${TAG}.log"
        [[ -d "$OUT/svf" ]] && echo "[sweep] SKIP bench $TAG" && continue

        echo "[sweep] BENCH $TAG"
        python scripts/run_benchmark.py \
            --methods svf \
            --pairs $PAIRS \
            --affine-prealign \
            --nifti-dir "$NIFTI_DIR" \
            --labels-dir "$LABELS_DIR" \
            --output "$OUT" \
            --config-dir "configs/sweep/$TAG" \
            --seed 42 \
            2>&1 | tee "$LOG_FILE"
    done
}

# ─── Phase C (classical only) ────────────────────────────────────────────────
if [[ "$PHASE" == "phase_c_classical" ]]; then
    echo "[sweep] Phase C (classical): benchmarking FFD and SVF sweep conditions..."
    _bench_classical
    echo "[sweep] Phase C (classical) complete."
    echo ""
fi

# ─── Phase C (all) ───────────────────────────────────────────────────────────
if [[ "$PHASE" == "all" || "$PHASE" == "phase_c" ]]; then
    echo "[sweep] Phase C: benchmarking all sweep conditions..."

    # ── VoxelMorph λ sweep: non-baseline checkpoints ──────────────────────
    for TAG in "${VM_LAMBDA_TAGS[@]}"; do
        OUT="$SWEEP_BENCH/voxelmorph_$TAG"
        LOG_FILE="$LOG_DIR/sweep_bench_voxelmorph_${TAG}.log"
        [[ -d "$OUT/voxelmorph" ]] && echo "[sweep] SKIP bench voxelmorph $TAG" && continue

        # Symlink so run_benchmark.py can find it via --checkpoint-suffix
        SYMLINK="results/checkpoints/voxelmorph_sweep_$TAG"
        ln -sfn "$(pwd)/$SWEEP_CKPT/voxelmorph_$TAG" "$SYMLINK"

        echo "[sweep] BENCH voxelmorph $TAG"
        python scripts/run_benchmark.py \
            --methods voxelmorph \
            --pairs $PAIRS \
            --affine-prealign \
            --nifti-dir "$NIFTI_DIR" \
            --labels-dir "$LABELS_DIR" \
            --output "$OUT" \
            --checkpoint-suffix "_sweep_$TAG" \
            --seed 42 \
            2>&1 | tee "$LOG_FILE"
    done

    # ── VoxelMorph λ baseline (0.01) — reuse existing checkpoint ──────────
    TAG="lambda_0.01"
    OUT="$SWEEP_BENCH/voxelmorph_$TAG"
    LOG_FILE="$LOG_DIR/sweep_bench_voxelmorph_${TAG}.log"
    if [[ ! -d "$OUT/voxelmorph" ]]; then
        echo "[sweep] BENCH voxelmorph $TAG (baseline checkpoint)"
        python scripts/run_benchmark.py \
            --methods voxelmorph \
            --pairs $PAIRS \
            --affine-prealign \
            --nifti-dir "$NIFTI_DIR" \
            --labels-dir "$LABELS_DIR" \
            --output "$OUT" \
            --seed 42 \
            2>&1 | tee "$LOG_FILE"
    else
        echo "[sweep] SKIP bench voxelmorph $TAG"
    fi

    # ── VoxelMorph LR sweep: non-baseline checkpoints ─────────────────────
    for TAG in "${VM_LR_TAGS[@]}"; do
        OUT="$SWEEP_BENCH/voxelmorph_$TAG"
        LOG_FILE="$LOG_DIR/sweep_bench_voxelmorph_${TAG}.log"
        [[ -d "$OUT/voxelmorph" ]] && echo "[sweep] SKIP bench voxelmorph $TAG" && continue

        SYMLINK="results/checkpoints/voxelmorph_sweep_$TAG"
        ln -sfn "$(pwd)/$SWEEP_CKPT/voxelmorph_$TAG" "$SYMLINK"

        echo "[sweep] BENCH voxelmorph $TAG"
        python scripts/run_benchmark.py \
            --methods voxelmorph \
            --pairs $PAIRS \
            --affine-prealign \
            --nifti-dir "$NIFTI_DIR" \
            --labels-dir "$LABELS_DIR" \
            --output "$OUT" \
            --checkpoint-suffix "_sweep_$TAG" \
            --seed 42 \
            2>&1 | tee "$LOG_FILE"
    done

    # ── VoxelMorph LR baseline (1e-4) — reuse existing checkpoint ─────────
    TAG="lr_1e-4"
    OUT="$SWEEP_BENCH/voxelmorph_$TAG"
    LOG_FILE="$LOG_DIR/sweep_bench_voxelmorph_${TAG}.log"
    if [[ ! -d "$OUT/voxelmorph" ]]; then
        echo "[sweep] BENCH voxelmorph $TAG (baseline checkpoint)"
        python scripts/run_benchmark.py \
            --methods voxelmorph \
            --pairs $PAIRS \
            --affine-prealign \
            --nifti-dir "$NIFTI_DIR" \
            --labels-dir "$LABELS_DIR" \
            --output "$OUT" \
            --seed 42 \
            2>&1 | tee "$LOG_FILE"
    else
        echo "[sweep] SKIP bench voxelmorph $TAG"
    fi

    _bench_classical

    echo "[sweep] Phase C complete."
    echo ""
fi

# ─── Phase D: evaluate metrics ───────────────────────────────────────────────
if [[ "$PHASE" == "all" || "$PHASE" == "phase_c_classical" || "$PHASE" == "phase_d" ]]; then
    echo "[sweep] Phase D: computing metrics for all sweep conditions..."

    for COND_DIR in "$SWEEP_BENCH"/*/; do
        COND=$(basename "$COND_DIR")
        # detect method: first subdirectory name inside condition dir
        METHOD_DIR=$(ls -d "$COND_DIR"*/ 2>/dev/null | head -1)
        [[ -z "$METHOD_DIR" ]] && continue

        METRICS_CSV="$COND_DIR/metrics.csv"
        if [[ -f "$METRICS_CSV" ]]; then
            echo "[sweep] SKIP eval $COND  (metrics.csv exists)"
            continue
        fi

        echo "[sweep] EVAL  $COND"
        python scripts/evaluate.py \
            --results "$METHOD_DIR" \
            --output "$METRICS_CSV" \
            2>&1 | tail -3
    done

    echo "[sweep] Phase D complete."
    echo ""
fi

echo "[sweep] All phases complete."
echo "Next: python scripts/plot_hp_sensitivity.py"
