#!/bin/bash
cd /media/share/pinn/deepali
source .venv/bin/activate
for m in ffd svf voxelmorph deepali_unet; do
    echo "=== $m ==="
    python scripts/evaluate.py --results results/benchmark/$m/ --output results/metrics_${m}.csv
done 2>&1 | tee results/evaluate.log
