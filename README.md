# Deepali Image Registration – Guided Research

Benchmarking 11 classical and learning-based image registration methods within the
[Deepali](https://github.com/BioMedIA/deepali) framework on brain MRI (IXI-T2) and
spine CT (VerSe2020).

## Methods

| Method           | Type                             | Config                         |
|------------------|----------------------------------|--------------------------------|
| FFD              | Classical (B-spline FFD)         | `configs/ffd.yaml`             |
| SVF              | Classical (stationary velocity)  | `configs/svf.yaml`             |
| SVF+FFD          | Classical (hybrid)               | `configs/svffd.yaml`           |
| ANTs SyN         | Classical (symmetric norm.)      | `configs/ants_syn.yaml`        |
| VoxelMorph       | Learning-based (SVF)             | `configs/voxelmorph.yaml`      |
| VoxelMorph++     | Learning-based (TTO)             | `configs/voxelmorph_pp.yaml`   |
| VoxelMorph-disp  | Learning-based (displacement)    | `configs/voxelmorph_disp.yaml` |
| Deepali UNet     | Learning-based (SVF)             | `configs/deepali_unet.yaml`    |
| CycleMorph       | Learning-based (cycle-consist.)  | `configs/cyclemorph.yaml`      |
| TransMorph       | Learning-based (Swin-Transformer)| `configs/transmorph.yaml`      |
| SynthMorph       | Learning-based (label-free)      | `configs/synthmorph.yaml`      |

## Project structure

```
configs/        YAML hyperparameter configs (one per method + sweep/)
data/           Dataset loaders and preprocessing utilities (data files gitignored)
models/         Unified RegistrationMethod wrappers for each method
metrics/        Evaluation metrics: DSC, TRE, Jacobian determinant
scripts/        CLI entry points: preprocessing, training, benchmarking, plotting
docs/           Research report
results/        Outputs — figures, logs, metrics CSVs (large files gitignored)
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Preprocess datasets

```bash
python scripts/prepare_ixi.py
python scripts/prepare_verse.py
```

### Train a learning-based method

```bash
python scripts/train.py --method voxelmorph --config configs/voxelmorph.yaml
```

### Run full benchmark

```bash
python scripts/run_benchmark.py --method ffd --config configs/ffd.yaml
```

### Evaluate

```bash
python scripts/evaluate.py --results results/
```

## Report

See [`docs/report.md`](docs/report.md) for the full research report, including experimental
results, ablation studies, and discussion. A MICCAI-format LaTeX version is at
[`docs/latex/report.tex`](docs/latex/report.tex).
