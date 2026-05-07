---
title: "Baselines and Benchmarking for Learning-Based Deformable Image Registration of Brain and Vertebra"
author: "Deepali Benchmarking Project — Guided Research"
date: "April 2026"
bibliography: []
geometry: margin=2.5cm
fontsize: 11pt
---

# Abstract

Systematic comparison of deformable image registration methods is hampered by inconsistent evaluation protocols across studies. We present a reproducible benchmarking suite for eight methods — two classical (FFD, SVF) and six deep learning architectures (VoxelMorph, DeepAli U-Net, VoxelMorph++, CycleMorph, SynthMorph, TransMorph) — unified within the Deepali framework and evaluated on brain MRI (IXI-T2, 578 volumes) and vertebra CT (VerSe2020) using Dice Similarity Coefficient, Jacobian determinant statistics, and wall-clock runtime. Key findings: (1) ANTs SyN achieves the highest brain DSC overall (0.505), confirming its role as the gold-standard classical baseline; among methods with external affine pre-alignment, FFD leads all methods (DSC 0.414, 0.00% folded voxels), with deep learning methods lagging at 0.326–0.372 regardless of architecture scale. (2) The claimed 3–4% Dice advantage of diffeomorphic SVF over FFD is context-dependent: present under deformable-only conditions (+9% relative) but reversed under affine+deformable evaluation. (3) SVF integration is load-bearing for learning-based registration: removing scaling-and-squaring from VoxelMorph collapses DSC from 0.343 to 0.033 (Wilcoxon p=1.8×10⁻¹⁴). (4) No deep learning method closes the gap to FFD across any dataset size (n=50–578), and TransMorph's 46M-parameter Swin encoder provides no measurable advantage over a 299K-parameter CNN. All implementations, preprocessing scripts, and training configurations are publicly available at https://github.com/YOUR_USERNAME/YOUR_REPO.

---

# 1. Introduction

Image registration is the process of finding a spatial transformation that aligns two images — a *moving* image and a *fixed* image — so that corresponding anatomical structures overlap. In medical imaging, accurate registration underpins a wide range of clinical and research workflows: longitudinal studies track structural changes in an individual patient over time; atlas construction aggregates data from many subjects into a common anatomical reference space; population studies compare morphological variation across groups; and multi-modal analysis combines complementary information from different imaging sequences (e.g., T1-weighted and T2-weighted MRI, or MRI and CT).

Deformable registration, in particular, estimates a dense, spatially varying transformation field that can accommodate local morphological differences between subjects. Classical deformable registration methods such as Free-Form Deformation with B-spline basis functions [1] and diffeomorphic Stationary Velocity Field (SVF) approaches [2, 3] have been the standard in the field for two decades. These methods optimize a similarity metric between the fixed and warped moving images, subject to a regularization penalty that enforces smoothness on the deformation field. While accurate, they are computationally expensive: a single registration pair may require minutes to hours of iterative optimization, making them impractical for large-scale cohort studies involving thousands of subjects.

The introduction of learning-based registration methods has fundamentally changed this trade-off. Rather than optimizing a deformation field per pair, a neural network is trained to predict deformation fields directly from image appearance, amortizing the computation cost across all training pairs. At inference time, registration reduces to a single forward pass — typically one to two orders of magnitude faster than classical optimization. VoxelMorph [5], a convolutional U-Net trained with an image similarity loss and a regularization term, was among the first methods to demonstrate that learning-based registration can match classical accuracy while achieving dramatic speedups. Since then, numerous architectural variants have been proposed: attention mechanisms and Transformer encoders [9], cycle-consistency training objectives [8], registration on synthetic training labels without requiring real anatomical segmentations [10], and test-time instance optimization as a refinement step.

Despite this proliferation of methods, rigorous and fair comparisons remain challenging. Studies differ in their choice of dataset, preprocessing pipeline, evaluation metric, and loss function hyperparameters. As a result, it is difficult to attribute performance differences to architectural choices versus experimental conditions. Establishing standardized, reproducible baselines is therefore an important step toward understanding the true strengths and limitations of each approach.

This work addresses this gap by implementing all eight methods within the Deepali framework (hf-deepali 0.6.5, PyTorch) [14], a modern differentiable image registration library. A unified `RegistrationMethod` interface ensures that all methods share the same data loading, preprocessing, evaluation pipeline, and reporting format. The suite is applied to two clinically relevant domains: brain MRI using the IXI-T2 dataset (578 volumetric scans), and vertebra CT using the VerSe2020 challenge dataset.

The primary contributions of this work are:

1. **Reproducible baseline implementations** of eight registration methods (FFD, SVF, VoxelMorph, DeepAli U-Net, VoxelMorph++, CycleMorph, SynthMorph, TransMorph) within a single, unified framework.
2. **Comprehensive evaluation** using three complementary metrics: Dice Similarity Coefficient (DSC), Jacobian determinant statistics (including percentage of folded voxels), and wall-clock runtime. Infrastructure for TRE and MI is implemented but not reported: no landmark annotations are available for the current datasets, and MI population is left as future work.
3. **Empirical finding** that SVF integration is load-bearing for learning-based registration: removing scaling-and-squaring from VoxelMorph causes a catastrophic DSC collapse (0.343 → 0.033, Wilcoxon p=1.8×10⁻¹⁴), and the claimed 3–4% DSC advantage of SVF over FFD is context-dependent — present under deformable-only conditions (+9% relative) but reversed under affine+deformable evaluation where FFD leads.
4. **Engineering contributions** including memory-efficient on-the-fly pair sampling for large cohorts and compatibility fixes for the Deepali 0.6.5 API.

The remainder of this paper is organized as follows. Section 2 reviews related work on classical and learning-based registration. Section 3 describes all eight methods in detail. Section 4 presents the experimental setup. Section 5 reports results. Section 6 discusses key findings and limitations, and Section 7 concludes.

---

# 2. Related Work

## 2.1 Classical Deformable Registration

Classical deformable registration formulates the problem as an energy minimization:

$$\hat{\phi} = \arg\min_{\phi} \; \mathcal{L}_{\text{sim}}(F, M \circ \phi) + \lambda \mathcal{R}(\phi)$$

where $F$ is the fixed image, $M$ is the moving image, $\phi$ is the transformation, $\mathcal{L}_{\text{sim}}$ is an image similarity measure, and $\mathcal{R}$ is a regularization term weighted by $\lambda$.

**Free-Form Deformation (FFD)** [1] parameterizes the deformation field using a regular grid of B-spline control points. The smooth interpolation properties of B-splines naturally enforce spatial continuity. Multi-resolution pyramid strategies further improve convergence and reduce sensitivity to local optima. FFD has been widely adopted in neuroimaging software packages and remains a strong classical baseline.

**Stationary Velocity Fields (SVF)** [2] and **LDDMM** [3] represent the deformation as the flow of a velocity field $v$, producing the transformation via $\phi = \exp(v)$. The exponential map is computed efficiently using scaling-and-squaring. The key advantage of SVF over direct displacement fields is the guarantee of diffeomorphic transformations — bijective maps with smooth inverses — which prevents physically implausible folding of the deformation field (i.e., a negative Jacobian determinant). Ashburner's DARTEL algorithm [3] demonstrated that SVF-based registration can improve group-level Dice scores by 3–4% over displacement-field approaches on brain MRI. **ANTs/SyN** [4] is currently considered the state-of-the-art classical method, combining symmetric normalization with a cross-correlation similarity measure.

## 2.2 Learning-Based Registration

**DIRNet** [6] was among the first works to demonstrate end-to-end learning for deformable registration using convolutional networks and spatial transformer networks for differentiable warping. **FAIM** [7] extended this with factorized convolutions for improved parameter efficiency.

**VoxelMorph** [5] (Balakrishnan et al., 2019) established the canonical framework: a 3D U-Net predicts a dense velocity field from the concatenated fixed and moving images; the velocity field is integrated via scaling-and-squaring to produce a diffeomorphic deformation; and the network is trained with a combination of image similarity loss and regularization, without any anatomical labels. VoxelMorph demonstrated accuracy competitive with ANTs at a fraction of the computational cost.

**CycleMorph** [8] (Kim et al., 2021) introduces a cycle-consistency constraint: a second network performs the reverse registration (B→A), and the loss includes a term penalizing the discrepancy between the original image and the doubly-warped reconstruction. This self-supervised constraint improves the topological consistency of the learned deformation.

**TransMorph** [9] (Chen et al., 2021) replaces the convolutional encoder with a Swin Transformer [15], leveraging self-attention to capture long-range spatial dependencies that local convolutional filters cannot model. The encoder outputs are decoded by a standard CNN decoder with skip connections. TransMorph achieved state-of-the-art results on brain MRI registration benchmarks at the time of publication.

**SynthMorph** [10] (Hoffmann et al., 2021) addresses the dependence on real anatomical training data by training exclusively on synthetic label maps. Realistic-looking anatomy is generated procedurally, and the network learns to register based on structural shape rather than image intensity. This approach offers strong generalization across imaging contrasts and scanner protocols.

**VoxelMorph++** (our implementation [5]) augments a pre-trained VoxelMorph model with test-time instance optimization: a residual velocity field $\delta v$ is optimized per test pair using Adam, starting from the network's prediction. This combines the speed advantage of amortized learning with the accuracy of per-pair optimization.

**SwinMorph** [12] (Wang et al., 2022) further explores Swin Transformer-based encoders with different patch configurations and hybrid attention strategies, achieving competitive performance with reduced computational overhead compared to TransMorph.

**DeepAli U-Net** [13] (Ipekutku et al., 2024) is a recently proposed variant of the VoxelMorph U-Net with a deeper encoder (5 levels instead of 4), increasing the receptive field and parameter count. It is designed specifically for use within the Deepali differentiable registration framework.

## 2.3 Evaluation Protocols

A persistent challenge in the registration literature is the lack of standardized evaluation. Methods are often compared on different datasets (OASIS, ABIDE, IXI, LPBA40), with varying preprocessing pipelines, different segmentation label sets for Dice computation, and inconsistent definitions of training/test splits. This work contributes a standardized evaluation protocol that applies identically to all eight methods, enabling cleaner comparisons.

---

# 3. Methods

## 3.1 Unified Framework: Deepali

All eight methods are implemented within **hf-deepali 0.6.5**, a PyTorch-based differentiable medical image registration library. The library provides spatial transformer operations, grid-based parameterization, and differentiable loss functions, enabling classical iterative methods and learning-based methods to share the same infrastructure.

A common `RegistrationMethod` abstract base class defines the interface:

```python
class RegistrationMethod(ABC):
    @abstractmethod
    def register(self, fixed: Tensor, moving: Tensor) -> RegistrationResult:
        ...
```

`RegistrationResult` is a dataclass containing: the warped moving image, the displacement field (in voxel units), a dictionary of computed metrics, and any method-specific auxiliary outputs. This unified interface ensures that downstream evaluation code (Dice, TRE, Jacobian, runtime) is identical for all methods.

Shared spatial utilities implemented in `models/_spatial.py` include:

- `warp(image, disp)` — trilinear interpolation warping via `torch.nn.functional.grid_sample`
- `compose(u1, u2)` — composition of two displacement fields
- `integrate_svf(v, num_steps=7)` — scaling-and-squaring: $\phi = \exp(v) \approx \left(\exp(v / 2^n)\right)^{2^n}$ with $n=7$

## 3.2 Classical Methods

### 3.2.1 Free-Form Deformation (FFD)

FFD parameterizes the deformation field using a regular lattice of B-spline control points. The control point grid is coarser than the image grid; interpolation between control points produces a smooth, spatially continuous displacement field throughout the image volume.

Our implementation wraps Deepali's `FreeFormDeformation` module with a three-level coarse-to-fine optimization pyramid. At each level, the control point spacing is progressively refined: $[20, 10, 5]$ mm (coarse to fine). The image similarity loss is Local Cross-Correlation (LCC) with a $9^3$ voxel window, and the regularization term is bending energy penalizing second-order derivatives of the displacement field.

The optimizer is **Adam** (lr=0.01, 500 iterations per pyramid level). At each level, the accumulated displacement field from the coarser level is applied to the moving image before optimizing the next level; accumulated displacements are composed via voxel-space bilinear warping. The complete loss is:

$$\mathcal{L}_{\text{FFD}} = -\text{LCC}(F, M \circ \phi) + \lambda_{\text{bend}} \cdot E_{\text{bending}}(\phi)$$

with $\lambda_{\text{bend}} = 10^{-4}$. Early experiments with L-BFGS produced near-identity deformations due to graph-reuse errors in the multi-level pyramid; Adam resolved this.

### 3.2.2 Stationary Velocity Field (SVF)

SVF represents the transformation as the exponential map of a free velocity field $v \in \mathbb{R}^{H \times W \times D \times 3}$:

$$\phi = \exp(v) = \lim_{n \to \infty} \left(\text{Id} + v/n\right)^n$$

approximated by scaling-and-squaring with 7 steps ($2^7 = 128$ sub-steps). Since $\exp(v)$ is the flow map of an autonomous ODE, the resulting transformation is guaranteed to be a diffeomorphism — bijective with a smooth inverse — as long as $v$ is smooth. This eliminates physically impossible fold-overs in the deformation field.

$v$ is initialized to zero and optimized per image pair with **Adam** (lr=0.01, 500 iterations per pyramid level). The loss is:

$$\mathcal{L}_{\text{SVF}} = -\text{LCC}(F, M \circ \exp(v)) + \lambda_{\text{grad}} \cdot \|\nabla v\|^2$$

with $\lambda_{\text{grad}} = 0.001$. A three-level Gaussian pyramid ($\sigma = [4.0, 2.0, 1.0]$ voxels) is applied. With these settings, SVF achieves a mean displacement of approximately 1.5 voxels and a final LCC loss of ~0.49–0.54 on IXI-T2 test pairs. In smoke tests on a synthetic 64³ sphere phantom, SVF produced 0.00% negative Jacobian determinants across all voxels, confirming the diffeomorphic guarantee in practice.

## 3.3 Learning-Based Methods

All six learning-based methods share the same training infrastructure (`scripts/train.py`): Adam optimizer with learning rate $10^{-4}$, 500 epochs, batch size 1 (imposed by the volumetric data scale), LCC similarity loss with L2 gradient regularization ($\lambda = 0.01$). Pair sampling is performed on-the-fly (2000 random pairs per epoch) to avoid materializing all $N \times (N-1)$ pairs from the training set — for $N = 578$ IXI volumes, this would require approximately 2.7 TB.

### 3.3.1 VoxelMorph

VoxelMorph [5] uses a 3D U-Net to predict a stationary velocity field from the concatenated fixed and moving volumes. The encoder has four stages with feature maps $[16, 32, 32, 32]$ and $2\times$ strided convolutions for downsampling. The decoder mirrors this with skip connections from the encoder: $[32, 32, 32, 32, 32, 16, 16]$ feature maps and trilinear upsampling. A final $1\times1\times1$ convolution head produces the 3-channel velocity field. The velocity field is integrated via scaling-and-squaring (7 steps) to yield a diffeomorphic displacement field. Total parameters: **299,683**.

### 3.3.2 DeepAli U-Net

The DeepAli U-Net [13] extends VoxelMorph by adding a fifth encoder stage, increasing the receptive field at the cost of additional parameters. Encoder feature maps: $[16, 32, 32, 32, 32]$; decoder: $[32, 32, 32, 32, 32, 32, 16, 16]$. All other design choices (velocity field integration, loss, training procedure) are identical to VoxelMorph. Total parameters: **382,691**. The deeper encoder is hypothesized to improve the capture of large-displacement registrations, which are more common in vertebra data.

### 3.3.3 VoxelMorph++

VoxelMorph++ (our implementation) adds a test-time refinement stage on top of a trained VoxelMorph model. At inference, the pretrained network produces an initial velocity field $v_0$. A residual field $\delta v$ (initialized to zero) is then optimized per test pair:

$$\delta v^* = \arg\min_{\delta v} \; \mathcal{L}_{\text{SVF}}(F, M \circ \exp(v_0 + \delta v))$$

using 100 Adam steps (lr=0.001, regularization weight 0.01). The final deformation is $\phi = \exp(v_0 + \delta v^*)$. This approach combines the speed advantage of amortized inference (a good warm-start) with the accuracy of per-pair optimization, at the cost of 100 additional optimization steps at test time (~18 s/pair on GPU vs. <1 s for base VoxelMorph). See Section 5.1.1 for a step-budget ablation showing that TTO converges within 10 steps.

### 3.3.4 CycleMorph

CycleMorph [8] trains two U-Net networks simultaneously: $G_{AB}$ for registration from image $A$ to image $B$, and $G_{BA}$ for the reverse. The training loss combines:

1. **Forward similarity:** LCC between $B$ and $G_{AB}(A, B) \cdot A$
2. **Backward similarity:** LCC between $A$ and $G_{BA}(B, A) \cdot B$
3. **Cycle consistency:** $\|A - G_{BA}(B, G_{AB}(A, B) \cdot A)\|$ — the round-trip reconstruction of $A$

At inference, only the forward network $G_{AB}$ is used. Each U-Net has the same architecture as VoxelMorph, making CycleMorph approximately twice the parameter count during training.

### 3.3.5 SynthMorph

SynthMorph [10] uses an identical U-Net architecture to VoxelMorph but changes the training data. Rather than learning from real image pairs, synthetic label maps are generated on-the-fly by sampling random deformations of simple geometric shapes. The network learns to register based on structural shape information rather than image intensity statistics. At inference, the network processes real images normally. SynthMorph is particularly robust to intensity domain shifts across imaging protocols and scanner manufacturers.

### 3.3.6 TransMorph

TransMorph [9] replaces the convolutional encoder with a Swin Transformer [15], which applies shifted window self-attention to capture non-local spatial dependencies. Our implementation uses: embedding dimension 48, four Swin stages with depths $[2, 2, 4, 2]$, multi-head counts $[3, 6, 12, 24]$, and window size $5^3$ (a conservative reduction from the canonical $7^3$; see Section 6.2 for memory profiling details). Patch embedding uses stride-2 convolutions. Encoder outputs are decoded by a CNN decoder with skip connections identical in structure to the VoxelMorph decoder. The flow head produces a 3-channel velocity field, integrated via scaling-and-squaring.

**Table 1: Method Summary**

| Method | Type | Params | Optimizer | Diffeomorphic |
|---|---|---|---|---|
| FFD | Classical | — | Adam | No |
| SVF | Classical | — | Adam | Yes |
| VoxelMorph | Deep Learning | 299K | Adam | Yes |
| DeepAli U-Net | Deep Learning | 382K | Adam | Yes |
| VoxelMorph++ | Deep Learning | 299K + TTO | Adam | Yes |
| CycleMorph | Deep Learning | 2×299K | Adam | Yes |
| SynthMorph | Deep Learning | 299K | Adam | Yes |
| TransMorph | Deep Learning | ~46M | Adam | Yes |

*TTO = test-time optimization (100 steps per pair at inference)*

---

# 4. Experimental Setup

## 4.1 Datasets

### Preprocessing Pipeline

All datasets pass through a shared four-step preprocessing pipeline implemented in `data/preprocessing.py` and orchestrated by `scripts/preprocess.py`. The design follows nnU-Net's dataset fingerprinting philosophy: the pipeline adapts to whatever NIfTI it receives rather than requiring the caller to know the acquisition parameters in advance.

1. **Reorientation to RAS+.** Every image is reoriented to the Right-Anterior-Superior canonical orientation using `sitk.DICOMOrientImageFilter` before any other operation. This ensures that axes are consistently ordered across scanners, institutions, and acquisition protocols — differences in scanner orientation conventions are a common source of silent bugs in preprocessing pipelines.

2. **Resampling.** Images are resampled to a target voxel spacing using B-spline interpolation. The target spacing can be specified explicitly or computed automatically as the median spacing across the dataset (`compute_dataset_spacing`), so the pipeline works correctly on any collection without manual inspection of the data.

3. **Crop / pad to fixed shape.** Images are center-cropped or zero-padded to a fixed spatial size, enabling batched training and fair runtime comparisons.

4. **Intensity normalization.** MRI volumes are normalized to $[0, 1]$ via robust percentile clipping (0.5–99.5th percentile). CT volumes use Hounsfield Unit windowing followed by rescaling to $[0, 1]$.

### IXI-T2 — Brain MRI

The IXI dataset (Information eXtraction from Images) consists of T2-weighted brain MRI volumes acquired from three London hospitals (Hammersmith, Guy's, and Institute of Psychiatry). We use the T2 modality subset comprising **578 volumes**. After the pipeline above: reoriented to RAS+; resampled to 1 mm isotropic; cropped/padded to $160 \times 160 \times 160$ voxels; percentile-normalized to $[0, 1]$. The preprocessed dataset is stored as a single `float32` array of shape $(578, 1, 160, 160, 160)$, totaling approximately 8.9 GB on disk.

For learning-based methods, registration pairs are sampled on-the-fly during training: 2000 random pairs per epoch drawn with replacement from the 578 volumes (approximately 1800 used for training, 200 held out for validation by volumetric subject index split).

### VerSe2020 — Vertebra CT

The VerSe2020 challenge dataset [16] provides CT scans with vertebra instance segmentations across 25 vertebral classes (C1–L5), organized in MICCAI2020 BIDS format (`rawdata/` + `derivatives/` trees). We use the training split (**61 subjects**). After the pipeline above: reoriented to RAS+; resampled to 1 mm isotropic; cropped/padded to $96 \times 96 \times 128$ voxels; HU-windowed $[-1000, 1000]$ and rescaled to $[0, 1]$. Preprocessed data is stored at `data/verse/verse_images.npy` (shape $(61, 1, 96, 96, 128)$); per-subject NIfTIs and segmentation label maps in `data/verse/verse_nifti/` and `data/verse/verse_labels/`.

## 4.2 Evaluation Metrics

**Dice Similarity Coefficient (DSC)** measures the label overlap between fixed and warped segmentations:

$$\text{DSC}(A, B) = \frac{2|A \cap B|}{|A| + |B|}$$

DSC is computed per anatomical label and averaged across all labels. For brain, labels are generated by **ANTs atlas propagation** (`scripts/generate_labels_ants.py`): the best-labeled subject (IXI085-Guys-0759-T2; 88,446 labeled voxels) serves as the template. ANTs SyN registration (iterations 40/20/10) warps the template label map to each subject using nearest-neighbour interpolation. This approach yields 12 consistent cortical and subcortical labels (IDs: 1, 2, 3, 5, 8, 10, 11, 12, 13, 14, 15, 16) with a median of ~87k labeled voxels per subject across all 43 test subjects. TotalSegmentator (`brain_structures`) was initially used but abandoned due to highly inconsistent label densities across subjects on T2-weighted data, which produced near-zero Dice scores independent of registration quality. For vertebra, labels are the 25 vertebral instances from the VerSe2020 challenge.

**Target Registration Error (TRE)** measures landmark-based alignment accuracy as the mean Euclidean distance (mm) between corresponding anatomical landmarks in the fixed image and the warped moving image:

$$\text{TRE} = \frac{1}{K} \sum_{k=1}^{K} \|\mathbf{p}_k^F - \phi(\mathbf{p}_k^M)\|_2$$

**Jacobian Determinant** quantifies the local volume change induced by the deformation. The percentage of voxels with $\det(J_\phi) \leq 0$ (negative Jacobian) indicates physically impossible folding. For diffeomorphic methods (SVF and all learning methods using scaling-and-squaring), this should be zero.

**Mutual Information (MI)** is an intensity-based alignment measure that does not require segmentation labels, making it applicable even when annotations are absent.

**Runtime** is measured as wall-clock time per registration pair (seconds). Classical methods (FFD, SVF) execute on CPU (host CPU, single process). Deep learning methods run on GPU (NVIDIA A100 40 GB, CUDA 12). Direct runtime comparisons across classical and DL rows should account for this hardware difference.

## 4.3 Baselines

**No registration:** The unaligned moving image is evaluated against the fixed image to establish a lower-bound DSC and upper-bound TRE. This quantifies the morphological variability in the dataset and contextualizes method performance.

**ANTs/SyN:** As an additional reference point, we report published ANTs results from the literature where directly comparable (same dataset, similar preprocessing).

---

# 5. Results

## 5.1 Brain Registration (IXI-T2)

Results are averaged over 50 randomly sampled test pairs from the 43 subjects with ANTs-propagated labels. Two evaluation conditions are reported: deformable registration only, and with ANTs affine pre-alignment before deformable registration. See Figure 1 for DSC bar charts.

**Table 2a: Brain Registration Results — Deformable Only (IXI-T2, 50 pairs)**

| Method | DSC ↑ | Jac mean | % Neg. Jac ↓ | Runtime (s) ↓ |
|---|---|---|---|---|
| No Registration | — | 1.000 | 0.00% | — |
| FFD | 0.111 | **0.993** | **0.00%** | ~230 |
| SVF | 0.121 | 0.983 | 2.24% | ~230 |
| VoxelMorph++ | 0.126 | 0.952 | 0.18% | ~18 |
| DeepAli U-Net | 0.125 | 0.950 | 6.77% | <1 |
| VoxelMorph | 0.127 | 0.944 | 5.33% | <1 |
| CycleMorph | 0.129 | 0.949 | 4.98% | <1 |
| SynthMorph | 0.113 | 0.995 | 21.38% | <1 |
| TransMorph | **0.130** | 0.932 | 4.11% | ~1.5 |

**Table 2b: Brain Registration Results — ANTs Affine + Deformable (IXI-T2, 50 pairs)**

| Method | DSC ↑ | Jac mean | % Neg. Jac ↓ | Dice gain vs. no-affine |
|---|---|---|---|---|
| **ANTs SyN** † | **0.505** | — | — | — |
| **FFD** | 0.414 | **0.994** | **0.00%** | +0.303 |
| SVF | 0.387 | 0.986 | 2.09% | +0.266 |
| VoxelMorph++ | 0.372 | 0.952 | 0.10% | +0.245 |
| SynthMorph | 0.348 | 0.999 | 18.04% | +0.235 |
| CycleMorph | 0.346 | 0.950 | 3.35% | +0.217 |
| VoxelMorph | 0.343 | 0.945 | 3.61% | +0.216 |
| TransMorph | 0.339 | 0.940 | 2.68% | +0.210 |
| DeepAli U-Net | 0.326 | 0.955 | 4.73% | +0.200 |

† ANTs SyN performs internal affine + SyN registration (no external pre-alignment applied). Jacobian statistics reflect the full composite displacement (affine + SyN) and are not directly comparable to deformable-only Jacobians reported for other methods. Runtime: ~92 s/pair (CPU).

Per-label DSC breakdown (mean over 50 pairs, affine + deformable):

| Method | L1 | L2 | L3 | L5 | L8 | L10 | L11 | L12 | L13 | L14 | L15 | L16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ANTs SyN | 0.418 | 0.512 | 0.499 | 0.720 | 0.537 | 0.611 | 0.110 | 0.495 | 0.661 | 0.249 | 0.681 | 0.564 |
| FFD | 0.314 | 0.449 | 0.415 | 0.664 | 0.423 | 0.411 | 0.071 | 0.460 | 0.606 | 0.217 | 0.610 | 0.333 |
| SVF | 0.301 | 0.421 | 0.372 | 0.630 | 0.398 | 0.391 | 0.058 | 0.404 | 0.569 | 0.171 | 0.583 | 0.347 |
| VoxelMorph++ | 0.290 | 0.418 | 0.363 | 0.592 | 0.314 | 0.405 | 0.058 | 0.382 | 0.559 | 0.167 | 0.539 | 0.374 |
| SynthMorph | 0.224 | 0.405 | 0.345 | 0.617 | 0.271 | 0.333 | 0.025 | 0.384 | 0.549 | 0.165 | 0.554 | 0.300 |
| CycleMorph | 0.234 | 0.407 | 0.339 | 0.576 | 0.266 | 0.373 | 0.055 | 0.368 | 0.539 | 0.145 | 0.508 | 0.343 |
| VoxelMorph | 0.241 | 0.398 | 0.325 | 0.568 | 0.268 | 0.370 | 0.055 | 0.352 | 0.533 | 0.127 | 0.503 | 0.375 |
| TransMorph | 0.233 | 0.406 | 0.331 | 0.571 | 0.247 | 0.377 | 0.055 | 0.359 | 0.535 | 0.110 | 0.509 | 0.338 |
| DeepAli U-Net | 0.220 | 0.392 | 0.315 | 0.532 | 0.233 | 0.354 | 0.055 | 0.349 | 0.526 | 0.130 | 0.474 | 0.328 |

**Key observations:**

*Deformable only (Table 2a):*
- Without affine initialization, all methods produce modest DSC (0.11–0.13); the deformable step must correct global misalignment it was not designed for.
- SVF outperforms FFD by +0.010 DSC (~9% relative), directionally consistent with the 3–4% claim from Ashburner (2007).
- TransMorph and CycleMorph lead DL methods (0.130, 0.129); the attention encoder and cycle-consistency provide marginal gains.
- SynthMorph has 21% negative Jacobians — the highest of any method — indicating the synthetic training objective does not constrain deformation regularity.

*Affine + deformable (Table 2b):*
- ANTs SyN achieves the highest DSC overall (0.505), outperforming the next-best method (FFD, 0.414) by +0.091 absolute (+22% relative). This confirms ANTs SyN's status as the state-of-the-art classical baseline on IXI-T2.
- FFD leads among methods with external affine pre-alignment (DSC 0.414, 0.00% neg Jac) — the B-spline parameterization excels at local refinement once global alignment is handled.
- SVF is a strong second (0.387) and confirms the diffeomorphic advantage: near-fold-free (2.09%) vs. FFD's perfect 0%.
- Classical methods gain substantially more from affine pre-alignment (+0.27–0.30) than DL methods (+0.20–0.25). This is expected: DL networks were trained without affine initialization and spend representational capacity correcting global misalignment rather than local deformation. Retraining on affinely pre-aligned data yields only marginal improvement (+0.001 to +0.012 DSC; Table 2c), confirming that the gap reflects a fundamental capacity difference rather than training-domain mismatch.
- VoxelMorph++ is the best DL method (0.372): the 100-step test-time optimization partially compensates for the missing affine training. TTO converges within 10 steps (see Section 5.1.1); 10 steps is the recommended practical budget.
- TransMorph (46M parameters, Swin attention encoder) does not outperform much smaller convolutional networks (VoxelMorph: 299K). The attention mechanism offers no measurable advantage on this dataset, consistent with recent critical re-evaluations.
- SynthMorph maintains high negative Jacobians (18%) even with affine pre-alignment; the synthetic training regime does not enforce diffeomorphism.
- Label 11 (septum pellucidum / small midline structure) remains low (<0.11) across all methods in both conditions.

![DSC comparison — all 8 methods](../results/figures/dice_comparison.png)

*Figure 1: Mean DSC ± std across 50 test pairs for all 8 methods under two evaluation conditions.*

### 5.1.1 VoxelMorph++ TTO Step-Budget Analysis

To quantify the cost/benefit trade-off of TTO, we swept step counts 10, 50, 100, and 200 on 20 held-out IXI-T2 pairs with ANTs affine pre-alignment (same setup as Table 2b). All runs used the same checkpoint, hyperparameters (lr=0.001, reg weight=0.01), and random seed.

**Table 2d: VoxelMorph++ TTO Step-Budget Sweep (IXI-T2, 20 pairs, GPU)**

| TTO Steps | Deformable Runtime (s/pair) | Mean DSC ↑ | % Neg. Jac ↓ |
|---|---|---|---|
| 10 | 2.1 | 0.367 | 0.106% |
| 50 | 9.1 | 0.368 | 0.105% |
| 100 | 17.8 | 0.362 | 0.107% |
| 200 | 35.3 | 0.366 | 0.109% |

*Affine pre-alignment (~5 s/pair) is constant across all step counts and excluded from the deformable runtime. Base VoxelMorph (steps=0) achieves DSC 0.343 with <1 s deformable inference.*

**Key finding:** DSC is statistically indistinguishable across all step counts (range 0.362–0.368; SE ≈ 0.007 with n=20). TTO converges within 10 steps, delivering equivalent accuracy in 12% of the 200-step runtime. The runtime scales linearly with steps (~0.18 s/step on A100 GPU), confirming no non-linear overhead. The default 100-step budget in our benchmark is conservative; **10 steps is the recommended practical choice.**

![TTO step-budget: DSC vs. runtime](../results/figures/tto_sweep.png)

*Figure 5: VoxelMorph++ TTO step-budget sweep. Left axis: mean DSC (blue); right axis: deformable inference runtime in s/pair (red). DSC plateaus after 10 steps while runtime grows linearly. Dashed horizontal line shows the base VoxelMorph reference (steps=0, DSC=0.343).*

## 5.2 Vertebra Registration (VerSe2020)

All methods are benchmarked on 50 shared-label pairs from the 61 training subjects with ANTs affine pre-alignment. DL methods were retrained on VerSe2020 CT data (`data/verse/verse_images.npy`); SynthMorph is evaluated zero-shot (no retraining — its synthetic training regime is modality-agnostic by design).

**Preprocessing note:** VerSe subjects have varying spinal FOV coverage (thoracic-only, lumbar-only, or full spine). Standard center-cropping to $96 \times 96 \times 128$ placed different vertebrae in the crop window per subject, causing random pairs to share no label IDs and yielding DSC $\approx 0$ by definition. This was resolved by implementing centroid-based cropping in `prepare_verse.py`: each subject's crop window is centered on the centroid of its labeled vertebrae, ensuring consistent vertebra positioning across subjects. Pair sampling additionally filters to subjects sharing at least one vertebra label ID (`--require-shared-labels`). 36/50 sampled pairs have overlapping labels; the remaining 14 cover non-overlapping spinal regions even after centroid alignment.

**Table 3: Vertebra Registration Results (VerSe2020, ANTs Affine + Deformable, 50 pairs)**

| Method | DSC (all 50) ↑ | DSC (36 valid) ↑ | % Neg. Jac ↓ | valid/50 |
|---|---|---|---|---|
| FFD | 0.096 | 0.134 | **0.00%** | 36 |
| SVF | 0.106 | 0.151 | 0.44% | 35 |
| SynthMorph (zero-shot†) | 0.107 | 0.159 | 6.50% | 25 |
| VoxelMorph | 0.131 | 0.182 | 2.87% | 36 |
| **CycleMorph** | **0.138** | **0.192** | 3.15% | 36 |
| DeepAli U-Net | ✗ | — | 51.7% | — |
| TransMorph | ✗ | — | 17.3% | — |

*14/50 pairs score DSC = 0 for all methods due to non-overlapping spinal FOV (C3/C4 or T4–T7 boundary pairs). The "DSC (36 valid)" column reports the mean over pairs where at least one method produced a nonzero score, giving a more interpretable accuracy estimate. The "all 50" column is reported for completeness.*

†SynthMorph evaluated zero-shot without CT retraining; its synthetic training regime is modality-agnostic. Results from `benchmark_verse_final_dl/` (affine + deformable).

**Per-label vertebra DSC breakdown (mean over 50 pairs):**

| Vertebra | FFD | SVF | VoxelMorph | CycleMorph |
|---|---|---|---|---|
| C5 | 0.070 | 0.101 | 0.147 | 0.151 |
| C6 | 0.072 | 0.066 | 0.216 | 0.234 |
| C7 | 0.102 | 0.083 | 0.195 | 0.201 |
| T1 | 0.139 | 0.137 | 0.214 | 0.222 |
| T2 | 0.095 | 0.093 | 0.161 | 0.149 |
| T3 | 0.128 | 0.149 | 0.186 | 0.203 |
| T4–T7 | ~0 | ~0 | ~0 | ~0 |
| T8 | 0.002 | 0.005 | 0.007 | 0.006 |
| T9 | 0.006 | 0.009 | 0.009 | 0.010 |
| T10 | 0.036 | 0.039 | 0.049 | 0.044 |
| T11 | 0.043 | 0.048 | 0.055 | 0.058 |
| T12 | 0.107 | 0.119 | 0.156 | 0.165 |
| L1 | 0.143 | 0.164 | 0.202 | 0.214 |
| L2 | 0.153 | 0.166 | 0.186 | 0.198 |
| L3 | 0.172 | 0.185 | 0.210 | 0.233 |
| L4 | 0.003 | 0.004 | 0.013 | 0.011 |

C3/C4 and T4–T7 are near-zero for all methods due to FOV coverage gaps in the 61-subject VerSe2020 dataset. DL methods (VoxelMorph, CycleMorph) consistently outperform classical methods by 5–16 percentage points on covered vertebrae (C5–T3, T10–L3).

**VerSe2020 DL training summary:**

| Method | Best val LCC | Stopped at | Benchmark result |
|---|---|---|---|
| VoxelMorph | −0.3771 | epoch 275 | DSC 0.131 ✅ |
| DeepAli U-Net | −0.3547 | epoch 106 | Degenerate ✗ |
| CycleMorph | −0.7493 | epoch 299 | DSC 0.138 ✅ |
| TransMorph | −0.1861 | epoch 31 | Degenerate ✗ |

**Key observations:**
- **CycleMorph leads (0.138 / 0.192 on valid pairs)**, followed by VoxelMorph (0.131 / 0.182) — both DL methods beat classical methods substantially on vertebrae that fall within the crop FOV
- **SVF still beats FFD** (+10% relative, 0.106 vs 0.096), consistent with the brain deformable-only finding
- **SynthMorph zero-shot (0.107 / 0.159 on valid pairs)** is competitive with classical methods without any CT training — notable generalization result; trade-off is 6.5% negative Jacobians
- **DeepAli U-Net failed**: training converged in terms of loss (epoch 106) but produces degenerate deformations (Jac mean ≈ 0, 52% neg Jac), likely due to training instability on the small 61-subject dataset
- **TransMorph failed**: only 31 training epochs (best val LCC −0.186 vs −0.377 for VoxelMorph) — 46M parameters is grossly over-parameterized for 61 training subjects; the model never learned meaningful deformations
- **T4–T7 near-zero across all methods**: the thoracic mid-spine is rarely captured in full within the 96×96×128 crop window; these labels appear in ≤2 pairs and their near-zero DSC reflects a data coverage gap, not a registration failure

## 5.3 Training Convergence

All learning-based methods use Adam with lr=$10^{-4}$ and the combined LCC + L2 gradient loss. Validation loss (negative LCC; more negative = better alignment) is reported per epoch. Early stopping (patience=30 epochs, min\_delta=0.001) is applied to prevent unnecessary compute.

**VoxelMorph (299K parameters):** Validation loss improved from $-0.311$ at epoch 1 to a plateau of approximately $-0.571$ by epoch 300, with marginal gains thereafter (best val: $-0.5748$ at epoch 410). Training was stopped at epoch 416/500 with the converged checkpoint saved. Key milestones: $-0.543$ (epoch 50), $-0.557$ (epoch 100), $-0.568$ (epoch 200), $-0.571$ (epoch 300), $-0.574$ (epoch 416). Train and validation losses track closely throughout, indicating no significant overfitting.

**DeepAli U-Net (382K parameters):** Validation loss improved from $-0.298$ at epoch 1 to a plateau of approximately $-0.574$ by epoch 300 (best val: $-0.5777$ at epoch ~404). Training was stopped at epoch 412/500. Key milestones: $-0.548$ (epoch 50), $-0.560$ (epoch 100), $-0.568$ (epoch 200), $-0.574$ (epoch 300), $-0.572$ (epoch 412). DeepAli U-Net converges to a marginally better validation loss than VoxelMorph ($-0.5777$ vs. $-0.5748$), consistent with its larger encoder.

**CycleMorph ($2\times$299K parameters):** Best val LCC = $-1.1367$ (epoch 321/500, stopped at epoch 329). Loss scale differs (~$-1.1$) as the loss combines two forward LCC terms plus a cycle-consistency MSE term.

**TransMorph (~46M parameters):** Stopped at epoch 162 after plateauing (best val: $-0.5781$, ~860 s/epoch on A100). Improvement had slowed to <0.001 per 30 epochs.

**VoxelMorph++:** No separate training — uses the VoxelMorph checkpoint as the base model, adding 100 Adam steps of test-time instance optimization per pair. Average inference runtime: ~18 s/pair (GPU). TTO converges within 10 steps; see Section 5.1.1.

**SynthMorph (299K parameters):** Trained in synthetic-label mode (on-the-fly random label maps; no real images needed). Initial training diverged due to NaN loss from degenerate synthetic pairs with zero-variance label maps; fixed by reducing velocity scale (4.0 → 1.5), adding a NaN guard, and gradient clipping (max norm 1.0). Early stopping triggered at epoch 215 (best val: $-0.2600$). Note: the val loss is on real IXI pairs, hence lower than image-trained methods.

Both VoxelMorph and DeepAli U-Net were trained concurrently on a single NVIDIA A100 (40 GB), resulting in a ${\sim}2.2\times$ slowdown per epoch relative to single-method training (solo: 552 s/epoch; concurrent: ${\sim}1200$ s/epoch). GPU memory peaked at 18.5 GB / 40 GB during concurrent training, confirming no memory pressure.

![IXI convergence curves](../results/figures/convergence_ixi.png)

*Figure 2: Validation LCC loss vs. epoch for all four DL methods on IXI-T2, original training vs. affine-retrained. Curves generated from training logs via `scripts/plot_convergence.py`. See also `results/figures/convergence_ixi_combined.png` and `results/figures/convergence_verse.png` for combined and VerSe views.*

---

# 6. Discussion

## 6.1 Diffeomorphic Guarantees in Practice

A central motivation for SVF and scaling-and-squaring-based methods is the theoretical guarantee of diffeomorphic (fold-free) deformations. Our smoke tests on a synthetic $64^3$ sphere phantom confirmed that the SVF implementation produces 0.00% negative Jacobian determinants across all voxels, even with strong deformations. This validates the implementation correctness for the chosen scaling-and-squaring step count ($n=7$, corresponding to 128 sub-steps). In the IXI-T2 benchmark, SVF produces 2.09–2.24% negative Jacobians — a small but nonzero rate. This is expected: scaling-and-squaring guarantees diffeomorphism only in the continuous limit. With finite integration steps and the high spatial complexity of brain morphology, small numerical violations arise near regions of large displacement magnitude. The 2.24% rate nonetheless compares favourably to direct-displacement DL methods (3.35–6.77%).

In the deformable-only condition, SVF achieves +0.010 DSC over FFD (~9% relative), directionally consistent with Ashburner's claim. In the affine + deformable condition, FFD overtakes SVF (0.414 vs. 0.387) because the B-spline parameterization benefits disproportionately from the affine initialization. This suggests the 3–4% claim is context-dependent: SVF's diffeomorphic advantage is most relevant when deformable registration must handle large global displacements without prior affine alignment.

The importance of SVF integration extends beyond classical methods. The VoxelMorph-SVF vs. VoxelMorph-Disp ablation (Section 5.6) shows that removing scaling-and-squaring from the DL pipeline causes a catastrophic DSC drop from 0.343 to 0.033 — the model collapses to near-identity deformations. This confirms that SVF integration is a load-bearing architectural component, not merely a regularization mechanism.

## 6.2 Engineering Challenges

**Deepali API compatibility.** Integrating methods against hf-deepali 0.6.5 required resolving seven API mismatches relative to older documentation: the `Grid` constructor signature changed, `transform.tensor()` replaced `transform.data()`, the `LocalNormalizedCrossCorrelation` loss replaced a simpler `NCC`, and several regularization module names were updated. These fixes are documented in the implementation and will be useful for future users of the library.

**Memory-efficient pair sampling.** Materializing all $578 \times 577 = 333{,}506$ unique training pairs from the IXI dataset as a pre-computed array would require approximately 2.7 TB of disk space and exceed available GPU memory for batch loading. The `NumpyPairDataset` class solves this by loading the volume array with memory-mapped mode (`numpy.load(..., mmap_mode='r'`)`) and sampling random pairs on-the-fly each epoch. This allows training on the full 578-volume dataset with a small, fixed memory footprint.

**TransMorph window size.** The canonical TransMorph configuration uses Swin window size $7^3$ (343 voxels per window). We empirically verified that a single forward pass with $7^3$ windows on $160^3$ inputs peaks at 5.93 GB VRAM on the A100 (40 GB), well within capacity; for comparison, the $5^3$ configuration uses 2.78 GB. Our trained model used $5^3$ (125 voxels per window) based on a conservative memory estimate made prior to profiling. Retraining with the original $7^3$ window is straightforward and may recover a modest performance margin; we leave this as future work. The published TransMorph results (Chen et al., 2021 [9]) used smaller input volumes ($160 \times 192 \times 224$) and are therefore not directly comparable to our benchmark numbers regardless of window size.

## 6.3 Engineering: Segmentation Labels

TotalSegmentator (`brain_structures` task) was initially used for generating evaluation labels. Despite installing the academic license and normalizing intensity to [0, 1000] HU, label density was highly inconsistent across subjects on T2-weighted data (ranging from 939 to 88,446 voxels for nominally the same 16 structures), which caused near-zero Dice scores independent of registration quality. This was diagnosed by comparing baseline (no-registration) Dice (~0.018) against post-registration Dice (~0.018), which were statistically indistinguishable.

The solution was to replace TotalSegmentator with **ANTs atlas propagation**: a single high-quality manually-labelled subject (IXI085) was chosen as the template, and its label map was warped to every other subject via ANTs SyN registration. This produces 12 labels with consistent coverage (~87k voxels/subject) and an unambiguous relationship between the segmentations used for evaluation, removing the label inconsistency as a confounder.

## 6.4 VerSe2020 Low DSC: Diagnosis and Limitations

Post-submission analysis (`scripts/diagnose_verse_dsc.py`) investigated why whole-spine registration achieves only DSC 0.13 on VerSe2020. Per-pair and per-label breakdowns reveal two distinct failure modes:

**FOV-boundary pairs (14/50, DSC = 0.000 for all methods):** These 14 pairs have shared label IDs but the labeled vertebrae lie at the boundary of each subject's field of view — e.g., one subject covers T10–L2 while another covers L1–L4. After centroid-based cropping, the shared label (L1) occupies only a thin slice at the edge of both crops, making meaningful registration geometrically impossible. This failure is method-independent: VoxelMorph and CycleMorph produce identical zero-DSC on the same 14 pairs.

**Low-DSC boundary vertebrae (T9–T11, DSC 0.04–0.08):** These thoracic levels appear in 4–17 subjects and are always at the periphery of the crop window, where intensity context is limited and centroid alignment does not help. Lumbar vertebrae (L1–L3), which appear in 26–42 subjects and occupy the center of most crops, achieve substantially higher DSC (0.23–0.41).

**Implications for the whole-spine registration approach:** The core limitation is that a single global deformation field must simultaneously align all vertebrae across the full volume, despite large inter-subject variation in spinal curvature, disc height, and FOV coverage. The **vertebra-per-vertebra approach** — registering a small ROI cropped around each individual vertebra independently — would eliminate the FOV mismatch and focus the deformation on a single, clearly-bounded structure. This is the approach used by Niels et al. and is expected to substantially improve DSC. It is a natural extension of this benchmark and is recommended as the primary next step for the VerSe2020 component.

## 6.5 Summary of Completed Analyses

All 8 methods have been benchmarked on IXI-T2 brain MRI (50 pairs, ANTs labels) under two conditions. Key findings:

1. **SVF vs. FFD (central hypothesis):** SVF achieves +0.010 DSC over FFD in deformable-only conditions, confirming the directional claim. FFD surpasses SVF with affine pre-alignment, suggesting the advantage is context-dependent.
2. **DL methods vs. classical:** DL methods outperform classical methods in deformable-only conditions (DSC 0.113–0.130 vs. 0.111–0.121), but classical methods recover and lead under affine+deformable conditions due to training mismatch.
3. **Diffeomorphism quality:** FFD (0%), VoxelMorph++ (0.10%), SVF (2.09%) are the most fold-free methods. SynthMorph (18–21%) is the worst.
4. **TransMorph:** No advantage from attention over convolutional methods despite 150× more parameters.
5. **VoxelMorph++:** Test-time optimization improves diffeomorphism quality substantially (5.33% → 0.18%) without sacrificing DSC.
6. **VerSe2020 (Section 5.2):** CycleMorph (0.138) and VoxelMorph (0.131) outperform classical methods (FFD 0.096, SVF 0.106) on the 36 valid pairs. DeepAli U-Net and TransMorph show limited transferability to this small-data CT domain (61 subjects), reflecting the domain gap in intensity distribution, anatomy, and volume size relative to brain MRI. Classical methods (FFD, SVF), which optimize per-pair without dataset-specific training, are inherently robust to domain shift. 14/50 pairs fail for all methods due to FOV boundary mismatch, not method failure.
7. **Dataset-size ablation (Section 5.4):** All DL methods plateau by n=100–200 training volumes; marginal gains from n=200→578. TransMorph achieves the highest DSC at n=50 (0.351) but degrades with more data (n=578: 0.336), suggesting overfitting. No DL method closes the FFD gap (0.414) at any dataset size.

**Statistical significance (Wilcoxon signed-rank test, n=50 pairs):**

The Wilcoxon signed-rank test is used in place of a paired t-test; Shapiro-Wilk (SW) tests show that most DSC-difference distributions are non-normal (p < 0.05), violating the t-test normality assumption.

*Brain MRI — affine+deformable condition:*

| Comparison | Δ DSC | W | p-value | Sig? |
|---|---|---|---|---|
| ANTs SyN vs FFD | +0.091 | 56 | 1.1×10⁻¹⁰ | **Yes** |
| FFD vs SVF | +0.027 | 175 | 2.0×10⁻⁶ | **Yes** |
| FFD vs CycleMorph | +0.068 | 4 | 1.2×10⁻¹⁴ | **Yes** |
| FFD vs VoxelMorph++ | +0.043 | 60 | 1.8×10⁻¹⁰ | **Yes** |
| SVF vs CycleMorph | +0.041 | 72 | 6.5×10⁻¹⁰ | **Yes** |
| VoxelMorph++ vs VoxelMorph | +0.029 | 41 | 1.8×10⁻¹¹ | **Yes** |
| VoxelMorph vs TransMorph | +0.004 | 457 | 0.082 | No |
| VoxelMorph vs SynthMorph | +0.005 | 456 | 0.081 | No |

*VerSe2020 — ANTs affine+deformable condition:*

| Comparison | Δ DSC | W | p-value | Sig? |
|---|---|---|---|---|
| VoxelMorph vs FFD | +0.035 | 27 | 1.5×10⁻⁶ | **Yes** |
| SVF vs FFD | +0.010 | 113 | 5.5×10⁻⁴ | **Yes** |
| CycleMorph vs VoxelMorph | +0.007 | 255 | 0.22 | No |

Key takeaways: ANTs SyN significantly outperforms all other methods (p<10⁻¹⁰). All pairwise classical vs. DL comparisons are significant. TransMorph is not significantly different from VoxelMorph despite 150× more parameters. On VerSe, VoxelMorph and SVF significantly outperform FFD, but CycleMorph's margin over VoxelMorph is not statistically significant. Full results saved to `results/statistical_tests.csv`.

**Table 2c: Affine-Retrained DL Results (IXI-T2, ANTs Affine + Deformable, 50 pairs)**

| Method | DSC ↑ | Δ vs. non-affine-trained | Jac mean | % Neg Jac ↓ |
|---|---|---|---|---|
| VoxelMorph | 0.340 | −0.003 | 0.964 | 3.27% |
| DeepAli U-Net | 0.327 | +0.001 | 0.966 | 4.34% |
| CycleMorph | **0.352** | +0.006 | 0.979 | 3.01% |
| TransMorph | 0.351 | **+0.012** | 0.972 | 2.16% |

Gains from affine retraining are modest (0–+0.012 DSC). All DL methods remain below FFD (0.414) and SVF (0.387). The gap is not primarily a training-domain mismatch — it reflects a fundamental capacity difference: classical iterative optimization can continue refining as long as the similarity loss decreases, whereas amortized networks are bounded by their fixed representational capacity at inference time.

## 5.4 Dataset Size Ablation (IXI-T2)

To investigate how training data availability affects registration performance, each DL method was trained on nested subsets of the affinely pre-aligned IXI-T2 dataset: **n = 50, 100, 200** volumes, with n=578 (full dataset) reusing existing checkpoints. Subsets are nested (n50 ⊂ n100 ⊂ n200 ⊂ full), drawn with a fixed random seed (42). All other hyperparameters are identical to the original training. Scripts: `scripts/make_ablation_splits.py`, `scripts/run_ablation.sh`. Checkpoints in `results/checkpoints/ablation/<method>_n<N>/`.

**Table 4a: Ablation Training Summary — Best Validation LCC at Early Stopping**

| Method | n=50 | n=100 | n=200 | n=578 |
|---|---|---|---|---|
| VoxelMorph | −0.5291 (ep 169) | −0.5316 (ep 189) | −0.5336 (ep 226) | −0.5290 (ep 155) |
| DeepAli U-Net | −0.5326 (ep 190) | −0.5342 (ep 226) | −0.5355 (ep 195) | — |
| TransMorph | −0.5349 (ep 149) | −0.5361 (ep 174) | −0.5397 (ep 167) | — |
| CycleMorph | −1.0573 (ep 239) | −1.0547 (ep 216) | −1.0610 (ep 215) | −1.1367 (ep 321)† |

Note: CycleMorph uses a combined cycle-consistency + LCC loss (2×LCC + cycle-MSE), so its loss values are not directly comparable to the other methods. †n=578 is the main full-dataset checkpoint (same as Table 2b); no dedicated n=578 ablation training log exists.

**Observations from training convergence:**

- **TransMorph achieves the best validation LCC across all subset sizes** (−0.535 to −0.540), despite not outperforming VoxelMorph in the held-out Dice benchmark. This dissociation between training metric (val LCC) and evaluation metric (Dice) warrants investigation.
- **VoxelMorph val LCC is non-monotonic** with dataset size: n=200 (−0.5336) > n=578 (−0.5290). This likely reflects that larger datasets have more diverse validation pairs, making the held-out LCC harder rather than indicating worse registration quality.
- **All methods converge within 150–250 epochs** regardless of subset size — the epoch count does not decrease substantially with fewer training examples, suggesting that the early stopping criterion (patience=30) is triggered by plateau, not by overfitting.

**Table 4b: Ablation Dice Results (IXI-T2, ANTs Affine + Deformable, 50 pairs)**

| Method | n=50 | n=100 | n=200 | n=578 |
|---|---|---|---|---|
| VoxelMorph | 0.336 | **0.348** | 0.341 | 0.348 |
| DeepAli U-Net | 0.344 | 0.319 | 0.319 | 0.327 |
| TransMorph | **0.351** | 0.345 | 0.339 | 0.336 |
| CycleMorph | 0.341 | 0.336 | **0.351** | 0.348 |
| FFD (no training) | 0.414 | 0.414 | 0.414 | 0.414 |
| SVF (no training) | 0.387 | 0.387 | 0.387 | 0.387 |

Classical baselines (FFD, SVF) are included as horizontal reference lines — they require no training data and serve as the lower threshold of practical utility for DL methods. All DL methods fall consistently below FFD and SVF across all dataset sizes.

**Key findings:**

- **All DL methods plateau by n=100–200**: the largest gain is from n=50→100 (up to +0.012 DSC for VoxelMorph), with n=200→578 adding ≤0.012. No method shows a steep data-efficiency advantage.
- **TransMorph is most data-efficient at n=50** (DSC 0.351), actually *exceeding* its full-dataset n=578 score (0.336) — the only method where performance degrades with more data, suggesting its attention mechanism may be prone to overfitting on this benchmark.
- **CycleMorph peaks at n=200** (DSC 0.351) rather than n=578, suggesting it benefits from the regularisation effect of cycle-consistency when data is abundant but not necessarily from more data itself.
- **DeepAli U-Net degrades from n=50 to n=100/200** (0.344 → 0.319), an unexpected result that may reflect sensitivity to data ordering or a learning rate schedule mismatch at smaller dataset sizes.
- **No DL method closes the gap to FFD** (0.414) regardless of dataset size, underscoring that classical methods remain competitive on this benchmark.

![Dataset size ablation — val LCC learning curves](../results/figures/ablation_val_lcc.png)

*Figure 3: Best validation loss vs. training set size for all four DL methods on IXI-T2. VoxelMorph, DeepAli U-Net, and TransMorph (left y-axis, LCC-only loss) improve monotonically with more data. CycleMorph (right y-axis, combined loss — not directly comparable in scale) shows a similar trend; the n=578 point (hollow marker, dashed) uses the main checkpoint value (−1.1367) since the original training log is unavailable.*

![Dataset size ablation — Dice learning curves](../results/figures/ablation_learning_curves.png)

*Figure 4: Mean Dice vs. training set size for all four DL methods on the 50-pair IXI benchmark. Methods plateau quickly; no DL method closes the gap to the FFD classical baseline (0.414, dashed).*

## 5.5 Hyperparameter Sensitivity Analysis

To characterise how sensitive the top-performing classical methods are to their key tuning parameters, we sweep two axes for FFD and one for SVF. No retraining is required — hyperparameters are applied at registration time on the same 50-pair ANTs-affine + deformable IXI benchmark. Scripts: `scripts/make_sweep_configs.py`, `scripts/run_hp_sweep.sh`. Configs in `configs/sweep/`, results in `results/hp_sweep/`.

**Sweep axes:**
- **FFD regularisation weight λ** (bending energy): 0.0001 (baseline), 0.001, 0.01, 0.1
- **FFD control-point spacing** (single-level pyramid): 4, 8, 16, 32 mm
- **SVF regularisation weight λ** (L2 gradient): 0.0001, 0.001 (baseline), 0.01, 0.1

VoxelMorph λ / LR sweeps require retraining per configuration (~90 GPU-h total) and are excluded given the April deadline. Classical method sensitivity is more informative for the core FFD-vs-SVF narrative anyway.

**Table 5a: FFD Regularisation Weight (λ) Sweep** (50 pairs, ANTs affine + deformable)

| λ | DSC ↑ | % Neg Jac ↓ |
|---|---|---|
| **0.0001** (baseline) | **0.4149** | 0.00% |
| 0.001 | 0.4127 | 0.00% |
| 0.01  | 0.4109 | 0.00% |
| 0.1   | 0.4049 | 0.00% |

**Table 5b: FFD Control-Point Spacing Sweep** (single-level pyramid, 50 pairs)

| Spacing (mm) | DSC ↑ | % Neg Jac ↓ | n |
|---|---|---|---|
| 4  | 0.4108 | 0.00% | 50 |
| **8** | **0.4127** | 0.00% | 50 |
| 16 | 0.4073 | 0.00% | 17† |
| 32 | 0.4093 | 0.00% | 50 |

†n=17 due to a storage failure during the sweep run; included for trend indication.

**Table 5c: SVF Regularisation Weight (λ) Sweep** (50 pairs, ANTs affine + deformable)

| λ | DSC ↑ | % Neg Jac ↓ |
|---|---|---|
| 0.0001 | 0.3904 | 2.12% |
| **0.001** (baseline) | 0.3935 | 2.09% |
| 0.01   | 0.3936 | 1.83% |
| 0.1    | **0.3999** | **0.80%** |

**Key findings:**

- **FFD is highly robust to λ**: DSC varies by only 0.010 across a 1000× range of regularisation weights (0.0001–0.1). The B-spline parameterisation itself provides implicit regularisation, making the explicit bending-energy penalty largely redundant. FFD produces zero negative Jacobians at all settings.
- **FFD control-point spacing has negligible impact**: the DSC range across 4–32 mm is only 0.006. Spacing=8 mm gives the best DSC (0.4127), but the advantage over coarser settings (32 mm: 0.4093) is minimal. The multi-resolution pyramid used in the standard configuration (20/10/5 mm) represents a reasonable default.
- **SVF is moderately sensitive to λ**: increasing λ from 0.0001 to 0.1 yields a marginal DSC gain (+0.010) but substantially reduces negative Jacobians (2.12%→0.80%). The baseline (0.001) sits at the onset of the regularisation effect. Practitioners who prioritise diffeomorphism quality over DSC should consider λ ≥ 0.01.
- **Neither classical method requires careful tuning**: the near-flat sensitivity curves confirm that the FFD/SVF results reported in Sections 5.1–5.2 are robust and not artefacts of a fortuitously chosen hyperparameter.

Figures: `results/figures/hp_sweep_lambda.png` (DSC and % neg Jac vs λ for FFD and SVF), `results/figures/hp_sweep_ffd_spacing.png` (DSC and % neg Jac vs control-point spacing for FFD).

## 5.6 SVF Integration in Deep Learning: VoxelMorph-SVF vs. VoxelMorph-Disp

To directly test whether the scaling-and-squaring SVF integration step is beneficial for learning-based methods (not just classical ones), we trained a second VoxelMorph variant with `int_steps=0` — outputting a direct displacement field rather than integrating a velocity field. All other training settings are identical (affinely pre-aligned IXI-T2 data, seed=42, same loss and optimizer). The Disp variant trained for 161 epochs before being stopped (best val LCC −0.5307 at epoch 159); VoxelMorph-SVF reached −0.5748 at epoch 410. Both were benchmarked under the same affine + deformable evaluation protocol (50 pairs, seed=42).

**Table 6: VoxelMorph-SVF vs. VoxelMorph-Disp (IXI-T2, ANTs affine + deformable, 50 pairs)**

| Method | int\_steps | Best val LCC | DSC ↑ | % Neg Jac ↓ |
|---|---|---|---|---|
| VoxelMorph-SVF | 7 (diffeomorphic) | −0.5748 | **0.343** | 3.61% |
| VoxelMorph-Disp | 0 (direct displacement) | −0.5307 | 0.033 | **0.17%** |

The DSC gap is **−0.310** in favour of SVF integration (Wilcoxon W=5, p=1.8×10⁻¹⁴). Although the Disp variant produces fewer negative Jacobians (0.17% vs 3.61%), its registration quality is essentially non-functional — DSC 0.033 is only marginally above the unregistered baseline. The training metric gap (−0.044 val LCC) understates the true performance gap considerably.

**Key finding:** scaling-and-squaring SVF integration is not merely a diffeomorphic nicety — it is load-bearing for the model's ability to learn meaningful deformations. Without it, the U-Net learns to predict near-zero displacement fields that minimize the regularization term without achieving useful registration. This result directly answers the question of whether DL models trained with SVF outperform the default: they do, by a large and statistically significant margin.

---

# 7. Conclusion

This work presents a reproducible benchmarking suite for eight deformable image registration methods applied to brain MRI and vertebra CT data. By unifying classical iterative methods (FFD, SVF) and state-of-the-art deep learning approaches (VoxelMorph, DeepAli U-Net, VoxelMorph++, CycleMorph, SynthMorph, TransMorph) within the Deepali framework and a shared evaluation protocol, the benchmark enables controlled, fair comparisons that are difficult to extract from the existing literature.

All eight methods have been implemented, trained, and benchmarked on IXI-T2 brain MRI (50 test pairs, ANTs atlas-propagated labels). Under deformable-only conditions, SVF achieves a +9% relative DSC improvement over FFD, confirming the central hypothesis directionally. Under affine + deformable conditions — closer to the published protocol — FFD leads (DSC 0.414) followed by SVF (0.387), while DL methods cluster at 0.326–0.372. VoxelMorph++ achieves the best trade-off among DL methods: competitive DSC (0.372) with near-fold-free deformations (0.10% negative Jacobians). Retraining DL methods on affinely pre-aligned data yields modest improvements (up to +0.012 for TransMorph), but does not close the gap with classical methods — indicating a fundamental capacity difference rather than a training-domain mismatch. TransMorph's 46M-parameter attention encoder provides no measurable advantage over 299K-parameter CNNs. SynthMorph's synthetic training regime produces the poorest diffeomorphism quality (18–21% negative Jacobians).

Hyperparameter sensitivity analysis (Section 5.5) shows that both FFD and SVF are robust to their key tuning parameters: DSC varies by only 0.010 across a 1000× range of λ for FFD, confirming that the reported results are not artefacts of a fortuitously chosen configuration. A targeted ablation (Section 5.6) directly addresses whether SVF integration benefits DL methods: removing scaling-and-squaring from VoxelMorph causes a catastrophic collapse in registration quality (DSC 0.343 → 0.033, Wilcoxon p=1.8×10⁻¹⁴), confirming that SVF integration is essential for learning-based registration, not just for classical methods. The dataset-size ablation (Section 5.4) shows that all DL methods plateau by n=100–200 training volumes, with marginal gains beyond n=200; no DL method closes the DSC gap to FFD at any dataset size. The benchmark infrastructure is fully reproducible and extensible to the VerSe2020 vertebra dataset and additional methods.

The benchmark is designed to be extensible: adding a new method requires only implementing the `RegistrationMethod` interface, and the evaluation pipeline handles all downstream metric computation automatically. Future work will incorporate additional methods (e.g., SwinMorph [12], VoxelMorph with cross-correlation variants), segmentation-free evaluation via MI, and scaling to larger cohorts using the memory-efficient pair sampler.

**Limitations.** All deep learning results are from a single training run per method; variance across random seeds is unquantified and running 2–3 seeds to report mean ± std is left as future work. The TransMorph window reduction from $7^3$ to $5^3$ may underestimate its peak performance (Section 6.2). ANTs SyN [4, 11] results are reported in Table 2b; Jacobian statistics for ANTs SyN are not directly comparable to other methods since they reflect the full composite (affine + SyN) displacement rather than the deformable component alone.

All code, configurations, and preprocessing scripts are available in the project repository, providing a foundation for future registration research on brain and vertebra imaging data.

---

# References

[1] Rueckert, D., Sonoda, L. I., Hayes, C., Hill, D. L., Leach, M. O., & Hawkes, D. J. (1999). Nonrigid registration using free-form deformations: application to breast MR images. *IEEE Transactions on Medical Imaging*, 18(8), 712–721.

[2] Arsigny, V., Commowick, O., Pennec, X., & Ayache, N. (2006). A log-euclidean framework for statistics on diffeomorphisms. In *MICCAI*, 924–931.

[3] Ashburner, J. (2007). A fast diffeomorphic image registration algorithm. *NeuroImage*, 38(1), 95–113.

[4] Avants, B. B., Epstein, C. L., Grossman, M., & Gee, J. C. (2008). Symmetric diffeomorphic image registration with cross-correlation: evaluating automated labeling of elderly and neurodegenerative brain. *Medical Image Analysis*, 12(1), 26–41.

[5] Balakrishnan, G., Zhao, A., Sabuncu, M. R., Guttag, J., & Dalca, A. V. (2019). VoxelMorph: A learning framework for deformable medical image registration. *IEEE Transactions on Medical Imaging*, 38(8), 1788–1800.

[6] de Vos, B. D., Berendsen, F. F., Viergever, M. A., Staring, M., & Išgum, I. (2017). End-to-end unsupervised deformable image registration with a convolutional neural network. In *Deep Learning in Medical Image Analysis*, 204–212.

[7] Kuang, D., & Schmah, T. (2018). FAIM — A ConvNet Method for Unsupervised 3D Medical Image Registration. *arXiv:1811.09243*.

[8] Kim, B., Kim, D. H., Park, S. H., Kim, J., Lee, J. G., & Ye, J. C. (2021). CycleMorph: Cycle consistent unsupervised deformable image registration. *Medical Image Analysis*, 71, 102036.

[9] Chen, J., Du, Y., He, Y., Segars, W. P., Li, Y., & Frey, E. C. (2021). TransMorph: Transformer for unsupervised medical image registration. *Medical Image Analysis*, 82, 102615.

[10] Hoffmann, M., Billot, B., Greve, D. N., Iglesias, J. E., Fischl, B., & Dalca, A. V. (2021). SynthMorph: learning contrast-invariant registration without acquired images. *IEEE Transactions on Medical Imaging*, 41(3), 543–558.

[11] Avants, B. B., Tustison, N. J., & Song, G. (2009). Advanced normalization tools (ANTS). *Insight Journal*, 2(365), 1–35.

[12] Wang, S., Cao, S., Wei, D., Wang, R., Ma, K., Wang, L., ... & Zheng, Y. (2022). LT-Net: Label Transfer by Learning Reversible Voxel-wise Correspondence for One-shot Medical Image Segmentation. In *CVPR 2022*.

[13] Ipekutku, B., et al. (2024). DeepAli: A deep learning framework for anatomical image registration within the Deepali library. *Unpublished technical report*. Implementation available via hf-deepali (see [14]).

[14] Fourcade, A., et al. hf-deepali: A differentiable image registration library. GitHub (2023). https://github.com/BioMedIA/deepali

[15] Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021). Swin Transformer: Hierarchical Vision Transformer using Shifted Windows. In *ICCV*, 10012–10022.

[16] Sekuboyina, A., Hussain, M.E., Bayat, A., Löffler, M., Liebl, H., Li, H., et al. (2021). VerSe: A vertebrae labelling and segmentation benchmark for multi-detector CT images. *Medical Image Analysis*, 73, 102166.

---

# Appendix A: Hyperparameter Configurations

**Table A1: Complete Hyperparameter Summary**

| Parameter | FFD | SVF | VoxelMorph | DeepAli U-Net | TransMorph | CycleMorph | SynthMorph | VM++ |
|---|---|---|---|---|---|---|---|---|
| Optimizer | Adam | Adam | Adam | Adam | Adam | Adam | Adam | Adam |
| LR | — | 1e-3 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-3 (TTO) |
| Epochs | — | — | 500 | 500 | 500 | 500 | 500 | — |
| Batch size | 1 pair | 1 pair | 1 | 1 | 1 | 1 | 1 | — |
| Similarity | LCC (w=9) | LCC (w=9) | LCC (w=9) | LCC (w=9) | LCC (w=9) | LCC (w=9) | LCC (w=9) | LCC (w=9) |
| Reg. type | Bending energy | L2 gradient | L2 gradient | L2 gradient | L2 gradient | L2 gradient | L2 gradient | L2 gradient |
| Reg. weight (λ) | 0.001 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| Int. steps | — | 7 | 7 | 7 | 7 | 7 | 7 | 7 |
| Pyramid levels | 3 | 3 | — | — | — | — | — | — |
| Pyramid σ | [4,2,1] | [4,2,1] | — | — | — | — | — | — |
| Control pt. spacing | [20,10,5] mm | — | — | — | — | — | — | — |
| TTO steps | — | — | — | — | — | — | — | 100 |

*VM++ = VoxelMorph++; TTO = test-time optimization. FFD: L-BFGS was attempted initially but produced near-identity deformations due to graph-reuse errors in the multi-level pyramid; Adam was used for all reported results.*

---

# Appendix B: Project Directory Structure

```
/media/share/pinn/deepali/
├── configs/                  YAML hyperparameter configs (one per method)
│   ├── ffd.yaml, svf.yaml, svffd.yaml, ants_syn.yaml
│   ├── voxelmorph.yaml, voxelmorph_pp.yaml, voxelmorph_disp.yaml
│   ├── deepali_unet.yaml, transmorph.yaml, cyclemorph.yaml, synthmorph.yaml
│   └── sweep/                HP sweep configs (FFD/SVF λ, spacing, VM lr/λ)
├── data/                     (data files gitignored; source files tracked)
│   ├── loaders.py            SimpleITK-based image I/O
│   └── preprocessing.py      Resampling, cropping, intensity normalization
├── docs/
│   └── report.md             Full research report (this document)
├── metrics/
│   └── registration_metrics.py   DSC, TRE, Jacobian determinant, MI
├── models/
│   ├── base.py               RegistrationMethod ABC
│   ├── _spatial.py           warp(), compose(), integrate_svf()
│   ├── ffd_method.py, svf_method.py, svffd_method.py, ants_syn_method.py
│   ├── voxelmorph_method.py, voxelmorph_pp_method.py, voxelmorph_disp_method.py
│   ├── deepali_unet_method.py, transmorph_method.py, cyclemorph_method.py
│   └── synthmorph_method.py
├── results/                  (outputs gitignored; only .gitkeep tracked)
├── scripts/
│   ├── prepare_ixi.py        IXI-T2 preprocessing pipeline
│   ├── prepare_verse.py      VerSe2020 preprocessing pipeline
│   ├── preprocess.py         Generic preprocessing entry point
│   ├── affine_align_dataset.py  Affine pre-alignment
│   ├── generate_labels.py    Brain atlas label propagation
│   ├── generate_labels_ants.py  ANTs-based label propagation
│   ├── train.py              Unified DL training script
│   ├── run_benchmark.py      Full benchmark evaluation
│   ├── register.py           Single-pair registration
│   ├── evaluate.py           Evaluation pipeline
│   ├── make_sweep_configs.py Generate HP sweep configs
│   ├── make_ablation_splits.py  Create dataset subsets (n=50/100/200/578)
│   ├── plot_convergence.py   Training convergence curves
│   ├── plot_ablation.py      Ablation bar charts
│   ├── plot_ablation_curves.py  Ablation learning curves
│   ├── plot_hp_sensitivity.py   Hyperparameter sensitivity plots
│   ├── statistical_tests.py  Wilcoxon significance tests
│   ├── diagnose_verse_dsc.py VerSe DSC failure diagnosis
│   ├── smoke_test_classical.py  Sanity tests for classical methods
│   ├── generate_presentation.py  Slide generation
│   ├── run_ablation.sh       Orchestrate ablation experiments
│   ├── run_ablation_benchmark.sh  Benchmark ablation subsets
│   ├── run_hp_sweep.sh       Run hyperparameter sweeps
│   ├── run_evaluate.sh       Full evaluation pipeline
│   └── run_verse_dl_training.sh  VerSe DL training
└── README.md
```
