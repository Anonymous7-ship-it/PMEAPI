# PMEAPI: Probabilistic Multi-Evidence Adversarial Patch Inference

**A Three-Stage Hybrid Defense Against Adversarial Patch Attacks on ImageNette Using ResNet-50**

PMEAPI (Probabilistic Multi-Evidence Adversarial Patch Inference) is a hybrid adversarial defense framework that combines **ORB keypoint density, feature-squeezing divergence, and Grad-CAM activation concentration** to detect and mitigate adversarial patch attacks.

Unlike conventional binary detection cascades, PMEAPI employs **probabilistic evidence fusion and posterior-guided soft masking** to determine the extent of image intervention. It uses Beta likelihood calibration and log-likelihood-ratio fusion to estimate the probability of an adversarial patch, without retraining the underlying classification model.

On the reported ImageNette evaluation (1,000 paired images), PMEAPI achieves **93.3% recovered accuracy at a 0.2% false-positive rate (FPR)**.

---

## Table of Contents

* [Overview](#overview)
* [Key Features](#key-features)
* [Architecture](#architecture)
* [Experimental Results](#experimental-results)
* [Installation](#installation)
* [Quick Start](#quick-start)
* [Project Structure](#project-structure)
* [Configuration](#configuration)
* [Evaluation Metrics](#evaluation-metrics)
* [Experimental Methodology](#experimental-methodology)
* [Limitations](#limitations)
* [References](#references)

---

## Overview

Adversarial patches are localized image perturbations designed to manipulate the predictions of deep neural networks. Unlike distributed adversarial noise, patches can remain effective when applied to a relatively small region of an image.

PMEAPI investigates a multi-evidence defense strategy that combines three complementary detection signals:

1. **ORB keypoint density:** Identifies spatial concentrations of local image features that may indicate an adversarial patch.
2. **Feature squeezing:** Measures prediction divergence between the original image and its feature-squeezed counterpart.
3. **Grad-CAM concentration:** Uses class activation maps to identify concentrated regions of model attention.

The framework combines these signals using probabilistic calibration and log-likelihood-ratio fusion. The resulting posterior probability controls the degree of image masking before reclassification.

The implementation supports both a conventional binary-cascade pipeline and the probabilistic PMEAPI variant, allowing direct experimental comparison.

## Key Features

* **Multi-evidence detection:** Combines ORB, feature squeezing, and Grad-CAM signals.
* **Probabilistic fusion:** Uses Beta likelihood calibration and log-likelihood-ratio fusion to estimate patch probability.
* **Posterior-guided masking:** Adjusts masking intensity according to the estimated probability of an adversarial patch.
* **No classifier retraining:** Uses a pretrained ResNet-50 without updating its classification weights.
* **Comparative evaluation:** Includes JPEG compression, feature squeezing, Grad-CAM, a binary hybrid pipeline, and PatchCleanser.
* **Ablation studies:** Evaluates the contribution of individual sensors and their combinations.
* **Adaptive attack evaluation:** Includes experiments targeting both the binary cascade and the probabilistic defense.
* **Statistical analysis:** Supports bootstrap confidence intervals and statistical significance testing.
* **Reproducible experiments:** Stores intermediate results, model checkpoints, calibration parameters, and generated figures.

## Architecture

### 1. Binary Hybrid Pipeline

The conventional hybrid pipeline uses three sequential stages.

```text
                 Input Image
                      |
                      v
          Stage 1: ORB Detection
                      |
           +----------+----------+
           |                     |
      No cluster             Cluster found
           |                     |
           v                     v
     Normal inference    Stage 2: Feature Squeezing
                                 |
                      +----------+----------+
                      |                     |
                 Below threshold       Above threshold
                      |                     |
                      v                     v
               Normal inference    Stage 3: Grad-CAM
                                            |
                                            v
                                  Localization and masking
                                            |
                                            v
                                      Reclassification
```

Each stage applies a predefined decision rule. Images that satisfy the relevant detection criteria proceed to subsequent stages.

### 2. PMEAPI: Probabilistic Fusion

PMEAPI replaces hard binary evidence fusion with a probabilistic formulation.

```text
                  Input Image
                       |
                       v
          +------------+------------+
          |            |            |
          v            v            v
         ORB           FS          Grad-CAM
       Density      Divergence    Concentration
          |            |            |
          +------------+------------+
                       |
                       v
             Continuous Sensor Scores
             (s_ORB, s_FS, s_GC)
                       |
                       v
             Beta Likelihood Calibration
                       |
                       v
            Log-Likelihood-Ratio Fusion
                       |
                       v
             Posterior Probability
                P(patch | evidence)
                       |
                       v
              Posterior-Guided Masking
                       |
                       v
              ResNet-50 Reclassification
                       |
                       v
                 Final Prediction
```

The posterior probability determines the masking strategy:

| Posterior probability          | Intervention                    |
| ------------------------------ | ------------------------------- |
| Below the configured threshold | No masking                      |
| Between the threshold and 0.9  | Posterior-weighted soft masking |
| At least 0.9                   | Hard masking                    |

For the soft-masking regime, the blending coefficient is determined by the posterior probability:

$$
I_{\mathrm{out}}=(1-\alpha)I_{\mathrm{original}}+
\alpha I_{\mathrm{masked}},
$$

where \(\alpha=P(\text{patch}\mid\text{evidence})\).

This formulation allows the defense to adjust its intervention continuously rather than relying exclusively on binary decisions.

## Experimental Results

The following results are from the reported evaluation on 1,000 paired ImageNette test images using ResNet-50.

| Method                           | Clean accuracy | Attack success rate | Recovered accuracy |      FPR |
| -------------------------------- | -------------: | ------------------: | -----------------: | -------: |
| No defense                       |          99.8% |               89.7% |              10.3% |     0.0% |
| JPEG compression                 |          99.8% |               45.1% |              54.9% |     0.2% |
| Feature squeezing                |          90.6% |               18.8% |              81.2% |     9.4% |
| Grad-CAM only                    |          96.5% |                2.1% |              97.9% |     3.5% |
| Hybrid pipeline (binary cascade) |          99.5% |               13.6% |              86.4% |     0.5% |
| PatchCleanser (k=2)              |          99.6% |               34.5% |              65.5% |     0.4% |
| **PMEAPI (ours)**                |      **99.8%** |            **6.7%** |          **93.3%** | **0.2%** |

**Reported PMEAPI results:**

* Recovered accuracy: **93.3%**
* Attack success rate: **6.7%**
* False-positive rate: **0.2%**
* Clean accuracy: **99.8%**

Grad-CAM alone achieves higher recovered accuracy in this evaluation, while PMEAPI has a lower reported false-positive rate. These results illustrate the trade-off between recovery performance and the frequency of unnecessary interventions.

The figures above are point estimates. Consult the accompanying evaluation outputs for the corresponding confidence intervals and statistical analyses.

## Installation

### Requirements

* macOS or Linux
* Python 3.10 or later (Python 3.11 is recommended)
* `uv` package manager
* JupyterLab
* PyTorch
* Apple Silicon MPS support (optional)

### 1. Install uv

On macOS or Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart your terminal if necessary.

### 2. Clone the repository

```bash
git clone https://github.com/Anonymous7-ship-it/PMEAPI-SATML27.git

cd PMEAPI-SATML27
```

### 3. Create the virtual environment

```bash
uv venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
uv pip install -r requirements.txt
```

### 5. Verify PyTorch and hardware acceleration

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('MPS available:', torch.backends.mps.is_available()); print('CUDA available:', torch.cuda.is_available())"
```

On Apple Silicon, MPS may be available for supported PyTorch operations.

### 6. Launch JupyterLab

```bash
jupyter lab
```

Open the notebooks in the repository to execute the experiments.


## Project Structure

```text
PMEAPI-SATML27/
│
├── main_pipeline.ipynb
├── pmeapi.ipynb
├── ablation_sensors.ipynb
├── adaptive_attack.ipynb
├── sweep_patchcleanser.ipynb
├── final_figures.ipynb
├── stat_rigor_pareto_analysis.ipynb
│
├── requirements.txt
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── model.py
│   ├── attack.py
│   ├── classical.py
│   ├── feature_squeeze.py
│   ├── gradcam_defense.py
│   ├── probabilistic_fusion.py
│   ├── pipeline.py
│   ├── patchcleanser_baseline.py
│   ├── patch_size_sweep.py
│   ├── ablation.py
│   ├── adaptive_attack.py
│   ├── adaptive_attack_pmeapi.py
│   ├── generate_final_figures.py
│   ├── generate_supporting_figures.py
│   ├── evaluate.py
│   └── stats.py
│
├── data/
│   └── ImageNette/
│
└── results/
    ├── patches/
    ├── checkpoints/
    ├── plots/
    └── gradcam_examples/
```

### Core Modules

| Module                      | Description                                                      |
| --------------------------- | ---------------------------------------------------------------- |
| `config.py`                 | Central configuration for experimental parameters and thresholds |
| `data_loader.py`            | ImageNette download, loading, and preprocessing                  |
| `model.py`                  | ResNet-50 wrapper and ImageNette class mapping                   |
| `attack.py`                 | Adversarial patch generation based on Brown et al.               |
| `classical.py`              | ORB, SIFT, and AKAZE keypoint detection                          |
| `feature_squeeze.py`        | Feature-squeezing transformations and divergence-based detection |
| `gradcam_defense.py`        | Grad-CAM generation, localization, and masking                   |
| `probabilistic_fusion.py`   | Beta calibration and posterior evidence fusion                   |
| `pipeline.py`               | Integrated defense pipeline and comparative evaluation           |
| `patchcleanser_baseline.py` | PatchCleanser baseline evaluation                                |
| `patch_size_sweep.py`       | Patch-size sensitivity experiments                               |
| `ablation.py`               | Sensor-subset ablation experiments                               |
| `adaptive_attack.py`        | Adaptive attacks against the binary cascade                      |
| `adaptive_attack_pmeapi.py` | Adaptive attacks targeting PMEAPI                                |
| `evaluate.py`               | Evaluation metrics, plots, tables, and statistical tests         |
| `stats.py`                  | Bootstrap confidence intervals and statistical tests             |

## Configuration

The principal experimental settings are defined in `src/config.py`.

| Parameter           |  Value | Description                                                    |
| ------------------- | -----: | -------------------------------------------------------------- |
| `PATCH_RATIO`       | `0.40` | Adversarial patch size as a fraction of image dimensions       |
| `TARGET_CLASS`      |    `3` | ImageNette target class (chainsaw)                             |
| `PATCH_STEPS`       | `1000` | Number of patch optimization iterations                        |
| `PATCH_LR`          |  `0.1` | Patch optimizer learning rate                                  |
| `GRID_CELLS`        |   `32` | Spatial grid resolution for keypoint-density analysis          |
| `FS_BIT_DEPTH`      |    `2` | Feature-squeezing bit depth                                    |
| `FS_MAX_FPR`        | `0.10` | Maximum target FPR for feature-squeezing threshold calibration |
| `GRADCAM_THRESH`    | `0.15` | Grad-CAM activation threshold                                  |
| `PMEAPI_TARGET_FPR` | `0.01` | Target FPR used for PMEAPI threshold tuning                    |
| `EVAL_TEST_N`       | `1000` | Number of test images used in the reported evaluation          |

The values above describe the reported configuration. Other experimental settings, including random seeds and calibration splits, should be taken directly from the configuration and experiment outputs.

## Evaluation Metrics

PMEAPI is evaluated using four principal metrics.

| Metric                        | Definition                                                                          |
| ----------------------------- | ----------------------------------------------------------------------------------- |
| **Clean accuracy**            | Proportion of unmodified images correctly classified by the defended model          |
| **Attack success rate (ASR)** | Proportion of eligible patched images for which the attack causes misclassification |
| **Recovered accuracy**        | Proportion of patched images correctly classified after applying the defense        |
| **False-positive rate (FPR)** | Proportion of clean images incorrectly identified as adversarial                    |

Recovered accuracy and attack success rate should be interpreted together, with attention to the evaluation protocol and the set of eligible images.

## Experimental Methodology

The repository includes the following experimental components.

### Adversarial Patch Generation

The patch-generation implementation follows the adversarial patch methodology introduced by Brown et al. The configured target class is ImageNette class 3, corresponding to chainsaw.

### Sensor Calibration

ORB keypoint density, feature-squeezing divergence, and Grad-CAM concentration are used as evidence sources. The probabilistic pipeline calibrates the sensor scores on a held-out split before combining their likelihood contributions.

### Probabilistic Evidence Fusion

PMEAPI estimates the posterior probability of a patch from calibrated sensor evidence using log-likelihood-ratio fusion. The resulting posterior controls the masking intervention.

### Ablation Studies

The sensor-subset ablation experiments investigate how individual evidence sources and their combinations affect detection and recovery performance.

### Adaptive Attack Evaluation

Two separate notebooks evaluate attacks against the binary cascade and the probabilistic PMEAPI variant. These experiments are intended to examine the behavior of the defense when the attacker accounts for its detection and masking mechanisms.

### Baseline Comparison

The evaluation includes JPEG compression, feature squeezing, Grad-CAM-only defense, the binary hybrid pipeline, and PatchCleanser.

### Statistical Analysis

The repository provides bootstrap confidence intervals, statistical tests, and Pareto analyses to examine performance differences and trade-offs. Refer to the generated outputs for the precise statistical results.


## References

1. Brown, T., Mané, D., Roy, A., Abadi, M., & Gilmer, J. (2017). *Adversarial Patch*. arXiv:1712.09665. https://arxiv.org/abs/1712.09665

2. Xu, W., Evans, D., & Qi, Y. (2018). *Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks*. Network and Distributed System Security Symposium (NDSS).

3. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. Proceedings of the IEEE International Conference on Computer Vision (ICCV).

4. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR).

5. Lowe, D. G. (2004). *Distinctive Image Features from Scale-Invariant Keypoints*. International Journal of Computer Vision, 60(2), 91–110.

6. Alcantarilla, P. F., Bartoli, A., & Davison, A. J. (2012). *KAZE Features*. European Conference on Computer Vision (ECCV).

7. Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011). *ORB: An Efficient Alternative to SIFT or SURF*. Proceedings of the IEEE International Conference on Computer Vision (ICCV).

8. Xiang, C., et al. (2022). *PatchCleanser: Certifiably Robust Defense against Adversarial Patches for Any Image Classifier*. USENIX Security Symposium.

---

**Repository:** [PMEAPI-SATML27](https://github.com/Anonymous7-ship-it/PMEAPI-SATML27)

**Project:** Probabilistic Multi-Evidence Adversarial Patch Inference (PMEAPI)
