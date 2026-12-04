<div align="center">

# Differential-MoE

**Differential Attention and Mixture-of-Experts in a Compute-Matched Ablation**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.6-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-159-brightgreen.svg)](tests/)

</div>

## Table of Contents

1. [Introduction](#1-introduction)
2. [Model Summary](#2-model-summary)
3. [Evaluation Results](#3-evaluation-results)
4. [Getting Started](#4-getting-started)
5. [Repository Structure](#5-repository-structure)
6. [References](#6-references)
7. [License](#7-license)

## 1. Introduction

Differential-MoE measures what two architectural changes contribute to a decoder-only language model: **differential attention** and a **sparse mixture-of-experts (MoE) feed-forward network**. The study is a 2×2 ablation, {standard, differential} attention × {dense, MoE} FFN. Every cell is trained from scratch on identical data with matched active parameters and scored on byte-identical test windows.

Beyond aggregate loss, the evaluation inspects the mechanisms themselves: attention entropy and negative mass, NLL by context position, λ dynamics, routing balance and expert specialization.

<p align="center">
  <img src="assets/fig_architecture.png" width="85%" alt="Differential-MoE architecture">
</p>

## 2. Model Summary

| Tier | Cells | Active Params | Total Params (MoE) | Geometry | Context | Training Data | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| S | 4 | 209M | 379M | 768d × 14L | 512 | BabyLM, 190M tokens per run | Complete |
| L | 6 | 0.78B | 2.03B | 1536d × 24L | 4,096 | SlimPajama, 10B-token budget | Diff-MoE trained to 0.82B tokens |

**Shared design.** RoPE, pre-norm blocks, SwiGLU experts, and the first two layers kept dense in MoE cells. Differential attention uses half the heads at twice the head dimension, so both attention variants cost 4d² parameters per layer. MoE expert width is the dense width divided by top-k, so active FFN compute is unchanged.

**S tier.** RMSNorm, tied embeddings, cl100k vocabulary (100,352 entries after padding), 6 experts with top-2 routing.

**L tier.** Adds Derf normalization, Block Attention Residuals, Exclusive Self Attention (XSA), document masking, untied embeddings and a 32K byte-level BPE vocabulary. It also adds a Stable LatentMoE FFN column (20 experts, top-4, latent width 768). Training uses FSDP2 on 1 to 4 GPUs. Each feature is a config flag, and the `ModelConfig` defaults reproduce the S tier.

## 3. Evaluation Results

### 3.1 S Tier

| Model | Attention | FFN | Test NLL ↓ | Bits/Byte ↓ | BLiMP ↑ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Dense | standard | dense | 3.052 | 1.131 | 70.50 |
| Diff-Dense | differential | dense | 3.024 | 1.120 | 70.62 |
| MoE | standard | MoE top-2 | **2.923** | **1.083** | **71.39** |
| Diff-MoE | differential | MoE top-2 | 2.963 | 1.098 | 71.14 |

<sub>Test NLL in nats per token on the held-out BabyLM test split. BLiMP is accuracy (%) over 67 minimal-pair paradigms.</sub>

- MoE improves test NLL by 0.129 nats over the dense baseline at equal active compute and wins on 96% of test windows.
- Differential attention improves test NLL by 0.028 nats at a 3.9% throughput cost.
- The differential gain is near zero at position 0 and grows along the context (r = −0.88). λ tracks the share of negative attention mass (r ≈ 0.98).
- The two effects are sub-additive: Diff-MoE recovers 56% of the sum of the individual gains. It beats MoE on 5 of 6 domains and loses on CHILDES (child-directed speech).

<p align="center">
  <img src="assets/fig_s_results.png" width="100%" alt="S-tier validation NLL and test NLL difference by context position">
</p>

<sub>(b) uses a 3-bucket moving average over 16-token buckets; r is the correlation between position and the unsmoothed difference.</sub>

> [!NOTE]
> Each S-tier cell was trained with one seed. A paired bootstrap rules out test-set sampling error. Seed-to-seed variance is not measured.

### 3.2 L Tier

`l_diffmoe` (2.03B total, 0.78B active parameters) trained for 1,560 steps (0.82B tokens) on 2× RTX A6000. The final checkpoint is step 1500, which has the best validation NLL (5.272). Results on the SlimPajama test split (224 windows × 4,096 tokens):

| Metric | Step 1000 | Step 1500 (final) |
| :--- | :---: | :---: |
| NLL | 6.018 | **5.297** |
| Perplexity | 411 | **200** |
| Bits per byte | 2.331 | **2.052** |
| Top-1 accuracy | 14.3% | **19.3%** |
| BLiMP | 57.6% | **61.7%** |

<details>
<summary>Final checkpoint by source</summary>

| Source | NLL | Bits/Byte | Top-1 |
| :--- | :---: | :---: | :---: |
| ArXiv | 4.396 | 2.009 | 25.1% |
| GitHub | 5.149 | 2.082 | 22.7% |
| StackExchange | 5.291 | 2.155 | 20.4% |
| C4 | 5.323 | 1.766 | 18.7% |
| CommonCrawl | 5.328 | 1.847 | 19.6% |
| Book | 5.442 | 2.051 | 17.4% |
| Wikipedia | 6.153 | 2.558 | 11.4% |
| **All** | **5.297** | **2.052** | **19.3%** |

</details>

Step 1500 beats step 1000 on every test window (source-clustered 95% CI of the difference: [−0.758, −0.684] nats), and calibration is good (ECE 0.007). Routing stays balanced (max/mean expert load 1.24, no collapsed experts), λ varies smoothly with depth, and NLL falls 0.30 nats from the first 512 tokens of a document to the second half of the window. Throughput reached 13.4k tok/s on 2 GPUs (22.9% MFU).

<p align="center">
  <img src="eval_reports/l_tier/training_loss.png" width="80%" alt="L-tier training loss and validation NLL">
</p>

The analysis also found three defects:

| Issue | Cause | Remedy |
| :--- | :--- | :--- |
| Attention in layers 0 and 1 is uniform (entropy 7.384 nats, the uniform value) | The std-0.02 embedding never grows, and Derf, unlike RMSNorm, does not rescale it. Layer-0 logits differ across keys by about 5e-4. | `model.embed_scale`, `model.norm_alpha_init_attn` |
| Pre-clip gradient norm above 10⁶ on 12% of steps | A single Derf `shift` scalar carries up to two-thirds of the squared norm, and global clipping shrinks every other update with it. | `train.clip_scalars_separately` |
| Bits per byte over-reported (1.650 instead of 2.052) | Bytes per token were measured on CommonCrawl text only. | Fixed in [#8](https://github.com/ramprasathk07/Differential-MOE/pull/8) |

The remedies are merged and disabled by default. The validation plan (a three-arm A/B: current, fixed, RMSNorm control) is in [`configs/l_tier.md`](configs/l_tier.md#before-the-next-full-run-the-derf-ab). Every chart behind these results, with an explanation of what it shows, is in [`eval_reports/`](eval_reports/).

## 4. Getting Started

### 4.1 Installation

```bash
git clone https://github.com/ramprasathk07/Differential-MOE.git
cd Differential-MOE
pip install -r requirements.txt
pytest tests/
```

Copy `.env.example` to `.env` and set `HF_TOKEN` for dataset streaming. Weights & Biases and MLflow settings are optional.

### 4.2 S Tier (BabyLM, single GPU or Kaggle 2× T4)

```bash
python -m src.data.prepare --tokenizer hf:Xenova/gpt-4 --out_dir data_s --track strict
python -m src.train --config configs/s_moe.yaml --data_dir data_s
```

### 4.3 L Tier (SlimPajama, 1 to 4 × 48 GB GPUs)

```bash
python -m src.data.prepare_hf --config configs/l_base.yaml
python -m src.train --config configs/l_diffmoe.yaml --gpus 0,1,2,3
```

Any architecture feature can be switched per run without a new config:

```bash
python -m src.train --config configs/l_diffmoe.yaml --gpus 0,1 \
    --override run_name=l_diffmoe_no_xsa --override model.xsa=false
```

See [`configs/l_tier.md`](configs/l_tier.md) for tokenizer training, memory planning, resuming and logging.

### 4.4 Evaluation

```bash
python scripts/eval_l.py --runs checkpoints/l_diffmoe --data_dir data_l \
    --suite core position attention blimp
```

`eval_l.py` runs on a single 12 GB GPU or on CPU. See [`scripts/`](scripts/) for the full evaluation suite.

## 5. Repository Structure

```
Differential-MOE/
├── configs/        Experiment configs for every tier and cell, plus run guides
├── src/
│   ├── model/      Attention, MoE, residual streams, transformer
│   ├── data/       Tokenizers and corpus preparation
│   ├── train.py    Trainer (single GPU, DDP, FSDP2)
│   └── eval.py     Validation metrics
├── scripts/        Evaluation, figures, profiling and GPU checks
├── tests/          Unit and integration tests
├── notebooks/      Kaggle training notebooks
├── eval_reports/   Evaluation charts and what they show
└── assets/         README figures
```

Each directory has its own README with details.

## 6. References

- Ye et al. *Differential Transformer.* 2024. [arXiv:2410.05258](https://arxiv.org/abs/2410.05258)
- Zhu, Chen, He, LeCun, Liu. *Transformers without Normalization.* 2025. [arXiv:2503.10622](https://arxiv.org/abs/2503.10622)
- Kimi Team. *Attention Residuals.* 2026.
- DeepSeek-AI. *mHC: Manifold-Constrained Hyper-Connections.* 2025.
- DeepSeek-AI. *DeepSeek-V2* and *DeepSeek-V3* Technical Reports. 2024.
- Fedus, Zoph, Shazeer. *Switch Transformers.* 2021.
- Zoph et al. *ST-MoE: Designing Stable and Transferable Sparse Expert Models.* 2022.
- Charpentier et al. *The BabyLM Challenge.*
- Soboleva et al. *SlimPajama.* 2023.

## 7. License

This project is released under the [MIT License](LICENSE).
