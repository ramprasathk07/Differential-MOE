# Evaluation Reports

The charts behind the results in the [main README](../README.md). Each section covers what a chart measures, how to read it, and what it shows about the training run.

| Folder | Run | Contents |
| :--- | :--- | :--- |
| [`s_tier/`](s_tier/) | 2×2 ablation on BabyLM: Dense, Diff-Dense, MoE and Diff-MoE | 8 charts |
| [`l_tier/`](l_tier/) | `l_diffmoe` scale-up on SlimPajama, run 1 (stopped at step 1,560) | 16 charts and the architecture diagram |

**Conventions.** NLL is in nats per token (natural log), and lower is better. "Step" means an optimizer step. Δ is a cell minus its baseline, so a negative Δ means the cell is better. Every cell was trained with a single seed.

## Contents

- [S Tier: 2×2 Ablation on BabyLM](#s-tier-22-ablation-on-babylm)
  - [S1. Validation NLL](#s1-validation-nll) · [S2. Training Loss](#s2-training-loss) · [S3. Difference from Dense](#s3-difference-from-dense) · [S4. Diff-MoE vs MoE](#s4-diff-moe-vs-moe)
  - [S5. Interaction](#s5-interaction) · [S6. Wall-Clock Time](#s6-wall-clock-time) · [S7. Test NLL by Domain](#s7-test-nll-by-domain) · [S8. Test NLL by Position](#s8-test-nll-by-position)
- [L Tier: `l_diffmoe` on SlimPajama](#l-tier-l_diffmoe-on-slimpajama)
  - Training health: [L1](#l1-parameter-budget) to [L9](#l9-throughput)
  - Defects: [L10](#l10-attention-entropy-by-layer) to [L16](#l16-bits-per-byte-correction)
- [Summary](#summary)
- [Regenerating the Figures](#regenerating-the-figures)

---

## S Tier: 2×2 Ablation on BabyLM

| Setting | Value |
| :--- | :--- |
| Cells | Dense, Diff-Dense, MoE, Diff-MoE |
| Model | 768d × 14L, 512-token context, cl100k vocabulary |
| Parameters | 209M active in every cell; the MoE cells store 379M (6 experts, top-2) |
| Training | 2,900 steps (about 190M tokens) on 2× T4, seed 42 and the same data order in every cell |

**Two evaluation sets.** Training-time validation reads the first 51,200 tokens of the validation split. These are all BNC spoken English. The slice is identical for every cell, so it is a fair way to track training, but it covers only one of the six domains. The test evaluation uses 3,200 windows (1.64M tokens) spread evenly over the 16.1M-token test split. It covers all six domains, uses identical windows for every cell and runs in fp32. The test numbers are the results; the validation curves show how each run got there.

| Cell | Test NLL | Δ vs Dense | Bits/Byte | BLiMP |
| :--- | :---: | :---: | :---: | :---: |
| Dense | 3.052 | | 1.131 | 70.50% |
| Diff-Dense | 3.024 | −0.028 | 1.120 | 70.62% |
| MoE | **2.923** | **−0.129** | **1.083** | **71.39%** |
| Diff-MoE | 2.963 | −0.088 | 1.098 | 71.14% |

### S1. Validation NLL

![Validation NLL](s_tier/validation_nll.png)

**What it shows.** NLL on the BNC validation slice, every 250 steps.

**What it confirms.** All four runs converge smoothly, with no divergence or plateau, and are still improving slowly at step 2,900. The final values are Dense 3.640, Diff-Dense 3.610, MoE 3.599 and Diff-MoE 3.582. The ranking on this slice puts Diff-MoE first, while the test set puts MoE first. [S4](#s4-diff-moe-vs-moe) and [S7](#s7-test-nll-by-domain) explain the difference.

### S2. Training Loss

![Training loss](s_tier/training_loss.png)

**What it shows.** Training cross-entropy at every logged step.

**What it confirms.** The bumps occur at the same steps in all four runs, because every cell reads the same batches in the same order. The gaps between the curves are therefore model differences, not data differences. The two MoE cells finish about 0.06 nats below the two dense cells, and no run diverges.

### S3. Difference from Dense

![Validation NLL difference from Dense](s_tier/delta_vs_dense.png)

**What it shows.** Validation NLL of each cell minus Dense at the same step.

**What it confirms.** MoE is ahead from the first evaluation and holds near −0.04 to the end. Diff-Dense starts 0.07 nats behind Dense, crosses below it near step 800 and ends at −0.029. Diff-MoE ends at −0.057. Each gap is stable over the last 1,500 steps, so it is not an artefact of a single checkpoint.

### S4. Diff-MoE vs MoE

![Validation NLL difference from MoE](s_tier/delta_vs_moe.png)

**What it shows.** Validation NLL of Diff-MoE minus MoE.

**What it confirms.** Diff-MoE starts 0.08 nats behind, crosses near step 1,200 and ends 0.017 ahead on validation. On the test set the order reverses: Diff-MoE is 0.041 behind MoE (2.963 against 2.923). [S7](#s7-test-nll-by-domain) shows that the whole reversal comes from one domain, CHILDES, which the validation slice does not contain.

### S5. Interaction

![Observed vs additive gain over Dense](s_tier/interaction.png)

**What it shows.** The single-factor gains over Dense (Diff-Dense and MoE), the combined cell (Diff-MoE) and, dashed, the sum of the two single-factor gains. The dashed line is where Diff-MoE would be if the two effects simply added.

**What it confirms.** At step 2,900 Diff-MoE reaches −0.057 against an additive prediction of −0.070. The shortfall is 0.012 nats, so the combination recovers 82% of the summed gains on validation. On the test set it recovers 56% (0.088 of 0.157 nats). The two mechanisms partly overlap, so results for the combined model should not assume they add.

### S6. Wall-Clock Time

![Validation NLL vs wall-clock time](s_tier/walltime.png)

**What it shows.** Validation NLL against training hours, using each cell's measured throughput on 2× T4.

| Cell | Tokens/s | vs Dense | Hours to step 2,900 |
| :--- | :---: | :---: | :---: |
| Dense | 6,944 | | 7.6 |
| Diff-Dense | 6,674 | −3.9% | 7.9 |
| MoE | 5,250 | −24.4% | 10.1 |
| Diff-MoE | 5,139 | −26.0% | 10.3 |

**What it confirms.** Differential attention costs little time. At 7.6 hours, when Dense finishes, Diff-Dense is already 0.027 nats below it. On this hardware, MoE's gain on the validation slice is mostly paid for by its slower steps: at 7.6 hours MoE is only 0.004 below Dense. The slice is BNC, the domain where MoE helps least, so this chart understates MoE. Its test gain (−0.129) is three times its validation gain.

### S7. Test NLL by Domain

![Test NLL by BabyLM domain](s_tier/domain_nll.png)

**What it shows.** Test NLL for each of the six BabyLM domains.

**What it confirms.** The gains are broad, not driven by a single domain:

- MoE beats Dense on all six domains, by 0.027 (Switchboard) to 0.201 (CHILDES).
- Diff-Dense beats Dense on all six, by 0.006 to 0.059.
- Diff-MoE beats MoE on five domains, by 0.003 to 0.022, and loses on CHILDES by 0.123. That one loss explains why MoE ranks first on test but not on validation.

### S8. Test NLL by Position

![Test NLL by position](s_tier/position.png)

**What it shows.** Left: test NLL in 16-token buckets across the 512-token window. Right: each cell minus Dense, with r, the correlation between position and the difference.

**What it confirms.** The gains have the shape each mechanism predicts:

- **Differential attention needs context.** Diff-Dense is level with Dense at the start of the window, and its gain grows to about −0.04 by the end (r = −0.88). This is the expected behaviour: subtracting a second attention map cancels attention noise, and that can only matter once there are earlier tokens to attend to.
- **MoE does not.** Its gain is −0.12 to −0.14 almost everywhere after the first few buckets (r = −0.40), consistent with a better per-token function.
- **Diff-MoE shows both.** It starts with part of the MoE gain and grows with position (r = −0.85).

> [!NOTE]
> Each cell is a single seed. A paired bootstrap over test windows puts the standard error near 0.002 nats, so test sampling noise does not explain any difference above, and MoE beats Dense on 96% of test windows. Seed-to-seed variance was not measured.

---

## L Tier: `l_diffmoe` on SlimPajama

<p align="center">
  <img src="l_tier/architecture.png" width="55%" alt="L-tier forward pass">
</p>

| Setting | Value |
| :--- | :--- |
| Model | 1536d × 24L, 4,096-token context, 32K byte-level BPE |
| Parameters | 2.026B stored, 780.7M active per token |
| Attention | Differential, 12 heads × 128, with XSA and document masking |
| FFN | MoE with 8 experts, top-2; layers 0 and 1 use a dense SwiGLU |
| Norm and residual | Derf (α initialised at 0.5) and Block AttnRes (8 blocks of 3 layers) |
| Optimisation | AdamW, 524,288 tokens per step, peak LR 3e-4 after 2,000 warmup steps, gradient clip 1.0 |
| Progress | 1,560 of 19,073 planned steps (0.82B of 10B tokens) on 2× RTX A6000. The run stopped inside the warmup. |

**Evaluation data.**

- **Validation:** 128 windows × 4,096 tokens (0.5M tokens) split across the seven SlimPajama sources, every 500 steps.
- **Test:** 224 windows × 4,096 tokens from held-out spans of every source.
- **Long-context test:** 47 test windows that each lie inside a single document.
- **BLiMP:** 67 paradigms, reported as the macro average.

The step-1000 and step-1500 checkpoints were evaluated. Step 1500 has the best validation NLL (5.272).

| Test metric | Step 1000 | Step 1500 |
| :--- | :---: | :---: |
| NLL | 6.018 | **5.297** |
| Perplexity | 411 | **200** |
| Bits per byte | 2.331 | **2.052** |
| Top-1 accuracy | 14.3% | **19.3%** |
| BLiMP | 57.6% | **61.7%** |

Step 1500 beats step 1000 on every test window. The 95% CI of the difference, resampling whole sources, is [−0.758, −0.684] nats. Calibration is good (ECE 0.007).

### Training Health

#### L1. Parameter Budget

![Parameter budget](l_tier/parameter_budget.png)

**What it shows.** Parameters by component, counted from the instantiated model: stored, and active for one token.

**What it confirms.** The model matches its configuration. Routed experts hold 1,661M of the 2,026M stored parameters, and 2 of 8 are active per token (415M). The rest is embedding 50.3M, output head 50.3M, attention 226.5M, dense FFN 37.7M and 0.6M of routers, norms, AttnRes queries and λ. That gives 780.7M active.

#### L2. λ Schedule and Derf

![λ_init by depth and point-wise norms](l_tier/lambda_init_and_norms.png)

**What it shows.** A design reference rather than a measurement. Left: the differential-attention initialisation λ_init = 0.8 − 0.6·exp(−0.3·ℓ), from 0.20 at layer 0 to 0.799 at layer 23. Right: Derf (erf) against DyT (tanh) at α = 0.5.

**Why it matters.** Near zero, Derf is linear: erf(0.5x) ≈ 0.56x. Unlike RMSNorm, it does not rescale small inputs to unit size. That property is behind the defect in [L11](#l11-activation-scale-by-layer).

#### L3. Training Loss and Validation NLL

![Training loss and validation NLL](l_tier/training_loss.png)

**What it shows.** Training loss (10-step mean), validation NLL at steps 500, 1000 and 1500, and the learning rate below.

**What it confirms.**

- **Correct initialisation.** Loss starts at 10.40, which is ln(32,768), the loss of a uniform prediction over the vocabulary.
- **Steady learning.** Loss reaches 5.19 by step 1,560. Validation NLL falls from 6.839 to 5.985 to 5.272.
- **Clean resumes.** The run was resumed at step 50 and at step 100, when it moved from 1 GPU to 2. The curve is continuous across both, and 175 of 176 logged losses in the W&B history match the trainer's own metrics file exactly.
- **The whole run sits inside the linear warmup** (lower panel), so the learning rate was still rising when it stopped.

There are three loss spikes: at step 650 (6.54 to 6.84), step 1200 (5.67 to 6.02) and step 1470 (5.39 to 5.73). Each recovers within a few dozen steps. Their cause is in [L14](#l14-gradient-norm) and [L15](#l15-gradient-attribution).

#### L4. Loss by Source

![Loss by source](l_tier/loss_by_source.png)

**What it shows.** Left: training loss for each SlimPajama source. Right: validation NLL by source at each evaluation.

**What it confirms.**

- **Every source improves**, and none stalls. At step 1500 validation NLL ranges from 4.569 (ArXiv) to 6.109 (Wikipedia).
- **The spikes are not data problems.** They appear in every source at the same steps, so they come from the optimiser rather than from a bad shard of one source.

#### L5. NLL by Position

![NLL by position](l_tier/position.png)

**What it shows.** Left: validation NLL by position in the 4,096-token window. Right: test NLL by position in 47 windows that each lie inside one document, with a 5-bucket moving average.

**What it confirms.** The model uses long context.

- **Left panel.** Validation windows pack several documents and the attention mask stops at document boundaries. Window position is therefore not document position, and the curve is nearly flat after the first bucket.
- **Right panel.** Inside a single document, NLL at step 1500 falls from 5.205 over the first 512 tokens to 5.033 over tokens 512 to 2,048 and 4.902 over tokens 2,048 to 4,096. That is a 0.30-nat gain from context. Step 1000 has the same shape at a higher level (5.970 to 5.620).

#### L6. BLiMP

![BLiMP accuracy](l_tier/blimp.png)

**What it shows.** Left: accuracy by BLiMP field. Right: the 67 paradigms ranked by step-1500 accuracy. Chance is 0.5.

**What it confirms.** Grammatical knowledge is growing. The macro average rose from 57.6% to 61.7%, and every field improved. 17 of 67 paradigms are still at or below chance. The lowest is `wh_vs_that_with_gap_long_distance` at 2%, where the model consistently prefers the ungrammatical sentence. These paradigms will be re-checked on the full run. Field labels are shown as they appear in the BLiMP metadata, which spells the syntax-semantics field two ways.

#### L7. Routing

![Router load and source specialisation](l_tier/routing.png)

**What it shows.** Left: max/mean expert load on training batches across the 22 MoE layers. Right: the mean total-variation distance between each source's expert distribution and the uniform one on test data. A higher distance means routing depends more on the source.

**What it confirms.** The router is healthy.

- **Load evens out.** The median imbalance falls from 1.94 at step 100 to 1.24, and normalised router entropy stays at or above 0.98 in every layer. No expert has collapsed.
- **Routing depends less on the source over time.** Source specialisation falls from 0.090 at step 1000 to 0.057 at step 1500, so experts are not dividing work by data source.

#### L8. Differential Attention λ

![λ by layer and depth](l_tier/lambda.png)

**What it shows.** Left: the head-mean λ for each of the 24 layers over training, coloured by depth. Right: λ at step 1,560 against λ_init.

**What it confirms.** λ trains smoothly, with no oscillation or runaway values. It keeps the depth profile of its initialisation. The largest change is 0.162 at layer 12. Shallow layers drift lower (layer 0: 0.20 to 0.11) and deep layers settle between 0.75 and 0.95.

#### L9. Throughput

![Throughput by session](l_tier/throughput.png)

**What it shows.** Training throughput (tokens per second over all GPUs) for each session.

| Session | Median tokens/s | MFU |
| :--- | :---: | :---: |
| 1 GPU, session 1 | 2,758 | 9.4% |
| 1 GPU, session 2 | 4,846 | 16.5% |
| 2 GPUs, before PRs #3 to #6 | 8,021 | 13.7% |
| 2 GPUs, after PRs #3 to #6 | **13,401** | **22.9%** |

**What it confirms.** The speed-ups did not change the training math. Replaying steps 100 to 130 from the same checkpoint, before and after the PRs, gives the same loss to within 0.002 (9.2847 against 9.2844 at step 110). A slower stretch at about 6k tokens/s between steps 440 and 1,020 does not show in the loss curve.

### Defects

The charts below explain the loss spikes and why layers 0 and 1 do no useful work. They are the reason for the fixes and the A/B described in [`configs/l_tier.md`](../configs/l_tier.md#before-the-next-full-run-the-derf-ab).

#### L10. Attention Entropy by Layer

![Attention entropy and top-1 mass by layer](l_tier/attention_by_layer.png)

**What it found.** Layers 0 and 1 attend uniformly to every earlier token. Their entropy is 7.384 and 7.379 nats; the uniform value is 7.3843. Their top-1 attention mass is 0.001. Neither layer changed between steps 1000 and 1500. Over the same interval the mean entropy of the other layers fell from 5.145 to 4.768, so deeper attention did sharpen.

#### L11. Activation Scale by Layer

![Attention input RMS and logit spread by layer](l_tier/layer_scale.png)

**What it found.** The cause of L10 is scale:

1. The token embedding is initialised with std 0.02, and its RMS is still 0.0207 at step 1500.
2. Derf is linear near zero ([L2](#l2-λ-schedule-and-derf)), so the attention input to layer 0 keeps that scale (RMS 0.0205).
3. The query-key logits then differ across keys by about 0.0005 in layer 0 and 0.054 in layer 1. The median for layers 2 to 23 is 1.62.
4. A softmax over near-equal logits is uniform, and the gradient that could fix this is just as small.

#### L12. AttnRes Weight on the Embedding

![AttnRes weight on the token embedding](l_tier/attnres_embedding.png)

**What it found.** Block AttnRes gives the attention input of layer 1 a 99.1% weight on the raw embedding, so layer 1 inherits the scale problem of layer 0. The weight on the embedding falls with depth: 0.41 at layer 2's attention input and 0.018 at the final norm. Deeper layers draw on block outputs, as the mechanism intends.

#### L13. Derf Scalars

![Derf α and shift](l_tier/derf_scalars.png)

**What it found.** The norms that could restore scale do not learn to. Derf α in the layer-0 and layer-1 attention norms stays at 0.50 and 0.51, while the median over all other norms rises to about 0.53. The layer-0 `shift` ends at +0.005, well inside the range of the other norms. Its value is small, but its gradient is not ([L15](#l15-gradient-attribution)).

#### L14. Gradient Norm

![Pre-clip gradient norm](l_tier/grad_norm.png)

**What it found.** From step 110 onward (146 logged steps):

- The gradient was clipped on 92.5% of steps.
- 45.9% of steps had a pre-clip norm above 10.
- 12.3% were above 10⁶ or non-finite, with peaks above 10¹³.

All three loss spikes in [L3](#l3-training-loss-and-validation-nll) sit on steps with norms above 10⁶.

#### L15. Gradient Attribution

![Share of squared gradient norm by parameter](l_tier/grad_attribution.png)

**What it found.** On ordinary step-1500 batches, one scalar dominates. The `shift` of layer 0's attention norm carries 65.6% of the squared gradient norm of the non-expert parameters on C4 and 66.3% on Wikipedia.

A Derf scalar sums its gradient over every token and channel it touches, about 13M terms per micro-batch. Clipping is global, so when that scalar spikes, every other weight's update is scaled down by the same factor.

#### L16. Bits-per-Byte Correction

![Bytes per token and corrected bits per byte](l_tier/bpb_fix.png)

**What it found.** Bytes per token were measured once, on the first 2,000 test tokens (CommonCrawl, 4.63), and that value was applied to every source. Measured per source, bytes per token range from 3.16 (ArXiv) to 4.35 (C4). With the per-source values, test bits per byte at step 1500 is 2.052, not the 1.650 first reported.

The fix is in [#8](https://github.com/ramprasathk07/Differential-MOE/pull/8) and covered by `tests/test_bpb.py`. All bits-per-byte values in this report use the corrected computation.

---

## Summary

| Question | Evidence | Answer |
| :--- | :--- | :--- |
| Are the S-tier cells comparable? | Matched active parameters, same seed and data order (S2), identical evaluation windows | Yes |
| Does MoE help at equal active compute? | −0.129 test NLL, better on all six domains (S7), 96% of test windows | Yes, the largest effect |
| Does differential attention help? | −0.028 test NLL, better on all six domains, gain grows with position (S8) | Yes, small and context-dependent |
| Do the two effects add? | 82% of the summed gain on validation, 56% on test (S5) | Only partly |
| Is the L-tier run learning? | Loss from 10.40 to 5.19, every source and every test window improve (L3, L4) | Yes |
| Are routing, λ and long context healthy? | Balanced load (L7), smooth λ (L8), 0.30-nat gain from context (L5) | Yes |
| Is run 1 a fair test of the L architecture? | Layers 0 and 1 are inactive (L10 to L13), and one scalar drives the gradient spikes (L14, L15) | No. The fixes are being validated before a restart. |

## Regenerating the Figures

- **S tier:** `python scripts/make_figures_part1.py` reads the per-run training histories and the outputs of `scripts/eval_all.py` and `scripts/eval_deep.py`.
- **L tier:** the charts are built from the W&B history of the `l_diffmoe` run and the step-1000 and step-1500 outputs of `scripts/eval_l.py`.
- **Architecture diagram:** edit [`l_tier/architecture.drawio`](l_tier/architecture.drawio) in [draw.io](https://app.diagrams.net) and export with `drawio -x -f png -s 2 -b 24 -o architecture.png architecture.drawio`.

Training histories and evaluation outputs are not tracked in git.
