# Scripts

Evaluation, analysis, figure generation and hardware checks. Run every script from the repository root.

## Evaluation

| Script | Purpose |
| :--- | :--- |
| `eval_l.py` | Main evaluation for L-tier (and S-tier) checkpoints on a single 12 GB GPU or CPU. Suites: `core`, `position`, `attention`, `blimp`, `uncertainty`. |
| `eval_all.py` | S-tier test evaluation, globally and per BabyLM domain, on identical windows for every run. |
| `eval_deep.py` | S-tier mechanism metrics: NLL by position, effective context, calibration, NLL by token frequency. |
| `eval_attention.py` | Recomputes attention matrices to measure entropy, sharpness and negative mass. |
| `eval_blimp.py` | BLiMP minimal-pair accuracy over 67 paradigms. |
| `eval_uncertainty.py` | Paired bootstrap confidence intervals between runs. |
| `eval_bootstrap_clustered.py` | Domain-stratified and domain-clustered bootstrap intervals. |
| `eval_local.py` | CPU evaluation of a single checkpoint; rebuilds the config from weight shapes. |
| `expert_domain.py` | Expert-by-domain routing specialization. |

`eval_l.py` example:

```bash
python scripts/eval_l.py --runs checkpoints/l_dense checkpoints/l_diffmoe \
    --data_dir data_l --suite core position attention blimp uncertainty
```

Results are written to `<out_dir>/<run>/<kind>_step<N>.json`, together with `comparison.json` and `per_window_nll.npz`.

## Figures and Exports

| Script | Purpose |
| :--- | :--- |
| `make_figures_part1.py` | Renders the S-tier charts in [`eval_reports/s_tier/`](../eval_reports/s_tier/) and the README figure in [`assets/`](../assets/) from local training histories and evaluation exports. |
| `pull_wandb.py` | Downloads a run's full history from Weights & Biases. |

## Hardware and Profiling

| Script | Purpose |
| :--- | :--- |
| `gpu_check.py` | Matmul, FlashAttention and memory tests for one GPU. |
| `gpu_selftest.py` | Forward and backward pass for each architecture feature at L-tier shapes, one process per case. |
| `profile_step.py` | Profiles one training micro-batch: throughput, GPU utilization and the most expensive ops. |

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python scripts/gpu_selftest.py
python scripts/profile_step.py --config configs/l_diffmoe.yaml --batch 1 --fsdp
```
