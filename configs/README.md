# Configs

Each YAML file defines one training run: a `model` section (read into `ModelConfig`), a `train` section and a `data_dir`. A file may inherit from another with `base: <file>.yaml` and override only the keys that differ.

## Tiers

| Tier | Files | Model | Data | Notes |
| :--- | :--- | :--- | :--- | :--- |
| A | `a_dense`, `a_diff`, `a_moe`, `a_diffmoe` | 384d × 8L, 4K vocab | BabyLM | Small-scale 2×2 ablation |
| B | `b_final` | 512d × 12L, 8K vocab | BabyLM | Single run for the best Tier-A combination |
| S | `s_dense`, `s_diff`, `s_moe`, `s_diffmoe` | 768d × 14L, cl100k vocab | BabyLM | Main 2×2 ([results](../README.md#31-s-tier)) |
| S | `s_stable_latentmoe`, `s_diff_stable_latentmoe` | 768d × 14L | BabyLM | Stable LatentMoE follow-up pair |
| L | `l_base` + six cells | 1536d × 24L, 32K vocab | SlimPajama | Scale-up with six cells, see [`l_tier.md`](l_tier.md) |
| Standalone | `rtx6000ada_stable_latentmoe` | 1024d × 20L | FineWeb-Edu | Single-GPU recipe, see [`rtx6000ada_stable_latentmoe.md`](rtx6000ada_stable_latentmoe.md) |

The S-tier checkpoints were trained at 768d × 14L. The four original `s_*.yaml` files still list the earlier 896d × 16L geometry. Evaluation scripts rebuild the model from checkpoint weight shapes, so they do not depend on these files.

## L Tier Cells

All six cells inherit from [`l_base.yaml`](l_base.yaml) and match within 0.2% in active parameters.

| Config | Attention | FFN |
| :--- | :--- | :--- |
| `l_dense` | standard | SwiGLU |
| `l_diff` | differential | SwiGLU |
| `l_moe` | standard | MoE, 8 experts, top-2 |
| `l_diffmoe` | differential | MoE, 8 experts, top-2 |
| `l_latentmoe` | standard | Stable LatentMoE, 20 experts, top-4 |
| `l_diff_latentmoe` | differential | Stable LatentMoE, 20 experts, top-4 |

## Overrides

Any key can be changed from the command line with `--override section.key=value`. Overrides are repeatable.

```bash
python -m src.train --config configs/l_diffmoe.yaml --gpus 0,1 \
    --override run_name=l_diffmoe_rms --override model.norm=rmsnorm
```

Main architecture switches:

| Key | Values |
| :--- | :--- |
| `model.attention` | `standard`, `differential` |
| `model.ffn` | `dense`, `moe`, `stable_latent_moe` |
| `model.norm` | `rmsnorm`, `dyt`, `derf` |
| `model.residual` | `standard`, `attnres`, `mhc` |
| `model.xsa` | `true`, `false` |
| `model.doc_mask` | `true`, `false` |
| `model.embed_scale` | `true`, `false` |
| `train.clip_scalars_separately` | `true`, `false` |

Print parameter counts for any config with:

```bash
python -m src.params --config configs/l_diffmoe.yaml
```
