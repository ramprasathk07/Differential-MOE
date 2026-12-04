# Notebooks

Kaggle notebooks for S-tier training on 2× T4 with DDP.

| Notebook | Purpose |
| :--- | :--- |
| `kaggle_train.ipynb` | Template that trains one S-tier cell on BabyLM. Set `CONFIG` at the top. |
| `diff-moe-3-scaled.ipynb` | Executed `s_diffmoe` run, outputs included. |
| `results/s-dense.ipynb` | Executed `s_dense` run, outputs included. |
| `stable-latent-moe-scaled.ipynb` | Trains the Stable LatentMoE pair (`s_stable_latentmoe`, `s_diff_stable_latentmoe`). |

Each notebook prepares the data with `src.data.prepare` and trains with `python -m src.train`.
