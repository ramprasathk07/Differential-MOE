# Source

Model, data pipeline, training and evaluation code. All entry points run from the repository root as modules (`python -m src.<module>`).

## Layout

```
src/
├── model/
│   ├── config.py        ModelConfig, YAML loading and --override handling
│   ├── attention.py     Standard and differential attention, RMSNorm / DyT / Derf, XSA, document masking
│   ├── moe.py           SwiGLU, top-k MoE with load-balancing loss, Stable LatentMoE
│   ├── residual.py      Block Attention Residuals (AttnRes) and mHC residual streams
│   ├── block.py         Pre-norm transformer block with a selectable residual stream
│   └── transformer.py   Decoder-only language model
├── data/
│   ├── tokenizer.py        One interface over custom BPE, Hugging Face and tiktoken tokenizers
│   ├── train_tokenizer.py  Byte-level BPE training with a vocabulary-size sweep
│   ├── babylm.py           BabyLM corpus access
│   ├── prepare.py          BabyLM → memmap token files
│   ├── prepare_hf.py       Streaming Hugging Face datasets → memmap token files
│   ├── dataset.py          Memmap loading and reproducible batch sampling
│   └── verify.py           Integrity checks for a prepared data directory
├── train.py             Trainer: single GPU, DDP or FSDP2
├── eval.py              Validation metrics: NLL, perplexity, bits per byte, top-1, routing and λ statistics
├── params.py            Total and active parameter counts for a config
└── tracking.py          Weights & Biases and MLflow setup
```

## Entry Points

| Command | Purpose |
| :--- | :--- |
| `python -m src.train --config <yaml>` | Train one config. `--gpus 0,1,2,3` launches FSDP2 through torchrun. |
| `python -m src.params --config <yaml>` | Print total and active parameter counts. |
| `python -m src.data.prepare` | Tokenize BabyLM into `train.bin`, `val.bin` and `test.bin`. |
| `python -m src.data.prepare_hf --config <yaml>` | Stream and tokenize a Hugging Face dataset described in the config's `data` section. |
| `python -m src.data.train_tokenizer` | Train a byte-level BPE tokenizer. |
| `python -m src.data.verify --data_dir <dir>` | Check dtype, vocabulary bounds and split offsets of prepared data. |

## Training Options

| Flag | Description |
| :--- | :--- |
| `--config` | Experiment YAML (see [`configs/`](../configs/)) |
| `--override section.key=value` | Override any config key; repeatable |
| `--gpus` | GPU ids, e.g. `0,1`; relaunches under torchrun |
| `--parallel fsdp\|ddp` | Multi-GPU strategy |
| `--data_dir`, `--out_dir` | Data and checkpoint directories |
| `--max_steps` | Stop early, e.g. for smoke tests |
| `--wandb` / `--no-wandb`, `--mlflow` / `--no-mlflow` | Experiment tracking |

Running the same command again resumes from `<out_dir>/<run_name>/last.pt`, including after a change in GPU count.

## Checkpoints

| File | Contents |
| :--- | :--- |
| `last.pt` | Full training state for resuming |
| `best/step*_nll*.pt` | Weights only, best two by validation NLL |
| `snapshots/step*.pt` | Weights only, saved periodically and never pruned |
