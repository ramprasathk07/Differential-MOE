# Tests

```bash
pytest tests/                 # full suite, CPU only
pytest tests/test_parity.py   # a single file
```

All tests run on CPU. Multi-process FSDP tests use the `gloo` backend.

| File | Covers |
| :--- | :--- |
| `test_parity.py` | Standard and differential attention have equal parameters; dense and MoE FFNs have equal active parameters. |
| `test_arch_options.py` | Derf/DyT, XSA, document masking, Block AttnRes and mHC; L-tier cells stay within 0.2% of each other. |
| `test_diff_attention.py` | Differential attention output shape, fp32 λ and the λ_init schedule. |
| `test_stable_latent_moe.py` | Bounded SiTU-GLU, sigmoid routing, Quantile Balancing and its checkpointing. |
| `test_router.py` | Load-balancing loss and absence of expert collapse. |
| `test_causality.py` | No position attends to a later position. |
| `test_gradflow.py` | Gradients reach every trainable parameter. |
| `test_overfit.py` | The model can fit a single repeated batch. |
| `test_compile.py` | Compiled blocks match eager loss and gradients under activation checkpointing. |
| `test_fsdp_accum.py` | FSDP2 gradient accumulation matches the default resharding path. |
| `test_resume.py` | Resuming from a checkpoint reproduces the training trajectory exactly. |
| `test_grad_spikes.py` | Separate clipping for scalar parameters and gradient-spike attribution. |
| `test_bpb.py` | Bits-per-byte uses per-source bytes per token. |
| `test_token_storage.py` | Token dtype survives the write/read round trip. |
| `test_prepare_hf.py` | Split isolation and storage format for streamed datasets. |
| `test_l_pipeline.py` | L-tier data preparation, source-weighted sampling, GPU-count-independent batching and checkpoint lineage. |
| `test_tracking.py` | Weights & Biases configuration, resume identity and logged metrics. |
