# 6×6 J₁–J₂ precision benchmark

Install jVMC-2.0 at commit `e18a5d2026371eb5fc7acd3b4ad91f53add82845` in a GPU-enabled JAX environment and run both commands from this directory.

```bash
export JAX_ENABLE_X64=true
export JAX_PLATFORMS=cuda
python batch_scan.py fp16_fp32.h5 --precision fp16/fp32
python ground_state_search.py fp16_fp32.h5 --precision fp16/fp32
```

Use one output path per precision pair. The choices are fp64/fp64, fp32/fp64, fp32/fp32, fp16/fp64 and fp16/fp32, with network precision first.
Both scripts read `campaign.json` by default.

The fit test tries evaluation batches from 512 down to 32 in separate processes, keeping 2,000 chains and samples fixed. It selects the first batch that completes four updates. Training starts from the original seed and applies 5,000 zero-momentum SPRING updates using that batch, with D4 and translation projection.
Repeat the training command to resume from the last committed 25-update block. Block names give the global starting step; the native energy and variance histories within each block use zero-based indices. Reported energies are fitting estimates.
