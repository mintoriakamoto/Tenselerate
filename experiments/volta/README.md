# Volta and CMP experiments

Run `OPENBLAS_NUM_THREADS=1 bash run-cpu.sh` on Linux with g++ and Python 3 + NumPy. Reference code checks attention against a dense causal mask, FFN tiling against dense GELU, greedy token acceptance and ternary storage with a low-rank residual. These experiments are independent of runtime dispatch. They establish neither generated text quality nor speedup.

For a GPU, select one visible device. Use the same compiler, flags and quantized GGUF in both builds, changing only the kernel under test. Use the SM70 profile in requirements/volta.md for Volta. Compile separately for other devices.

```sh
CUDA_VISIBLE_DEVICES=0 PROFILE_MMVQ=1 bash run-gpu.sh /baseline/bin/llama-bench /candidate/bin/llama-bench /models/model.gguf
```

Requires nvcc, nvidia-smi, Python 3 and, for profiling, permitted Nsight Compute access. Never relax device permissions to collect counters. The GPU harness is unverified until run on hardware. Check all return codes and stderr logs for actual GPU offload. Keep prefill and decode results separate. Require matching output on fixed prompts before comparing timings. The ABBA run order helps identify drift. Check kernel names in both profiles before attributing changes to MMVQ. Working set sizes alone cannot identify a cache level.

Only accept the phase 2 and 3 thresholds in src/PHASE*-PLAN.md after end-to-end measurements. Evaluate phase 4 against the same held-out corpus and tokenizer. Reject a relative perplexity increase of 1.5% or more under a strict less-than criterion. Count calibration, scales and correction factors in storage totals.
