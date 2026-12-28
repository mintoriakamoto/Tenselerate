# Volta and CMP experiments

Run `OPENBLAS_NUM_THREADS=1 bash run-cpu.sh` on Linux with g++ and Python 3 + NumPy. Reference code checks attention against a dense causal mask, FFN tiling against dense GELU, greedy token acceptance and ternary storage with a low-rank residual. These experiments are independent of runtime dispatch. They establish neither generated text quality nor speedup.

For a GPU, select one visible device. Use the same compiler, flags and quantized GGUF in both builds, changing only the kernel under test. Use the SM70 profile in requirements/volta.md for Volta. Compile separately for other devices.

```sh
CUDA_VISIBLE_DEVICES=0 PROFILE_MMVQ=1 bash run-gpu.sh /baseline/bin/llama-bench /candidate/bin/llama-bench /models/model.gguf
```

Requires nvcc, nvidia-smi, Python 3 and, for profiling, permitted Nsight Compute access. Never relax device permissions to collect counters. The GPU harness is unverified until run on hardware. Check all return codes and stderr logs for actual GPU offload. Keep prefill and decode results separate. Require matching output on fixed prompts before comparing timings. The ABBA run order helps identify drift. Check kernel names in both profiles before attributing changes to MMVQ. Working set sizes alone cannot identify a cache level.

Only accept the phase 2 and 3 thresholds in src/PHASE*-PLAN.md after end-to-end measurements. Evaluate phase 4 against the same held-out corpus and tokenizer. Reject a relative perplexity increase of 1.5% or more under a strict less-than criterion. Count calibration, scales and correction factors in storage totals.

## Single-GPU Ampere comparison

Use Linux, Bash, CMake, Python 3.10+, a working CUDA toolkit and one selected GPU. The detected compute capability must be 8.0 or 8.6. Select the physical nvidia-smi index with GPU_INDEX. Keep the same choice for build and measurement. The generic stock path remains unchanged unless the experiment is compiled in. This test does not require changing firmware, power limits, PCIe settings or clocks.

From the repository root, run the following with a K-quant GGUF that fits in GPU memory. Replace the example directory with the path printed by the build. Each build uses its own CMake cache. LIMIT defaults to 4 as an experimental split point, not a measured optimum.

```bash
bash experiments/volta/test-dispatch.sh
GPU_INDEX=0 LIMIT=4 JOBS=4 bash experiments/volta/build-pair.sh
pair=/path/printed/by/build
model=/path/to/model-Q4_K_M.gguf
GPU_INDEX=0 KV=f16 bash experiments/volta/run-pair.sh "$pair" "$model"
GPU_INDEX=0 KV=q8_0 bash experiments/volta/run-pair.sh "$pair" "$model"
```

The opt-in change only considers ordinary dense K-quant multiplications above the configured column cutoff through eight columns. It preserves single-token decode and checks the existing MMQ eligibility predicate before launching. It does not replace fused operations, routing for experts, or the FP16 path. Confirm kernel dispatch using a profiler before drawing conclusions. At a cutoff of four, pp6 and pp8 are the main measurements of interest. The untouched pp1, pp2, pp4, pp512 and tg128 help measure variation.

Each invocation checks both CUDA builds with test-backend-ops, samples GPU telemetry, and writes report.csv under a unique results directory. The program rejects incomplete samples, missing layer offload evidence, partial layer offload, mismatched benchmark parameters and invalid timings. Layer counts alone cannot prove every operation ran on the GPU. Check logs for unsupported operations and the actual attention implementation. Each report compares the means of two run medians per build. Drift reports the absolute difference between the two medians as a percentage of their mean. Small changes inside that variation are inconclusive.

Defaults use 8 host threads, context depths 0 and 4096, seven repetitions, and flash attention requested. Set THREADS, DEPTH or REPS to change one factor at a time. Check link width and generation under load in the GPU CSV files. Correlate those readings with transfer measurements before blaming PCIe. KV quantization may affect accuracy. Before enabling any change, compare held-out perplexity and deterministic outputs with the same tokenizer, seed, model and prompts. The benchmark never switches production settings.

## Restricted vocabulary export

The existing GGUF pruning tool now explicitly exports an auxiliary projection for a custom decoder. The stock llama.cpp sampler cannot interpret that index map. Never substitute this file for the input model. Use the standalone projection only for a workload with a defined output vocabulary. It omits other output tokens and requires an independent, unbiased head. Memory usage grows with the selected rows. The output directory must support hard links.

```bash
python3 gguf-py/gguf/scripts/prune_vocab.py input.gguf head.gguf --keep-tokens ids.txt --standalone-head
```

The projection.weight rows preserve their original quantization. projection.token_ids maps each projected row back to its original token. Keep mandatory control tokens when choosing the ID list.
