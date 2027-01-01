# Replaying short Qwen attention and qualifying SM70

The CPU experiment targets a recorded Qwen3.5 attention producer with
256 components per head, eight query heads and two KV heads. It is off
by default. It is separate from the CUDA implementation and the
recurrent-memory fixes.

## CPU path

Use the AVX2 baseline with FMA and F16C for the translation unit. The
wide functions have their own x86 target attributes. The dispatcher
checks AVX-512F, DQ and VL before entering them. Compiling the whole
translation unit with AVX-512F disables this experiment. GCC 14 on
Linux at `-O3` was used for native replay. Keep that optimization level
for the experiment. The diagnostic `-O1` UBSan build differed from the
pinned `-O3` oracle on multiple input slices. Both recorded six-query
cases matched. Broader build compatibility remains unqualified.

For a separate build, add the following definitions to the C++ flags
alongside the normal AVX2 build options. Use a clean build directory.

```text
-DTENSELERATE_DENSE_ROW_PARITY -DTENSELERATE_DENSE_GROUPED -DTENSELERATE_DENSE_WIDE -DTENSELERATE_DENSE_SHAPE -DTENSELERATE_DENSE_TWO -DTENSELERATE_DENSE_GQA4=1
```

The switch is restricted to dense causal prefixes with exact producer,
stride, extent, mask, precision and workspace checks. Other shapes use
the existing attention code. Each selected query uses its own FP32
maximum, normalizer and four-part reduction. For one or two rows on a
single worker, four heads consume each widened key and value. For three
rows on a single worker, a pair of adjacent heads shares the conversions.
The six-query path stores scores before the scalar exponential calls.
It steps through up to twelve positions per tile, stopping at the first
active-row end or partition edge. It accumulates 32 channels at a time
in vector registers. Masked suffixes keep the per-row checks. This is
widening of existing FP16 values. It does not implement lower-bit cache
storage.

Compare output bits to the serial per-row reference. Check the stock build
separately with all additional definitions absent. For latency, compare
the previous two implementations in all six execution orders and reverse
the orders in an independent pass. Keep separate results for 512 and 768
slots. Use median and nearest-rank p95 for each row count. Keep all
post-warmup timings, including descheduled calls. The measured stable
three-row p95 improved across both workers tested separately. The
768-slot boundary p95 varied by CPU, and some one- and two-row tails
regressed against the previous GQA build. Keep this switch opt-in. Use
`TENSELERATE_DENSE_TRACE` only for functional validation. The trace prints
the dispatch and dimensions, which affect timing.

## Sequence state and copies

Declining a multi-stream placement restores each stream's own saved head.
The recurrent cache invalidates unavailable rollback depths and rejects
moving a tail that still has multiple owners. Sharing a pending rollback
also shares the selected state index. Empty copy ranges leave the
destination unchanged.

A separate definition, `-DTENSELERATE_KV_VERIFY_PAGES=1`, opts into
comparing synchronized, nonoverlapping, contiguous CPU buffers 4096 bytes
at a time. The fourth consecutive dirty page triggers a copy of the rest
of the buffer. Other backends retain their normal copy operation.
A smaller number of destination writes does not guarantee lower latency.
This is a byte comparison at copy time, without a persistent dirty bitmap.

## Hardware qualification

On a Linux machine with both target SM70 boards, first read the inventory.
The inference command needs a local CUDA build of llama-server, a local
single-file GGUF with enough context and a real UTF-8 document containing
at least 19,936 tokens. Use a clean build of the checked-out revision.
Keep the reports private because they include device information.

```sh
python3 tools/qualify_dual_20k.py > inventory.json
python3 tools/qualify_dual_20k.py --run --revision "$(git rev-parse HEAD)" \
  --server "$SERVER" --model "$MODEL" --document "$DOCUMENT" > gpu-results.json
```

The tool runs each card separately with 19,936 uncached input tokens and
64 generated tokens. It checks GPU identity, offload, activity, and token
counts. It requires an isolated job, available thermal telemetry and a
working CUDA driver. A combined pass indicates two sequential runs.
It does not qualify tensor splitting or concurrent execution.

For a width of 256, a head ratio of four and zero bias, the Volta
attention selector in `ggml/src/ggml-cuda/fattn.cu` uses the tile path
for one through four query rows when Volta MMA is available and the
inputs pass the earlier support checks. The masked, aligned GQA selector
in `fattn-tile.cuh` chooses four heads and rounds three rows to a four-row
tile. Profile this case alongside two and four rows before changing GPU
dispatch. A full 20,000-token request alone cannot verify that a particular
three-row kernel ran.
