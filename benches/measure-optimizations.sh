#!/usr/bin/env bash
# Measure an actual model, never auto-load an auxiliary output projection.
set -euo pipefail
model=${1:-hermes.gguf}
depth=${2:-4096}
batch=${3:-512}
bench=${LLAMA_BENCH:-build/bin/llama-bench}
if [[ ! -f "$model" || ! $depth =~ ^(0|[1-9][0-9]*)$ || ! $batch =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: $0 model.gguf [depth] [batch]" >&2
    exit 2
fi
if [[ ! -x "$bench" ]]; then
    echo 'Build llama-bench first or set LLAMA_BENCH to an existing binary.' >&2
    exit 2
fi
dir=$(mktemp -d "$PWD/measurement-XXXXXX")
echo "Raw benchmark and memory log: $dir"
"$bench" -m "$model" -v -p 0 -d "$depth" -b "$batch" -n 100 -ngl 999 -r 7 -o json \
    > "$dir/decode.json" 2> "$dir/decode.stderr"
python3 - "$dir" "$depth" "$batch" <<'PY'
import json
import math
from pathlib import Path
import re
import statistics
import sys

out = Path(sys.argv[1])
row, = json.loads((out / "decode.json").read_text())
if (row["n_prompt"],row["n_gen"],row["n_depth"],row["n_batch"]) != (0,100,int(sys.argv[2]),int(sys.argv[3])):
    raise SystemExit("Unexpected workload. Check the benchmark binary and flags.")
log = (out / "decode.stderr").read_text(errors="replace")
layers = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
if "CUDA" not in row["backends"] or not layers or any(a != b or int(a) == 0 for a,b in layers):
    raise SystemExit("Full CUDA layer offload unconfirmed. Review decode.stderr.")
samples = row["samples_ts"]
if len(samples) != 7 or any(not math.isfinite(x) or x <= 0 for x in samples):
    raise SystemExit("Missing or invalid throughput samples")
print(f"Decode median {statistics.median(samples):.3f} tokens/s at depth {row['n_depth']}")
PY

# Reuse the optional scheduler benchmark only if a separate implementation exists.
if [[ -x build/bin/swarm-test ]]; then
    build/bin/swarm-test -m "$model" --num-agents 100 --prefix-ctx 4000 --agent-ctx 256 --batch-size 8
fi
