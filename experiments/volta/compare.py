"""Validate matched llama-bench runs before reporting median throughput."""
from __future__ import annotations
import json
import math
import re
import statistics
import sys
from pathlib import Path

ORDER = ("A1", "B1", "B2", "A2")
SETTINGS = ("model_size", "model_n_params", "gpu_info", "cpu_info", "n_threads",
            "n_batch", "n_ubatch", "n_gpu_layers", "flash_attn", "type_k", "type_v",
            "no_kv_offload", "main_gpu", "split_mode", "backends")


def parse(path: Path, name: str, kv: str, depth: int, reps: int):
    log = (path / (name + ".stderr")).read_text(errors="replace")
    counts = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
    if not counts or any(int(a) <= 0 or a != b for a, b in counts):
        raise ValueError(f"{name}: missing or partial GPU offload")
    if re.search(r"failed to allocate|out of memory|falling back to CPU", log, re.I):
        raise ValueError(f"{name}: inspect memory or fallback errors")
    rows = {}
    for row in json.loads((path / (name + ".json")).read_text()):
        case = row["n_prompt"], row["n_gen"], row["n_depth"]
        if case in rows:
            raise ValueError(f"{name}: duplicate workload")
        if "CUDA" not in row["backends"] or not row["gpu_info"] or row["no_kv_offload"]:
            raise ValueError(f"{name}: CUDA/KV offload unconfirmed")
        if row["type_k"] != kv or row["type_v"] != kv:
            raise ValueError(f"{name}: cache format mismatch")
        samples = row["samples_ts"]
        if len(samples) != reps or not all(math.isfinite(t) and t > 0 for t in samples):
            raise ValueError(f"{name}: invalid samples")
        rows[case] = (tuple(row[k] for k in SETTINGS), statistics.median(samples))
    expected = {(p, 0, d) for d in (0, depth) for p in (1, 2, 4, 6, 8, 512)}
    expected |= {(0, 128, d) for d in (0, depth)}
    if set(rows) != expected:
        raise ValueError(f"{name}: incomplete workload matrix")
    return rows


def compare(path: Path, kv: str, depth: int, reps: int) -> str:
    runs = [parse(path, name, kv, depth, reps) for name in ORDER]
    lines = ["depth,workload,stock_tps,candidate_tps,delta_pct,stock_drift_pct,candidate_drift_pct"]
    for case in sorted(runs[0], key=lambda c: (c[2], c[0])):
        if any(run[case][0] != runs[0][case][0] for run in runs[1:]):
            raise ValueError(f"settings mismatch at {case}")
        a1, b1, b2, a2 = [run[case][1] for run in runs]
        a, b = (a1 + a2) / 2, (b1 + b2) / 2
        pp, tg, d = case
        label = f"pp{pp}" if pp else f"tg{tg}"
        lines.append(f"{d},{label},{a:.3f},{b:.3f},{100*(b/a-1):.2f},"
                     f"{100*abs(a1-a2)/a:.2f},{100*abs(b1-b2)/b:.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(compare(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])))
