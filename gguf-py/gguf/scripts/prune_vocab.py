#!/usr/bin/env python3
"""Extract an experimental restricted output projection, never a replacement LLM.

The stock sampler does not consume an index remap. Use the sidecar only in
a custom decoder that maps each selected row through token_ids before use.
The original GGUF stays unchanged. This restricts the possible output.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gguf.gguf_reader import GGUFReader  # noqa: E402
from gguf.gguf_writer import GGUFWriter  # noqa: E402


class VocabPruner:
    def __init__(self, input_path: str):
        self.reader = GGUFReader(input_path)
        tensors = {t.name: t for t in self.reader.tensors}
        if "output.weight" not in tensors:
            raise ValueError("Expected an independent output.weight (tied or split model?)")
        self.head = tensors["output.weight"]
        if self.head.data.ndim != 2:
            raise ValueError("Expected a 2-D output projection")
        self.n_vocab = int(self.head.shape[1])
        if self.head.data.shape[0] != self.n_vocab:
            raise ValueError("Unexpected vocabulary axis")
        if "output.bias" in tensors:
            raise ValueError("Biased output heads require a matching bias projection")
        emb = tensors.get("token_embd.weight")
        if emb is not None and not np.array_equal(emb.shape, self.head.shape):
            raise ValueError("Embedding and output shapes disagree")

    def build_remap(self, keep_tokens: set[int]) -> dict[int, int]:
        if not keep_tokens or min(keep_tokens) < 0 or max(keep_tokens) >= self.n_vocab:
            raise ValueError(f"Supply a nonempty subset of 0..{self.n_vocab - 1}")
        return dict(enumerate(sorted(keep_tokens)))

    def write_pruned(self, output: Path, keep_tokens: set[int]) -> None:
        ids = list(self.build_remap(keep_tokens).values())
        if output.exists():
            raise FileExistsError(output)
        # GGUF logical dimensions are reversed in the reader's NumPy view.
        # Copy whole packed rows without dequantizing into a second FP32 matrix.
        data = self.head.data[ids, :]
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            part = Path(tmp) / "projection.gguf"
            writer = GGUFWriter(part, arch="restricted-output-head", endianess=self.reader.endianess)
            try:
                writer.add_uint32("projection.original_vocab_size", self.n_vocab)
                writer.add_array("projection.token_ids", ids)
                writer.add_tensor("projection.weight", data, raw_dtype=self.head.tensor_type,
                                  tensor_endianess=self.reader.endianess)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
            finally:
                writer.close()
            os.link(part, output)  # publish without replacing a concurrent writer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output", type=Path)
    parser.add_argument("--keep-tokens", required=True, type=Path, help="One original token ID per line")
    parser.add_argument("--standalone-head", action="store_true", required=True,
                        help="Acknowledge this produces a projection sidecar for a custom decoder")
    args = parser.parse_args()
    try:
        tokens = {int(s) for s in args.keep_tokens.read_text(encoding="utf-8").splitlines() if s.strip()}
        VocabPruner(args.input).write_pruned(args.output, tokens)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
