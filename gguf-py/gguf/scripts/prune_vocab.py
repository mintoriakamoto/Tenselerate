#!/usr/bin/env python3
"""Export a compact GGUF output head for a remap-aware decoder.

The tokenizer and input embeddings retain the original token IDs. A decoder
must gather the reduced logits and map each sampled index back through
pruning_remap.token_id_map. Stock loaders expecting n_vocab output rows
cannot consume a reduced head. Keep the original GGUF for normal inference.

Usage: python prune_vocab.py input.gguf output.gguf --keep-tokens tokens.txt
The keep list contains one original token ID per line.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gguf.constants import GGUFValueType  # noqa: E402
from gguf.gguf_reader import GGUFReader, ReaderField  # noqa: E402
from gguf.gguf_writer import GGUFWriter  # noqa: E402

logger = logging.getLogger("prune-vocab")
HEADER = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}
HEAD = {"output.weight", "output.bias"}


def field_bytes(reader: GGUFReader, field: ReaderField) -> memoryview:
    size = sum(int(part.nbytes) for part in field.parts)
    return memoryview(reader.data)[field.offset:field.offset + size]


class VocabPruner:
    def __init__(self, input_path: str):
        self.input_path = input_path
        self.reader = GGUFReader(input_path)
        fields = self.reader.fields
        if "pruning_remap" in fields or any(key.startswith("split.") for key in fields):
            raise ValueError("Expected one complete, previously unpruned GGUF")
        arch = fields.get("general.architecture")
        if arch is None or arch.types != [GGUFValueType.STRING] or not arch.contents():
            raise ValueError("Missing GGUF architecture")
        self.arch = str(arch.contents())
        tokens = fields.get("tokenizer.ggml.tokens")
        if tokens is None or tokens.types != [GGUFValueType.ARRAY, GGUFValueType.STRING]:
            raise ValueError("Missing tokenizer vocabulary")
        self.n_vocab = len(tokens.data)
        vocab_size = fields.get(f"{self.arch}.vocab_size")
        if not self.n_vocab or (vocab_size is not None and vocab_size.contents() != self.n_vocab):
            raise ValueError("Inconsistent vocabulary size")

        tensors = {t.name: t for t in self.reader.tensors}
        emb = tensors.get("token_embd.weight")
        if emb is None or len(emb.shape) != 2 or int(emb.shape[1]) != self.n_vocab:
            raise ValueError("Expected one input embedding row per original token")
        self.has_tied_embeddings = "output.weight" not in tensors
        if self.has_tied_embeddings:
            raise ValueError("No separate output.weight; tied embeddings cannot be pruned in place")
        head = tensors["output.weight"]
        if not np.array_equal(head.shape, emb.shape) or head.data.shape[0] != self.n_vocab:
            raise ValueError("Output head and embedding dimensions disagree")
        bias = tensors.get("output.bias")
        if bias is not None and (tuple(bias.shape) != (self.n_vocab,) or bias.data.shape != (self.n_vocab,)):
            raise ValueError("Expected one output bias value per original token")
        if any(name.startswith("output.") and name not in HEAD for name in tensors):
            raise ValueError("Cannot safely remap auxiliary output tensors")

    def load_keep_tokens(self, keep_file: str) -> set[int]:
        keep: set[int] = set()
        with open(keep_file, encoding="utf-8") as f:
            for number, raw in enumerate(f, 1):
                token = raw.strip()
                if not token:
                    continue
                if not token.isascii() or not token.isdecimal():
                    raise ValueError(f"Invalid token ID on line {number}")
                keep.add(int(token))
        return keep

    def build_remap(self, keep_tokens: set[int]) -> tuple[dict[int, int], set[int]]:
        """Map each compact output row to its original tokenizer ID."""
        if not keep_tokens or any(type(t) is not int or t < 0 or t >= self.n_vocab for t in keep_tokens):
            raise ValueError(f"Expected at least one token ID from 0 to {self.n_vocab - 1}")
        return dict(enumerate(sorted(keep_tokens))), set(keep_tokens)

    def prune_head_tensor(self, head_tensor: np.ndarray, keep_tokens: set[int]) -> np.ndarray:
        # ReaderTensor.data uses NumPy row order, the reverse of the GGML
        # dimension list. A packed weight row contains bytes, not FP32 values.
        if head_tensor.shape[0] != self.n_vocab:
            raise ValueError("Unexpected output row count")
        return head_tensor[sorted(keep_tokens)]

    def _verify(self, path: Path, ids: list[int], manifest: str) -> None:
        check = GGUFReader(path)
        if check.endianess != self.reader.endianess or check.alignment != self.reader.alignment:
            raise ValueError("GGUF storage format changed")
        if set(check.fields) != set(self.reader.fields) | {"pruning_remap"}:
            raise ValueError("Metadata key mismatch")
        for name, field in self.reader.fields.items():
            if name not in HEADER and field_bytes(self.reader, field) != field_bytes(check, check.fields[name]):
                raise ValueError(f"Metadata changed for {name}")
        if check.fields["pruning_remap"].contents() != manifest:
            raise ValueError("Incorrect token map")
        if len(check.tensors) != len(self.reader.tensors):
            raise ValueError("Tensor count changed")
        for src, dst in zip(self.reader.tensors, check.tensors):
            shape = list(map(int, src.shape))
            if src.name in HEAD:
                shape[-1] = len(ids)
            if src.name != dst.name or src.tensor_type != dst.tensor_type or shape != list(dst.shape):
                raise ValueError(f"Unexpected layout for {src.name}")
            if src.name in HEAD:
                for start in range(0, len(ids), 256):
                    expected = src.data[ids[start:start + 256]]
                    if expected.tobytes() != dst.data[start:start + 256].tobytes():
                        raise ValueError(f"Incorrect row selection for {src.name}")
            else:
                a = memoryview(self.reader.data)[src.data_offset:src.data_offset + src.n_bytes]
                b = memoryview(check.data)[dst.data_offset:dst.data_offset + dst.n_bytes]
                if a != b:
                    raise ValueError(f"Payload changed for {src.name}")

    def write_pruned(self, output_path: str, keep_tokens: set[int], remap: dict[int, int]) -> None:
        expected, _ = self.build_remap(keep_tokens)
        if remap != expected:
            raise ValueError("Token map does not match selected rows")
        ids = list(expected.values())
        manifest = json.dumps({
            "pruned_vocab_size": len(ids),
            "original_vocab_size": self.n_vocab,
            "token_id_map": expected,
        }, separators=(",", ":"))
        target = Path(output_path)
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to replace {target}")
        if len(ids) != self.n_vocab:
            logger.warning("Reduced output requires a decoder that understands pruning_remap")
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / "head.gguf"
            writer = GGUFWriter(staged, self.arch, endianess=self.reader.endianess)
            try:
                for name, field in self.reader.fields.items():
                    if name in HEADER or name == "general.architecture":
                        continue
                    if name == "general.alignment":
                        writer.add_custom_alignment(int(self.reader.alignment))
                        continue
                    if len(field.types) not in (1, 2):
                        raise ValueError(f"Unsupported metadata type for {name}")
                    sub_type = field.types[1] if len(field.types) == 2 else None
                    writer.add_key_value(name, field.contents(), field.types[0], sub_type)
                writer.add_string("pruning_remap", manifest)
                for tensor in self.reader.tensors:
                    data = tensor.data
                    if tensor.name in HEAD:
                        data = self.prune_head_tensor(data, keep_tokens)
                    writer.add_tensor(tensor.name, data, raw_dtype=tensor.tensor_type,
                                      tensor_endianess=self.reader.endianess)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
            finally:
                writer.close()
            self._verify(staged, ids, manifest)
            # Publish only the verified file. link() also rejects a target
            # created between the initial check and this final step.
            os.link(staged, target)
        logger.info("Wrote %d of %d output rows to %s", len(ids), self.n_vocab, target)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Input GGUF model")
    parser.add_argument("output", help="New GGUF destination")
    parser.add_argument("--keep-tokens", help="One original token ID per line")
    parser.add_argument("--keep-count", type=int, help="Reserved for corpus-based calibration")
    parser.add_argument("--calibration-corpus", help="Reserved for corpus-based calibration")
    args = parser.parse_args()
    if args.keep_count is not None or args.calibration_corpus is not None:
        parser.error("Corpus-based calibration is not implemented. Supply an explicit --keep-tokens file.")
    if not args.keep_tokens:
        parser.error("--keep-tokens is required")
    try:
        pruner = VocabPruner(args.input)
        remap, keep = pruner.build_remap(pruner.load_keep_tokens(args.keep_tokens))
        pruner.write_pruned(args.output, keep, remap)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
