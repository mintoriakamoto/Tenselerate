import tempfile
import unittest
from pathlib import Path

import numpy as np
import gguf
from gguf.scripts.prune_vocab import VocabPruner


class TestProjection(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name) / "source.gguf"
        self.dst = Path(temp.name) / "head.gguf"

    def fixture(self, kind, tied=False, biased=False):
        w = gguf.GGUFWriter(self.src, arch="llama")
        a = np.arange(192, dtype=np.float32).reshape(6, 32)
        w.add_tensor("token_embd.weight", a)
        if not tied:
            w.add_tensor("output.weight", gguf.quantize(a, kind), raw_dtype=kind)
        if biased:
            w.add_tensor("output.bias", np.zeros(6, dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    def verify_projection(self, kind):
        self.fixture(kind)
        before = self.src.read_bytes()
        p = VocabPruner(str(self.src))
        p.write_pruned(self.dst, {5, 0, 2})
        r = gguf.GGUFReader(self.dst)
        self.assertEqual(r.fields["projection.token_ids"].contents(), [0, 2, 5])
        self.assertEqual(r.fields["projection.original_vocab_size"].contents(), 6)
        self.assertEqual(r.tensors[0].tensor_type, kind)
        np.testing.assert_array_equal(r.tensors[0].data, p.head.data[[0, 2, 5]])
        self.assertEqual(before, self.src.read_bytes())
        with self.assertRaises(FileExistsError):
            p.write_pruned(self.src, {1})

    def test_float(self):
        self.verify_projection(gguf.GGMLQuantizationType.F16)

    def test_quantized(self):
        self.verify_projection(gguf.GGMLQuantizationType.Q8_0)

    def test_invalid(self):
        self.fixture(gguf.GGMLQuantizationType.F32)
        p = VocabPruner(str(self.src))
        for ids in [set(), {-1}, {6}]:
            with self.assertRaises(ValueError):
                p.write_pruned(self.dst, ids)
        self.assertFalse(self.dst.exists())

    def test_tied(self):
        self.fixture(gguf.GGMLQuantizationType.F32, tied=True)
        with self.assertRaises(ValueError):
            VocabPruner(str(self.src))

    def test_bias(self):
        self.fixture(gguf.GGMLQuantizationType.F32, biased=True)
        with self.assertRaises(ValueError):
            VocabPruner(str(self.src))
