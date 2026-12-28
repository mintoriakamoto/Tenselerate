"""Synthetic checks for the report validator. Run from this directory."""
import json
import tempfile
import unittest
from pathlib import Path
from compare import SETTINGS, ORDER, compare


class TestComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for run in ORDER:
            rows = []
            for depth in (0, 4096):
                for p in [1, 2, 4, 6, 8, 512, 0]:
                    row: dict[str, object] = {key: 1 for key in SETTINGS}
                    row.update(gpu_info="fixture", backends="CUDA", no_kv_offload=False,
                               type_k="f16", type_v="f16", n_prompt=p, n_depth=depth,
                               n_gen=0 if p else 128, samples_ts=[10, 10, 40] if run[0] == "A" else [11, 11, 40])
                    rows.append(row)
            (self.root / (run+".json")).write_text(json.dumps(rows))
            (self.root / (run+".stderr")).write_text("offloaded 65/65 layers to GPU")

    def test_match(self):
        data = compare(self.root, "f16", 4096, 3).splitlines()
        self.assertEqual(len(data), 15)
        self.assertIn("4096,tg128,10.000,11.000,10.00,0.00,0.00", data)

    def test_partial(self):
        for log in ["", "offloaded 0/0 layers to GPU", "offloaded 20/65 layers to GPU",
                    "offloaded 65/65 layers to GPU\nout of memory"]:
            (self.root / "B2.stderr").write_text(log)
            with self.assertRaises(ValueError):
                compare(self.root, "f16", 4096, 3)

    def test_mismatch(self):
        path = self.root / "B1.json"
        original = path.read_text()
        for key, value in [("n_threads", 6), ("n_gen", 8), ("type_k", "q8_0"),
                           ("no_kv_offload", True), ("backends", "CPU"),
                           ("samples_ts", [10, -1, 11]), ("samples_ts", [10])]:
            rows = json.loads(original)
            rows[0][key] = value
            path.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                compare(self.root, "f16", 4096, 3)
