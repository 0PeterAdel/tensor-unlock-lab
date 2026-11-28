import json
import hashlib
import unittest
from unittest.mock import patch
from lab_benchmark import CASES, ROOT, MANIFEST_SHA, verified_source, check_result, gate

class BenchmarkTests(unittest.TestCase):
    def test_source_integrity(self):
        for case in CASES:
            with self.subTest(case=case):
                path, kind = verified_source(case)
                self.assertTrue(path.is_file())
                self.assertIn(kind, ("python","cuda"))

    def test_all_archived_sources(self):
        raw = (ROOT / "manifest.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), MANIFEST_SHA)
        rows = json.loads(raw)["files"]
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({row["path"] for row in rows}), 24)
        for row in rows:
            with self.subTest(path=row["path"]):
                data = (ROOT / row["path"]).read_bytes()
                self.assertEqual(len(data), row["bytes"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])

    def test_gemm(self):
        data={"tests":{k:{"finite":True,"tflops":5} for k in ("FP16","BF16","TF32","FP32")}}
        self.assertEqual(check_result("gemm","JSON RESULTS\n"+json.dumps(data)),data)
        data["tests"]["FP16"]["finite"]=False
        with self.assertRaises(ValueError):
            check_result("gemm","JSON RESULTS\n"+json.dumps(data))

    def test_memory(self):
        data=[{"size_MiB":n,"correct":True,"median_GBps":10} for n in (1,16,64,256)]
        self.assertEqual(check_result("memory","===== JSON RESULTS =====\n"+json.dumps(data)),data)
        with self.assertRaises(ValueError):
            check_result("memory","JSON RESULTS\n[]")

    def test_native(self):
        self.assertEqual(check_result("tensor-probe","NATIVE PROBE: PASS")["verification"],"PASS")
        for case in ("tensor-probe","fp8-accuracy","int-accuracy"):
            with self.subTest(case=case), self.assertRaises(ValueError):
                check_result(case,"FAIL")

    @patch("lab_benchmark.os.geteuid", return_value=0)
    def test_no_root(self, _):
        with self.assertRaises(ValueError):
            gate(initial=True)
