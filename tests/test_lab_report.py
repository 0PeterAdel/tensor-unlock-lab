import json
from pathlib import Path
import tempfile
import unittest
from lab_report import compare, markdown, TRAIN_FIELDS

class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def put(self, name, data):
        p = self.root / name
        p.write_text(json.dumps(data))
        return p

    def train(self, mode, tps=100):
        data = {key:"same" for key in TRAIN_FIELDS}
        data.update(mode=mode, status="PASS", median_training_tps=tps,
                    median_inference_tps=tps*2, median_training_wall_ms=1000/tps)
        return data

    def test_median_of_runs(self):
        s = self.put("s", self.train("stock",100))
        us = [self.put(str(i),self.train("unlocked",v)) for i,v in enumerate([120,130,125])]
        r = compare([s], us)
        self.assertEqual(r["metrics"]["median_training_tps"]["unlocked"],125)
        self.assertAlmostEqual(r["metrics"]["median_training_tps"]["change_percent"],25)
        self.assertIn("+25.00%",markdown(r))

    def test_mismatch(self):
        s = self.put("s",self.train("stock"))
        u = self.train("unlocked")
        u["batch"]=8
        with self.assertRaises(ValueError):
            compare([s],[self.put("u",u)])

    def test_invalid_metric(self):
        s = self.put("s",self.train("stock"))
        for value in (0, -1, float("nan"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compare([s],[self.put("u",self.train("unlocked",value) if value != 0 else dict(self.train("unlocked"),median_training_tps=0))])

    def test_duplicate(self):
        s = self.put("s",self.train("stock"))
        u = self.put("u",self.train("unlocked"))
        with self.assertRaises(ValueError):
            compare([s],[u,u])

    def test_wrong_mode(self):
        s = self.put("s",self.train("stock"))
        with self.assertRaises(ValueError):
            compare([s],[s])

    def test_ollama_hash_audit(self):
        base = {"mode":"stock","model":"test","trials":1,"median_prefill_reported_tps":10,
                "median_decode_tps":5,"median_wall_seconds":2,
                "results":[{"trial":1,"prompt_sha256":"a","prompt_tokens":8,"cached_tokens":0,
                            "generated_tokens":4,"done_reason":"length","output_sha256":"x"}]}
        s=self.put("s",base)
        base["mode"]="unlocked"
        base["results"][0]["output_sha256"]="y"
        u=self.put("u",base)
        self.assertEqual(compare([s],[u])["exact_output_matches_vs_first_stock"]["unlocked"],[0])
        base["results"][0]["cached_tokens"]=1
        with self.assertRaises(ValueError):
            compare([s],[self.put("v",base)])
