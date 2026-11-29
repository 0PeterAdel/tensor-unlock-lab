import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lab_benchmark import validate_training, run, PreflightBlocked

def fixture():
    trials={kind:[{"step":i,"gpu_ms":200,"wall_seconds":0.21,
                   "tokens_per_second":10240,"loss":2}
                  for i in range(1,count+1)]
            for kind,count in (("inference",20),("training",30))}
    summary={"status":"PASS","mode":"unlocked","model":"HuggingFaceTB/SmolLM2-135M",
             "precision":"bf16","parameters":134515008,"batch":4,"sequence":512,
             "seed":20261128,"optimizer":"AdamW","learning_rate":1e-5,
             "inference_trials":20,"training_trials":30,"model_commit":"a"*40,
             "torch":"test","cuda":"test","gpu":"test",
             "median_training_tps":10240,"median_inference_tps":10240,
             "median_training_wall_ms":210,"initial_measured_loss":2,"final_measured_loss":2,
             "inference_peak_allocated_mib":1000,"training_peak_allocated_mib":4000,
             "training_peak_reserved_mib":5000}
    return summary,trials

class TrainingTests(unittest.TestCase):
    def test_valid(self):
        s,t=fixture()
        self.assertEqual(validate_training(s,t,"unlocked"),s)

    def test_wrong_protocol(self):
        s,t=fixture()
        s["batch"]=2
        with self.assertRaises(ValueError):
            validate_training(s,t,"unlocked")

    def test_incomplete_trials(self):
        s,t=fixture()
        t["training"].pop()
        with self.assertRaises(ValueError):
            validate_training(s,t,"unlocked")

    def test_nonfinite_loss(self):
        s,t=fixture()
        t["training"][0]["loss"]=float("nan")
        with self.assertRaises(ValueError):
            validate_training(s,t,"unlocked")

    def test_false_median(self):
        s,t=fixture()
        s["median_training_tps"]=30000
        with self.assertRaises(ValueError):
            validate_training(s,t,"unlocked")

    @patch("lab_benchmark.monitored")
    @patch("lab_benchmark.training_mode",return_value="unlocked")
    @patch("lab_benchmark.training_guard",side_effect=PreflightBlocked("Turbo enabled"))
    @patch("lab_benchmark.cooldown",return_value={})
    def test_guard_prevents_launch(self,cooldown,guard,mode,monitor):
        import json
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)/"run"
            with self.assertRaises(PreflightBlocked):
                run("bf16-training",dest)
            monitor.assert_not_called()
            self.assertEqual(json.loads((dest/"summary.json").read_text())["status"],"BLOCKED")
