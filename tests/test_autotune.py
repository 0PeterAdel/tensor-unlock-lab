import unittest
from lab_autotune import select

def candidates():
    return [{"microbatch":b,"wall_seconds":[t]*5,"peak_allocated_mib":1000,
             "accuracy_pass":True} for b,t in ((1,.4),(2,.2),(4,.3))]

class AutoTuneTests(unittest.TestCase):
    def test_best_valid(self):
        self.assertEqual(select(candidates())["selected_microbatch"],2)

    def test_accuracy_rejects_fastest(self):
        rows=candidates()
        rows[1]["accuracy_pass"]=False
        self.assertEqual(select(rows)["selected_microbatch"],4)

    def test_small_gain_retains_baseline(self):
        rows=candidates()
        rows[1]["wall_seconds"]=[.299]*5
        self.assertEqual(select(rows)["selected_microbatch"],4)

    def test_reference_failure(self):
        rows=candidates()
        rows[-1]["accuracy_pass"]=False
        with self.assertRaises(ValueError):
            select(rows)

    def test_nonfinite_timing(self):
        rows=candidates()
        rows[0]["wall_seconds"][0]=float("nan")
        with self.assertRaises(ValueError):
            select(rows)

    def test_incomplete_grid(self):
        with self.assertRaises(ValueError):
            select(candidates()[:-1])
