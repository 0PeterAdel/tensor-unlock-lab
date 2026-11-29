import unittest
from lab_training_tune import select_training, TOTAL, STEPS

def candidates():
    return [{"microbatch":b,"accumulation_steps":4//b,"wall_seconds":[t]*STEPS,
             "losses":[12.0]*TOTAL,"peak_allocated_mib":4000,"peak_reserved_mib":5000,
             "finite_gradients":True,"finite_parameters":True,"update_l2":1.0,
             "update_relative_l2":0.0} for b,t in ((4,.2),(2,.15),(1,.3))]

class TrainingTuneTests(unittest.TestCase):
    def test_best(self):
        self.assertEqual(select_training(candidates())["selected_microbatch"],2)
    def test_update_rejection(self):
        rows=candidates()
        rows[1]["update_relative_l2"]=.2
        self.assertEqual(select_training(rows)["selected_microbatch"],4)
    def test_loss_rejection(self):
        rows=candidates()
        rows[1]["losses"][-1]=12.1
        self.assertEqual(select_training(rows)["selected_microbatch"],4)
    def test_small_gain(self):
        rows=candidates()
        rows[1]["wall_seconds"]=[.199]*STEPS
        self.assertEqual(select_training(rows)["selected_microbatch"],4)
    def test_nonfinite(self):
        rows=candidates()
        rows[1]["finite_gradients"]=False
        with self.assertRaises(ValueError):
            select_training(rows)
    def test_invalid_grid(self):
        with self.assertRaises(ValueError):
            select_training(candidates()[:-1])
    def test_reference_delta(self):
        rows=candidates()
        rows[0]["update_relative_l2"]=.001
        with self.assertRaises(ValueError):
            select_training(rows)
    def test_no_settings_applied(self):
        self.assertFalse(select_training(candidates())["settings_applied"])
