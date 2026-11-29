import unittest
from lab_optimize import optimization_plan

class OptimizeTests(unittest.TestCase):
    def setUp(self):
        self.inventory={"gpus":[{"memory.free":"6613","enforced.power.limit":"80.00"}]}
        self.setup={"reference_profile_match":True,"configuration_state":"TARGET_CONFIGURED"}

    def plan(self,workload="bf16-training",ram=6000,turbo="1",error=None):
        return optimization_plan(self.inventory,self.setup,workload,ram,turbo,error)

    def test_training_candidate(self):
        r=self.plan()
        self.assertEqual(r["status"],"PROFILE_CANDIDATE")
        self.assertEqual(r["profile"]["settings"]["batch"],4)
        self.assertFalse(r["execution_allowed"])
        self.assertFalse(r["settings_applied"])

    def test_power_mismatch(self):
        self.inventory["gpus"][0]["enforced.power.limit"]="25"
        self.assertEqual(self.plan()["status"],"BLOCKED")

    def test_invalid_memory(self):
        self.inventory["gpus"][0]["memory.free"]="NaN"
        self.assertEqual(self.plan()["status"],"BLOCKED")

    def test_ram_and_turbo(self):
        self.assertEqual(self.plan(ram=2000,turbo="0")["status"],"BLOCKED")

    def test_outside_reference(self):
        self.setup["reference_profile_match"]=False
        self.assertEqual(self.plan(error="thermal gate")["status"],"BLOCKED")

    def test_qwen_negative(self):
        r=self.plan("qwen-4b")
        self.assertLess(r["profile"]["historical_gain_percent"],0)
        self.assertFalse(r["execution_allowed"])
