import unittest
from unittest.mock import patch
from lab_community import parse_inventory
from lab_hardware import choose_route, discover

AMPERE="NVIDIA GeForce RTX 3060, 0x250410DE, 8.6, 615.78.08, 12288, 11000, 45, 170, 2"
ADA="NVIDIA GeForce RTX 4060 Laptop GPU, 0x28E010DE, 8.9, 615.78.08, 8192, 7000, 50, 80, 0"

def host(**kwargs):
    return {"os":"Linux","normal_user":True,"system_model":"generic",
            "custom_cuda_selection":False,"power_state":"no_battery_detected",
            "torch_present":True,"cpu_c":50,**kwargs}

class HardwareTests(unittest.TestCase):
    def test_ampere(self):
        p=choose_route(host(),parse_inventory(AMPERE))
        self.assertEqual(p["profile"],"ampere")
        self.assertEqual(p["recommended_route"],"community-smoke")
        self.assertNotIn("fp8",p["gpus"][0]["precision_candidates"])
        self.assertFalse(p["execution_allowed"])

    def test_reference(self):
        p=choose_route(host(system_model="Predator PHN16-72"),parse_inventory(ADA))
        self.assertEqual(p["recommended_route"],"reference-preflight")
        self.assertFalse(p["execution_allowed"])

    def test_same_gpu_different_machine(self):
        p=choose_route(host(),parse_inventory(ADA))
        self.assertEqual(p["profile"],"ada")
        self.assertEqual(p["recommended_route"],"community-smoke")

    def test_wrong_reference_cap(self):
        p=choose_route(host(system_model="Predator PHN16-72"),parse_inventory(ADA.replace(", 80,",", 100,")))
        self.assertEqual(p["recommended_route"],"community-smoke")

    def test_windows(self):
        p=choose_route(host(os="Windows",normal_user=False),parse_inventory(AMPERE))
        self.assertEqual(p["recommended_route"],"inventory-only")

    def test_unknown_architecture(self):
        p=choose_route(host(),parse_inventory(AMPERE.replace("8.6","99.0")))
        self.assertEqual(p["recommended_route"],"inventory-only")
        self.assertEqual(p["gpus"][0]["precision_candidates"],["fp32"])

    def test_multi_gpu(self):
        self.assertEqual(choose_route(host(),parse_inventory(AMPERE+"\n"+ADA))["recommended_route"],"inventory-only")

    def test_hot(self):
        self.assertEqual(choose_route(host(cpu_c=90),parse_inventory(AMPERE))["recommended_route"],"inventory-only")

    def test_missing_torch(self):
        self.assertEqual(choose_route(host(torch_present=False),parse_inventory(AMPERE))["recommended_route"],"inventory-only")

    def test_battery(self):
        self.assertEqual(choose_route(host(power_state="battery_or_ac_unknown"),parse_inventory(AMPERE))["recommended_route"],"inventory-only")

    def test_driver_missing(self):
        with patch("lab_hardware.host_environment",return_value=host()),patch("lab_hardware.report",side_effect=FileNotFoundError):
            p=discover()
        self.assertEqual(p["recommended_route"],"offline-only")
        self.assertFalse(p["unlock_installed"])
