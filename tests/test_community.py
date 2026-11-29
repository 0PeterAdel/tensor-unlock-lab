import unittest
from lab_community import parse_inventory,readiness

AMPERE="NVIDIA GeForce RTX 3060, 0x250410DE, 8.6, 615.78.08, 12288, 11000, 45, 170, 2"
ADA="NVIDIA GeForce RTX 4060 Laptop GPU, 0x28E010DE, 8.9, 615.78.08, 8192, 7000, 50, 80, 0"

class CommunityTests(unittest.TestCase):
    def test_ampere(self):
        g=parse_inventory(AMPERE)[0]
        self.assertTrue(g["architecture_candidates"]["bf16_tensor_candidate"])
        self.assertFalse(g["architecture_candidates"]["fp8_tensor_candidate"])
        self.assertEqual(readiness([g],65)["power_cap_w"],170)

    def test_ada(self):
        self.assertTrue(parse_inventory(ADA)[0]["architecture_candidates"]["fp8_tensor_candidate"])

    def test_multi_gpu_inventory(self):
        g=parse_inventory(AMPERE+"\n"+ADA)
        self.assertEqual(len(g),2)
        with self.assertRaises(ValueError):
            readiness(g,60)

    def test_missing_sensor(self):
        g=parse_inventory(AMPERE.replace(", 45,",", [N/A],"))
        with self.assertRaises(ValueError):
            readiness(g,60)

    def test_hot_cpu(self):
        with self.assertRaises(ValueError):
            readiness(parse_inventory(AMPERE),70)

    def test_hot_gpu(self):
        with self.assertRaises(ValueError):
            readiness(parse_inventory(AMPERE.replace(", 45,",", 60,")),60)

    def test_busy_gpu(self):
        with self.assertRaises(ValueError):
            readiness(parse_inventory(AMPERE[:-1]+"90"),60)

    def test_bad_inventory(self):
        with self.assertRaises(ValueError):
            parse_inventory("bad,input")

    def test_invalid_metric(self):
        g=parse_inventory(AMPERE.replace(", 45,",", nan,"))
        self.assertIsNone(g[0]["gpu_c"])
