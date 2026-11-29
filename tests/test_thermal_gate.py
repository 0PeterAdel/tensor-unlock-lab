import unittest
from unittest.mock import patch
from lab_benchmark import cpu_load, cooldown, verify_throttle, PreflightBlocked

class ThermalTests(unittest.TestCase):
    @patch("lab_benchmark.time.sleep")
    @patch("lab_benchmark.cpu_ticks", side_effect=[(100,80),(200,170)])
    def test_cpu_load(self, ticks, sleep):
        self.assertEqual(cpu_load(), 10)

    @patch("lab_benchmark.time.sleep")
    @patch("lab_benchmark.cpu_ticks", side_effect=[(100,80),(100,80)])
    def test_invalid_cpu_ticks(self, ticks, sleep):
        with self.assertRaises(ValueError):
            cpu_load()

    @patch("lab_benchmark.cpu_load", return_value=5)
    @patch("lab_benchmark.gate", return_value={"cpu_c":69,"gpu_c":48})
    def test_ready(self, gate, load):
        self.assertEqual(cooldown()["cpu_busy_percent"],5)

    @patch("lab_benchmark.cpu_load", return_value=5)
    @patch("lab_benchmark.gate", return_value={"cpu_c":77,"gpu_c":48})
    def test_hot(self, gate, load):
        with self.assertRaises(PreflightBlocked):
            cooldown()

    @patch("lab_benchmark.cpu_load", return_value=70)
    @patch("lab_benchmark.gate", return_value={"cpu_c":60,"gpu_c":48})
    def test_busy(self, gate, load):
        with self.assertRaises(PreflightBlocked):
            cooldown()

    @patch("lab_benchmark.throttle_counts",return_value={"cpu0":123})
    def test_changed_throttle(self, counts):
        verify_throttle({"cpu0":123})
        with self.assertRaises(ValueError):
            verify_throttle({"cpu0":122})
