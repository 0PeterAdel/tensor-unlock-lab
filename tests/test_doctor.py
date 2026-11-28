from pathlib import Path
import runpy
import subprocess
import unittest
from unittest.mock import patch

CLI = Path(__file__).resolve().parents[1] / "tensorctl"
doctor = runpy.run_path(str(CLI))["doctor"]

class DoctorTests(unittest.TestCase):
    @patch("subprocess.run")
    def test_inventory(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout=
            "NVIDIA GeForce RTX 4060 Laptop GPU, 00000000:01:00.0, 0x28E010DE, 615.78.08, 8188, 7000, 50, 80, 0\n", stderr="")
        data = doctor()
        self.assertEqual(data["gpus"][0]["name"], "NVIDIA GeForce RTX 4060 Laptop GPU")
        self.assertEqual(data["gpus"][0]["memory.total"], "8188")
        self.assertTrue(run.call_args.kwargs["check"])
        self.assertEqual(run.call_args.args[0][0], "nvidia-smi")

    @patch("subprocess.run")
    def test_malformed_inventory(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout="invalid\n", stderr="")
        with self.assertRaises(ValueError):
            doctor()

    @patch("subprocess.run")
    def test_empty_inventory(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with self.assertRaises(ValueError):
            doctor()
    @patch("subprocess.run")
    def test_empty_inventory(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with self.assertRaises(ValueError):
            doctor()

    @patch("subprocess.run")
    def test_malformed_multi_gpu_inventory(self, run):
        run.return_value = subprocess.CompletedProcess(
            [],
            0,
            stdout=(
                "NVIDIA GeForce RTX 4060 Laptop GPU, 00000000:01:00.0, 0x28E010DE, 615.78.08, 8188, 7000, 50, 80, 0\n"
                "NVIDIA GeForce RTX 4090, 00000000:02:00.0, malformed_row\n"
            ),
            stderr="",
        )
        with self.assertRaises(ValueError):
            doctor()
        self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
