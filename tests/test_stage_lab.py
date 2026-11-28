import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from stage_lab import stage

class StageLabTests(unittest.TestCase):
    def test_allowlist_and_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "lab"
            (root / "benchmarks").mkdir(parents=True)
            data = b"print('test')\n"
            (root / "benchmarks/gpu_benchmark.py").write_bytes(data)
            (root / "benchmarks/private.key").write_text("not included")
            (root / "benchmarks/binary").write_bytes(b"\x00")
            (root / "reports").mkdir()
            (root / "reports/private.log").write_text("not included")
            out = Path(temp) / "stage.zip"
            result = stage(root, out)
            self.assertEqual(len(result["files"]), 1)
            self.assertEqual(result["files"][0]["sha256"], hashlib.sha256(data).hexdigest())
            with zipfile.ZipFile(out) as archive:
                self.assertEqual(set(archive.namelist()), {"manifest.json", "source/benchmarks/gpu_benchmark.py"})
                self.assertEqual(json.loads(archive.read("manifest.json")), result)
                self.assertEqual(archive.read("source/benchmarks/gpu_benchmark.py"), data)
            with self.assertRaises(FileExistsError):
                stage(root, out)

    def test_reject_symlink_and_binary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "lab"
            (root / "benchmarks").mkdir(parents=True)
            outside = Path(temp) / "private.py"
            outside.write_text("private")
            (root / "benchmarks/gpu_benchmark.py").symlink_to(outside)
            (root / "benchmarks/extended_precision_v2.py").write_bytes(b"\x00")
            (root / "benchmarks/memory_bandwidth.py").write_text("pass")
            result = stage(root, Path(temp) / "stage.zip")
            self.assertEqual(len(result["files"]), 1)
            self.assertEqual(len(result["rejected"]), 2)

    def test_reject_symlink_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "lab"
            root.mkdir()
            outside = Path(temp) / "outside"
            outside.mkdir()
            (outside / "gpu_benchmark.py").write_text("private")
            (root / "benchmarks").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(ValueError):
                stage(root, Path(temp) / "stage.zip")

    def test_empty_source(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                stage(Path(temp), Path(temp) / "stage.zip")

if __name__ == "__main__":
    unittest.main()
