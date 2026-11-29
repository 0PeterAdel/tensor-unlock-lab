import tempfile
import unittest
from pathlib import Path
from lab_packages import parse_packages, parse_dkms, cache_candidates, inventory

class PackageInventoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache=Path(self.tmp.name)

    def test_parse(self):
        self.assertEqual(parse_packages("linux 7.2-1\nnvidia-utils 615-1\nother 1-1\n"),
                         {"linux":"7.2-1","nvidia-utils":"615-1"})

    def test_malformed(self):
        for data in ("linux", "linux 1-1\nlinux 2-1", "linux ../bad"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_packages(data)

    def test_epoch_and_exact_version(self):
        p=self.cache/"linux-7.2-1-x86_64.pkg.tar.zst"
        p.write_bytes(b"test")
        (self.cache/"linux-7.20-1-x86_64.pkg.tar.zst").write_bytes(b"other")
        rows=cache_candidates("linux","1:7.2-1",self.cache,"x86_64")
        self.assertEqual([r["filename"] for r in rows],[p.name])
        self.assertFalse(rows[0]["signature_file_present"])

    def test_symlink(self):
        p=self.cache/"linux-7.2-1-any.pkg.tar.zst"
        target=self.cache/"target"
        target.write_bytes(b"test")
        p.symlink_to(target)
        self.assertEqual(cache_candidates("linux","7.2-1",self.cache,"x86_64"),[])

    def test_dkms_warnings(self):
        rows=parse_dkms("nvidia/615, 7.2, x86_64: installed (Built modules are missing)\nlinuwu_sense/1: added\n",["7.2"])
        self.assertFalse(rows[0]["clean_installed"])
        self.assertTrue(rows[0]["current_kernel_directory"])
        self.assertFalse(rows[1]["clean_installed"])

    def test_matrix_and_no_authorization(self):
        result=inventory("linux 7.2-1\ngpu-unlock-dkms 2-1",
                         "gpu-unlock/2, 7.2, x86_64: installed\nnvidia/615, 7.2, x86_64: installed\nnvidia/615, 7.1, x86_64: installed (warning)",
                         ["7.2"],self.cache,"x86_64","7.2")
        self.assertEqual(result["kernel_module_matrix"],[{"kernel":"7.2","gpu-unlock":"CLEAN_INSTALLED","nvidia":"CLEAN_INSTALLED"}])
        self.assertEqual(result["packages_without_cache_candidates"],2)
        self.assertFalse(result["dkms"][2]["current_kernel_directory"])
        self.assertFalse(result["recovery_verified"])
        self.assertFalse(result["execution_allowed"])
