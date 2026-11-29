import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lab_setup import normalize_pci, parse_targets, fingerprint, secure_boot, plan

class SetupPlanTests(unittest.TestCase):
    def test_address(self):
        self.assertEqual(normalize_pci("00000000:01:00.0"), "0000:01:00.0")
        self.assertEqual(normalize_pci("0000:AB:1F.7"), "0000:ab:1f.7")
        self.assertEqual(normalize_pci("00000001:01:00.0"), "0001:01:00.0")
        for bad in ("all", "0000:01:00.8", "10000:01:00.0", "00010000:01:00.0", "0000:01:20.0", "0000:01:00x0", "0000:01:00\\.0", None):
            with self.assertRaises(ValueError):
                normalize_pci(bad)

    def test_absent(self):
        self.assertEqual(parse_targets("quiet")["state"],"absent")
        self.assertEqual(parse_targets(None)["state"],"unknown")

    def test_targets(self):
        self.assertEqual(parse_targets("quiet gpu_unlock.targets=0000:01:00.0")["targets"],["0000:01:00.0"])
        self.assertEqual(parse_targets("gpu_unlock.targets=all")["state"],"all")
        self.assertEqual(parse_targets("gpu_unlock.targets=all,0000:01:00.0")["state"],"invalid")
        self.assertEqual(parse_targets("gpu_unlock.targets=all gpu_unlock.targets=all")["state"],"ambiguous")
        self.assertEqual(parse_targets("gpu_unlock.targets=0000:01:00.0,00000000:01:00.0")["state"],"ambiguous")

    def test_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"a").write_bytes(b"hello")
            self.assertEqual(fingerprint(root,"/a")["sha256"],"2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824")
            (root/"b").symlink_to(root/"a")
            self.assertEqual(fingerprint(root,"/b")["state"],"symlink_review_required")
            self.assertEqual(fingerprint(root,"/c")["state"],"absent")

    def test_secure_boot(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            path=root/"sys/firmware/efi/efivars"
            path.mkdir(parents=True)
            self.assertEqual(secure_boot(root),"unknown")
            (path/"SecureBoot-8be4df61-93ca-11d2-aa0d-00e098032b8c").write_bytes(bytes([7,0,0,0,1]))
            self.assertEqual(secure_boot(root),"enabled")

    @patch("lab_setup.os.geteuid",return_value=1000)
    @patch("lab_setup.platform.system",return_value="Linux")
    def test_plan_never_authorizes(self, system, uid):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def write(p,s):
                f=root/p
                f.parent.mkdir(parents=True,exist_ok=True)
                f.write_text(s)
            write("sys/class/dmi/id/product_name","Predator PHN16-72")
            write("proc/cmdline","gpu_unlock.targets=0000:01:00.0")
            write("sys/module/gpu_unlock/parameters/targets","0000:01:00.0")
            inventory={"gpus":[{"pci.bus_id":"00000000:01:00.0","pci.device_id":"0x28E010DE"}]}
            result=plan(inventory,root)
            self.assertTrue(result["reference_profile_match"])
            self.assertEqual(result["configuration_state"],"TARGET_CONFIGURED")
            self.assertFalse(result["execution_allowed"])
            self.assertEqual(result["status"],"PLAN_ONLY")
            write("sys/module/gpu_unlock/parameters/targets","00000000:01:00.0")
            self.assertTrue(plan(inventory,root)["module_target_matches_gpu"])
            self.assertFalse(plan({"gpus":[]},root)["reference_profile_match"])
