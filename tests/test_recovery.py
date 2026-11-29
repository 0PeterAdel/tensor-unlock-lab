import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lab_backup import create_snapshot
from lab_recovery import scan_boot, kernel_inventory, boot_inventory, rollback_plan

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/"system"
        self.root.mkdir()
        self.snapshot=Path(self.tmp.name)/"snapshot"

    def write(self, relative, data=b"test"):
        p=self.root/relative
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(data)
        return p

    def test_scan(self):
        self.write("boot/EFI/Linux/test.efi")
        self.write("boot/initramfs-test.img")
        self.write("boot/unrelated.txt")
        result=scan_boot(self.root,"/boot")
        self.assertEqual(result["state"],"scanned")
        self.assertEqual([r["path"] for r in result["artifacts"]],
                         ["/boot/EFI/Linux/test.efi","/boot/initramfs-test.img"])

    def test_symlink(self):
        p=self.write("boot/vmlinuz-test")
        (p.parent/"alias.efi").symlink_to(p)
        self.assertEqual(scan_boot(self.root,"/boot")["state"],"review_required")

    def test_absent(self):
        self.assertEqual(scan_boot(self.root,"/efi")["state"],"absent")

    @patch("lab_recovery.Path.lstat",side_effect=PermissionError("Access denied"))
    def test_inaccessible_root_is_not_absent(self, lstat):
        result=scan_boot(self.root,"/boot/efi")
        self.assertEqual(result["state"],"review_required")
        self.assertTrue(result["issues"])

    def test_not_directory(self):
        self.write("boot")
        self.assertEqual(scan_boot(self.root,"/boot")["state"],"review_required")

    @patch("lab_recovery.MAX_ENTRIES",1)
    def test_bounded_scan(self):
        self.write("boot/one.efi")
        self.write("boot/two.efi")
        self.assertEqual(scan_boot(self.root,"/boot")["state"],"review_required")

    @patch("lab_recovery.os.geteuid",return_value=1000)
    @patch("lab_recovery.platform.system",return_value="Linux")
    def test_inventory_never_authorizes(self, system, uid):
        (self.root/"usr/lib/modules/7.0-test").mkdir(parents=True)
        (self.root/"usr/lib/modules/.old").mkdir()
        self.assertEqual(kernel_inventory(self.root),["7.0-test"])
        result=boot_inventory(self.root)
        self.assertFalse(result["execution_allowed"])
        self.assertFalse(result["recovery_verified"])

    def test_rollback_diff(self):
        changed=self.write("etc/default/limine")
        missing=self.write("etc/mkinitcpio.conf")
        create_snapshot(self.snapshot,self.root)
        changed.write_bytes(b"changed")
        missing.unlink()
        new=self.write("etc/kernel/cmdline")
        result=rollback_plan(self.snapshot,self.root)
        self.assertEqual([r["action"] for r in result["changes"]],
            ["REVIEW_CHANGED_FILE","REVIEW_MISSING_FILE","UNCHANGED_ABSENT","REVIEW_NEW_FILE"])
        self.assertEqual(changed.read_bytes(),b"changed")
        self.assertFalse(missing.exists())
        self.assertTrue(new.exists())
        self.assertFalse(result["execution_allowed"])

    def test_rollback_tampered(self):
        self.write("etc/default/limine")
        create_snapshot(self.snapshot,self.root)
        (self.snapshot/"config-01.bin").write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            rollback_plan(self.snapshot,self.root)
