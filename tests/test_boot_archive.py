import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from lab_boot_archive import verify_boot_archive, rehearse_boot_archive, ARCHIVE
from unittest.mock import patch

class BootArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def checksum(self):
        p=self.root/"SHA256SUMS"
        p.write_text(hashlib.sha256((self.root/ARCHIVE).read_bytes()).hexdigest()+"  "+ARCHIVE+"\n")
        p.chmod(0o600)

    def make_archive(self, names=("EFI/BOOT/BOOTX64.EFI",), link=False):
        p=self.root/ARCHIVE
        with tarfile.open(p,"w") as tar:
            for name in names:
                item=tarfile.TarInfo(name)
                if link:
                    item.type=tarfile.SYMTYPE
                    item.linkname="/etc/passwd"
                    tar.addfile(item)
                else:
                    item.size=4
                    tar.addfile(item,io.BytesIO(b"test"))
        p.chmod(0o600)
        self.checksum()

    def test_valid(self):
        self.make_archive()
        result=verify_boot_archive(self.root)
        self.assertEqual(result["status"],"PASS")
        self.assertFalse(result["recovery_verified"])
        self.assertFalse(result["execution_allowed"])

    def test_hash_mismatch(self):
        self.make_archive()
        with (self.root/ARCHIVE).open("ab") as f:
            f.write(bytes(512))
        with self.assertRaises(ValueError):
            verify_boot_archive(self.root)

    def test_paths(self):
        for name in ("../escape","/absolute","EFI/../escape","EFI//bad"):
            with self.subTest(name=name):
                self.make_archive((name,"EFI/boot.efi"))
                with self.assertRaises(ValueError):
                    verify_boot_archive(self.root)

    def test_link(self):
        self.make_archive(link=True)
        with self.assertRaises(ValueError):
            verify_boot_archive(self.root)

    def test_duplicate_case(self):
        self.make_archive(("EFI/boot.efi","efi/BOOT.EFI"))
        with self.assertRaises(ValueError):
            verify_boot_archive(self.root)

    def test_missing_efi(self):
        self.make_archive(("vmlinuz",))
        with self.assertRaises(ValueError):
            verify_boot_archive(self.root)

    def test_trailing_data(self):
        self.make_archive()
        with (self.root/ARCHIVE).open("ab") as f:
            f.write(b"x"*512)
        self.checksum()
        with self.assertRaises(ValueError):
            verify_boot_archive(self.root)

    def test_public_archive(self):
        self.make_archive()
        (self.root/ARCHIVE).chmod(0o644)
        with self.assertRaises(ValueError):
            verify_boot_archive(self.root)

    def test_rehearsal(self):
        self.make_archive(("EFI/BOOT/BOOTX64.EFI","initramfs.img"))
        with patch("lab_boot_archive.Path.home",return_value=self.root), patch("lab_boot_archive.os.geteuid",return_value=1000):
            result=rehearse_boot_archive(self.root)
        self.assertEqual(result["restored_files"],2)
        self.assertEqual(result["restored_hashes_verified"],2)
        self.assertEqual(result["restored_bytes"],8)
        self.assertTrue(result["fixture_cleaned"])
        self.assertFalse(result["recovery_verified"])
        self.assertEqual(set(p.name for p in self.root.iterdir()),{ARCHIVE,"SHA256SUMS"})

    def test_rehearsal_rejects_unsafe(self):
        self.make_archive(("../outside.efi",))
        with patch("lab_boot_archive.os.geteuid",return_value=1000):
            with self.assertRaises(ValueError):
                rehearse_boot_archive(self.root)

    def test_rehearsal_root_refused(self):
        with patch("lab_boot_archive.os.geteuid",return_value=0):
            with self.assertRaises(ValueError):
                rehearse_boot_archive(self.root)
