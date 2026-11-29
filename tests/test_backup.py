import tempfile
import unittest
from pathlib import Path
from lab_backup import create_snapshot, verify_snapshot
from lab_setup import CONFIGS

class BackupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / "root"
        self.root.mkdir()
        self.dest = self.base / "snapshot"
        self.source = self.root / CONFIGS[0].lstrip("/")
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b"fixture configuration")

    def test_roundtrip(self):
        result = create_snapshot(self.dest,self.root)
        self.assertEqual(result["captured"],1)
        self.assertEqual(result["absent"],3)
        self.assertFalse(result["recovery_verified"])
        self.assertFalse(result["execution_allowed"])
        self.assertEqual(verify_snapshot(self.dest),result)
        self.assertEqual(self.source.read_bytes(),b"fixture configuration")

    def test_existing_destination(self):
        self.dest.mkdir()
        with self.assertRaises(FileExistsError):
            create_snapshot(self.dest,self.root)

    def test_tampered_file(self):
        create_snapshot(self.dest,self.root)
        (self.dest/"config-01.bin").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            verify_snapshot(self.dest)

    def test_extra_file(self):
        create_snapshot(self.dest,self.root)
        (self.dest/"extra").touch()
        with self.assertRaises(ValueError):
            verify_snapshot(self.dest)

    def test_symlink(self):
        target = self.base/"target"
        target.write_bytes(b"not allowed")
        self.source.unlink()
        self.source.symlink_to(target)
        with self.assertRaises(ValueError):
            create_snapshot(self.dest,self.root)

    def test_missing_file(self):
        create_snapshot(self.dest,self.root)
        (self.dest/"config-01.bin").unlink()
        with self.assertRaises(FileNotFoundError):
            verify_snapshot(self.dest)

    def test_permissions(self):
        create_snapshot(self.dest,self.root)
        self.assertEqual(self.dest.stat().st_mode & 0o777,0o700)
        self.assertEqual((self.dest/"config-01.bin").stat().st_mode & 0o777,0o600)
        (self.dest/"config-01.bin").chmod(0o644)
        with self.assertRaises(ValueError):
            verify_snapshot(self.dest)
