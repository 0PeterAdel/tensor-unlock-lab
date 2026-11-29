import tempfile
import unittest
from pathlib import Path
from lab_backup import create_snapshot
from lab_rehearsal import rehearse

class RehearsalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/"source"
        self.file=self.root/"etc/default/limine"
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b"baseline")
        self.file.chmod(0o644)
        self.snapshot=Path(self.tmp.name)/"snapshot"
        create_snapshot(self.snapshot,self.root)

    def test_restore_all_scenarios(self):
        result=rehearse(self.snapshot)
        self.assertEqual(result["status"],"PASS")
        self.assertEqual([r["affected"] for r in result["scenarios"]],[1,1,1,3])
        self.assertTrue(all(r["status"]=="PASS" for r in result["scenarios"]))
        self.assertEqual(self.file.read_bytes(),b"baseline")
        self.assertFalse(result["execution_allowed"])
        self.assertFalse(result["recovery_verified"])

    def test_tampered_backup(self):
        (self.snapshot/"config-01.bin").write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            rehearse(self.snapshot)

    def test_repeated_rehearsal(self):
        self.assertEqual(rehearse(self.snapshot),rehearse(self.snapshot))
