import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lab_package_bundle import create_bundle, verify_bundle, stream_file

class PackageBundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.cache=self.root/"cache"
        self.cache.mkdir()
        self.dest=self.root/"bundle"
        self.pkg=self.cache/"linux-7.2-1-x86_64.pkg.tar.zst"
        self.pkg.write_bytes(b"fixture")
        self.sig=self.pkg.with_name(self.pkg.name+".sig")
        self.sig.write_bytes(b"test signature")

    @patch("lab_package_bundle.identity",return_value=("linux","7.2-1"))
    def test_partial(self, identity):
        result=create_bundle(self.dest,{"linux":"7.2-1","dkms":"3-1"},[self.cache],"x86_64")
        self.assertEqual(result["status"],"PARTIAL")
        self.assertEqual(result["missing_packages"],["dkms"])
        self.assertEqual(result["copied"],1)
        self.assertFalse(result["execution_allowed"])
        self.assertFalse(result["signature_trust_verified"])

    @patch("lab_package_bundle.identity",return_value=("linux","7.2-1"))
    def test_complete_and_tamper(self, identity):
        self.assertEqual(create_bundle(self.dest,{"linux":"7.2-1"},[self.cache],"x86_64")["status"],"PASS")
        (self.dest/self.pkg.name).write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            verify_bundle(self.dest)

    @patch("lab_package_bundle.identity",return_value=("linux","wrong"))
    def test_wrong_identity(self, identity):
        result=create_bundle(self.dest,{"linux":"7.2-1"},[self.cache],"x86_64")
        self.assertEqual(result["copied"],0)
        self.assertEqual(result["status"],"PARTIAL")

    @patch("lab_package_bundle.identity",return_value=("linux","7.2-1"))
    def test_signature_tamper(self, identity):
        create_bundle(self.dest,{"linux":"7.2-1"},[self.cache],"x86_64")
        (self.dest/self.sig.name).write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            verify_bundle(self.dest)

    def test_symlink(self):
        path=self.root/"link"
        path.symlink_to(self.pkg)
        with self.assertRaises(OSError):
            stream_file(path)
