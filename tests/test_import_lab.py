import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from import_lab import verify, install
from stage_lab import SOURCE_PATHS

class ImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "source.zip"
        self.payload = {p: b"// original fixture\n" for p in SOURCE_PATHS}
        rows = [{"path":p,"bytes":len(v),"sha256":hashlib.sha256(v).hexdigest()} for p,v in self.payload.items()]
        self.manifest = json.dumps({"schema":1,"files":rows,"missing":[],"rejected":[]}).encode()
        self.write_archive()

    def write_archive(self, extra=None):
        with zipfile.ZipFile(self.archive,"w") as z:
            for p,v in self.payload.items():
                z.writestr("source/"+p,v)
            z.writestr("manifest.json",self.manifest)
            if extra:
                z.writestr(extra,b"no")
        self.hashes = {"archive_sha":hashlib.sha256(self.archive.read_bytes()).hexdigest(),
                       "manifest_sha":hashlib.sha256(self.manifest).hexdigest()}

    def test_exact_import(self):
        self.assertEqual(install(self.archive,self.root,**self.hashes),len(SOURCE_PATHS))
        for p,v in self.payload.items():
            self.assertEqual((self.root/"research/original"/p).read_bytes(),v)
        with self.assertRaises(ValueError):
            install(self.archive,self.root,**self.hashes)

    def test_wrong_hash(self):
        with self.assertRaises(ValueError):
            verify(self.archive,archive_sha="bad")

    def test_changed_source(self):
        self.payload[SOURCE_PATHS[0]]=b"changed"
        self.write_archive()
        with self.assertRaises(ValueError):
            verify(self.archive,**self.hashes)

    def test_extra_entry(self):
        self.write_archive("../private")
        with self.assertRaises(ValueError):
            verify(self.archive,**self.hashes)

    def test_symlink_destination(self):
        outside=self.root/"outside"
        outside.mkdir()
        (self.root/"research").symlink_to(outside,target_is_directory=True)
        with self.assertRaises(ValueError):
            install(self.archive,self.root,**self.hashes)
        self.assertFalse((outside/"original").exists())
