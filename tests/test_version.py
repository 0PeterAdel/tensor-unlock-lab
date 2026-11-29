import subprocess
import sys
import unittest
from pathlib import Path
from lab_version import VERSION

class VersionTests(unittest.TestCase):
    def test_cli_version(self):
        root=Path(__file__).resolve().parents[1]
        out=subprocess.check_output([sys.executable,"-B",str(root/"tensorctl"),"--version"],text=True)
        self.assertEqual(out.strip(),"tensorctl "+VERSION)

    def test_installer_version(self):
        root=Path(__file__).resolve().parents[1]
        out=subprocess.check_output([sys.executable,"-B",str(root/"install.py"),"--version"],text=True)
        self.assertEqual(out.strip(),VERSION)
