import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SOURCE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("cli_installer",SOURCE/"install.py")
installer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)

class InstallTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home=Path(self.tmp.name)

    def test_install_and_remove(self):
        result=installer.install(SOURCE,self.home)
        self.assertEqual(result["status"],"INSTALLED")
        target,link=installer.locations(self.home)
        self.assertTrue(link.is_symlink())
        installer.verify_install(target)
        self.assertEqual(installer.uninstall(self.home)["status"],"REMOVED")
        self.assertFalse(target.exists())
        self.assertFalse(link.is_symlink())

    def test_existing_launcher_preserved(self):
        target,link=installer.locations(self.home)
        link.write_text("unrelated")
        with self.assertRaises(ValueError):
            installer.install(SOURCE,self.home)
        self.assertEqual(link.read_text(),"unrelated")
        self.assertFalse(target.exists())

    def test_modified_install_not_removed(self):
        installer.install(SOURCE,self.home)
        target,link=installer.locations(self.home)
        (target/"NOTICE").write_text("changed")
        with self.assertRaises(ValueError):
            installer.uninstall(self.home)
        self.assertTrue(link.is_symlink())
        self.assertTrue(target.exists())

    def test_failed_smoke_test(self):
        with patch.object(installer.subprocess,"run",side_effect=OSError("failed")):
            with self.assertRaises(OSError):
                installer.install(SOURCE,self.home)
        target,link=installer.locations(self.home)
        self.assertFalse(target.exists())
        self.assertFalse(link.is_symlink())

    def test_upgrade(self):
        installer.install(SOURCE,self.home)
        result=installer.upgrade(SOURCE,self.home)
        target,link=installer.locations(self.home)
        self.assertEqual(result["status"],"UPGRADED")
        self.assertEqual(installer.verify_install(target),installer.verify_install(Path(result["previous_installation"])))
        self.assertTrue(link.is_symlink())

    def test_upgrade_refuses_changed_install(self):
        installer.install(SOURCE,self.home)
        target,link=installer.locations(self.home)
        (target/"NOTICE").write_text("changed")
        with self.assertRaises(ValueError):
            installer.upgrade(SOURCE,self.home)
        self.assertEqual((target/"NOTICE").read_text(),"changed")
        self.assertTrue(link.is_symlink())

    def test_upgrade_smoke_failure_restores_previous(self):
        installer.install(SOURCE,self.home)
        target,link=installer.locations(self.home)
        baseline=installer.verify_install(target)
        original=installer.subprocess.run
        def fail_published(command,**kwargs):
            if str(target/"tensorctl") in command:
                raise OSError("published smoke failure")
            return original(command,**kwargs)
        with patch.object(installer.subprocess,"run",side_effect=fail_published):
            with self.assertRaises(OSError):
                installer.upgrade(SOURCE,self.home)
        self.assertEqual(installer.verify_install(target),baseline)
        self.assertTrue(link.is_symlink())
