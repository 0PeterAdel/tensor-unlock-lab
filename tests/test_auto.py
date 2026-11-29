import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lab_auto import auto_plan,run_auto

class AutoTests(unittest.TestCase):
    def test_offline(self):
        with patch("lab_auto.discover",return_value={"recommended_route":"offline-only","blockers":[]}):
            self.assertFalse(auto_plan()["portable_candidate"])
    def test_blocked_creates_report_without_execution(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"run"
            with patch("lab_auto.auto_plan",return_value={"portable_candidate":False,"blockers":["test"]}),patch("lab_auto.run_portable") as runner:
                result=run_auto(p)
            runner.assert_not_called()
            self.assertEqual(result["status"],"BLOCKED")
            self.assertEqual(json.loads((p/"summary.json").read_text())["phase"],"discovery")
    def test_success_creates_profile(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"run"
            with patch("lab_auto.auto_plan",return_value={"portable_candidate":True}),patch("lab_auto.run_portable",return_value={"status":"PASS"}),patch("lab_auto.export_profile",return_value={"recommendations":[]}):
                result=run_auto(p)
            self.assertEqual(result["status"],"PASS")
            self.assertTrue((p/"profile.json").exists())
            self.assertFalse(result["settings_applied"])
    def test_refuse_existing_directory(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileExistsError):
                run_auto(Path(d))
    def test_failure_report(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"run"
            with patch("lab_auto.auto_plan",return_value={"portable_candidate":True}),patch("lab_auto.run_portable",side_effect=ValueError("gate")):
                with self.assertRaises(ValueError):
                    run_auto(p)
            self.assertEqual(json.loads((p/"summary.json").read_text())["status"],"FAILED")
