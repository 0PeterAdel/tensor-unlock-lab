import unittest
from lab_autotune import select, validate_accuracy, TOKENS

def candidates():
    return [{"microbatch":b,"wall_seconds":[t]*5,"peak_allocated_mib":1000,
             "accuracy_pass":True} for b,t in ((1,.4),(2,.2),(4,.3))]

class AutoTuneTests(unittest.TestCase):
    def test_best_valid(self):
        self.assertEqual(select(candidates())["selected_microbatch"],2)

    def test_accuracy_rejects_fastest(self):
        rows=candidates()
        rows[1]["accuracy_pass"]=False
        self.assertEqual(select(rows)["selected_microbatch"],4)

    def test_small_gain_retains_baseline(self):
        rows=candidates()
        rows[1]["wall_seconds"]=[.299]*5
        self.assertEqual(select(rows)["selected_microbatch"],4)

    def test_reference_failure(self):
        rows=candidates()
        rows[-1]["accuracy_pass"]=False
        with self.assertRaises(ValueError):
            select(rows)

    def test_nonfinite_timing(self):
        rows=candidates()
        rows[0]["wall_seconds"][0]=float("nan")
        with self.assertRaises(ValueError):
            select(rows)

    def test_incomplete_grid(self):
        with self.assertRaises(ValueError):
            select(candidates()[:-1])

class AccuracyDiagnosticTests(unittest.TestCase):
    def fixture(self):
        return {"accuracy_pass":True,"accuracy":{
            "logit_values":TOKENS*10,"positions":TOKENS,"nonfinite_values":0,
            "outside_tolerance_values":0,"top1_mismatches":0,
            "max_abs_error":0.02,"mean_abs_error":0.001}}

    def test_valid_diagnostics(self):
        validate_accuracy(self.fixture(),10)

    def test_top1_rejection(self):
        row=self.fixture()
        row["accuracy"]["top1_mismatches"]=1
        row["accuracy_pass"]=False
        validate_accuracy(row,10)

    def test_inconsistent_verdict(self):
        row=self.fixture()
        row["accuracy"]["outside_tolerance_values"]=1
        with self.assertRaises(ValueError):
            validate_accuracy(row,10)

    def test_incomplete_coverage(self):
        row=self.fixture()
        row["accuracy"]["logit_values"]-=1
        with self.assertRaises(ValueError):
            validate_accuracy(row,10)

    def test_nonfinite_diagnostics(self):
        row=self.fixture()
        row["accuracy"]["nonfinite_values"]=1
        row["accuracy_pass"]=False
        with self.assertRaises(ValueError):
            validate_accuracy(row,10)
        row["accuracy"]["max_abs_error"]=None
        row["accuracy"]["mean_abs_error"]=None
        validate_accuracy(row,10)

class PrecisionAuditTests(unittest.TestCase):
    def grid(self):
        from lab_autotune import audit_grid
        return [{"precision":p,"microbatch":b,"output_sha256":"a"*64,
                 **AccuracyDiagnosticTests().fixture()} for p,b in audit_grid()]

    def test_diagnostic_only(self):
        from lab_autotune import validate_audit
        result=validate_audit(self.grid(),10)
        self.assertFalse(result["selection_performed"])
        self.assertFalse(result["settings_applied"])

    def test_missing_arm(self):
        from lab_autotune import validate_audit
        with self.assertRaises(ValueError):
            validate_audit(self.grid()[:-1],10)

    def test_invalid_hash(self):
        from lab_autotune import validate_audit
        rows=self.grid()
        rows[0]["output_sha256"]="x"*64
        with self.assertRaises(ValueError):
            validate_audit(rows,10)

    def test_disagreement_is_recorded(self):
        from lab_autotune import validate_audit
        rows=self.grid()
        rows[-1]["accuracy"]["top1_mismatches"]=5
        rows[-1]["accuracy_pass"]=False
        self.assertFalse(validate_audit(rows,10)["comparisons"][-1]["accuracy_pass"])


class PrecisionCompareTests(unittest.TestCase):
    def pair(self, root):
        import json
        from lab_autotune import MODEL, REVISION, RTOL, ATOL, audit_grid
        paths=[]
        for mode in ("stock","unlocked"):
            rows=PrecisionAuditTests().grid()
            for row in rows:
                row["accuracy"]["logit_values"]=TOKENS*49152
            data={"status":"PASS","phase":"complete","case":"fp32-reference-audit",
                  "settings_applied":False,"source_sha256":"a"*64,"candidate_sha256":"b"*64,
                  "vocab_size":49152,
                  "initial":{"power_cap_w":80,"pci_id":"0x28E010DE","compute_capability":"8.9","system_model":"Predator PHN16-72"},
                  "protocol":{"schema":1,"audit":"fp32-reference","model":MODEL,"revision":REVISION,
                    "mode":mode,"sequence":512,"total_sequences":4,"seed":20261128,"vocab_size":49152,
                    "rtol":RTOL,"atol":ATOL,"reference":"fp32-batch4","tf32":False,
                    "torch":"test","cuda":"test","gpu":"test","input_sha256":"c"*64},
                  "result":{"reference":"fp32-batch4","comparisons":rows,
                    "settings_applied":False,"selection_performed":False}}
            p=root/(mode+".json")
            p.write_text(json.dumps(data))
            paths.append(p)
        return paths

    def test_matched(self):
        import tempfile
        from pathlib import Path
        from lab_report import compare_precision
        with tempfile.TemporaryDirectory() as d:
            result=compare_precision(*self.pair(Path(d)))
            self.assertTrue(result["fp32_batch4_reference_hash_equal"])
            self.assertEqual(len(result["comparisons"]),6)

    def test_mode_swap(self):
        import tempfile
        from pathlib import Path
        from lab_report import compare_precision
        with tempfile.TemporaryDirectory() as d:
            a,b=self.pair(Path(d))
            with self.assertRaises(ValueError):
                compare_precision(b,a)

    def test_source_mismatch(self):
        import tempfile,json
        from pathlib import Path
        from lab_report import compare_precision
        with tempfile.TemporaryDirectory() as d:
            a,b=self.pair(Path(d))
            data=json.loads(b.read_text())
            data["source_sha256"]="d"*64
            b.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                compare_precision(a,b)

    def test_protocol_mismatch(self):
        import tempfile,json
        from pathlib import Path
        from lab_report import compare_precision
        with tempfile.TemporaryDirectory() as d:
            a,b=self.pair(Path(d))
            data=json.loads(b.read_text())
            data["protocol"]["input_sha256"]="d"*64
            b.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                compare_precision(a,b)
