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
