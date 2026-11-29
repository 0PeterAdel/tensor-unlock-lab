import unittest
from lab_community import parse_inventory
from lab_portable import protocol, validate_rows, recommend, SAMPLES

GPU="NVIDIA GeForce RTX 3060, 0x250410DE, 8.6, 615.78.08, 12288, 11000, 45, 170, 2"

def fixture(free=11000):
    g=parse_inventory(GPU)[0]
    g["memory_free_mib"]=free
    return g

def rows(plan):
    return [{"size":n,"precision":p,"wall_seconds":[.001 if p=="fp32" else .0005]*SAMPLES,
             "peak_allocated_mib":16,"exact_match":True,"finite":True}
             for n in plan["sizes"] for p in plan["precisions"]]

class PortableTests(unittest.TestCase):
    def test_memory_tiers(self):
        self.assertEqual(protocol(fixture(2200))["sizes"],[256,512])
        self.assertEqual(protocol(fixture(4000))["sizes"],[256,512,1024])
        self.assertEqual(protocol(fixture())["sizes"],[256,512,1024,2048])
    def test_insufficient(self):
        with self.assertRaises(ValueError):
            protocol(fixture(1000))
    def test_ampere_no_fp8(self):
        self.assertEqual(protocol(fixture())["precisions"],["fp32","fp16","bf16","tf32"])
    def test_unknown(self):
        g=fixture()
        g["compute_capability"]="99.0"
        with self.assertRaises(ValueError):
            protocol(g)
    def test_invalid_grid(self):
        p=protocol(fixture())
        with self.assertRaises(ValueError):
            validate_rows(p,rows(p)[:-1])
    def test_nonfinite_time(self):
        p=protocol(fixture())
        r=rows(p)
        r[0]["wall_seconds"][0]=float("nan")
        with self.assertRaises(ValueError):
            validate_rows(p,r)
    def test_select(self):
        p=protocol(fixture())
        self.assertEqual(recommend(validate_rows(p,rows(p)),p["sizes"])[0]["precision"],"fp16")
    def test_reject_wrong(self):
        p=protocol(fixture())
        r=rows(p)
        for item in r:
            if item["precision"]!="fp32":
                item["exact_match"]=False
        self.assertEqual(recommend(validate_rows(p,r),p["sizes"])[0]["precision"],"fp32")
    def test_baseline_failure(self):
        p=protocol(fixture())
        r=rows(p)
        r[0]["finite"]=False
        with self.assertRaises(ValueError):
            recommend(validate_rows(p,r),p["sizes"])
