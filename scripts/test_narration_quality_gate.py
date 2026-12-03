import unittest
from narration_quality_gate import assess
class TestGate(unittest.TestCase):
    def good(self): return {"termination":"natural","sample_count_matches":True,"chunks":[{}],"audio":{"raw":{"seconds":11,"gaps":[{"kind":"internal","seconds":.4}]}}}
    def test_good(self): self.assertTrue(assess(self.good())["passed"])
    def test_runaway(self):
        x=self.good();x["termination"]="forced_limit";x["audio"]["raw"]["gaps"].append({"kind":"trailing","seconds":39})
        self.assertEqual(len(assess(x)["issues"]),2)
    def test_bad_samples(self):
        x=self.good();x["sample_count_matches"]=False
        self.assertFalse(assess(x)["passed"])
    def test_split(self):
        x=self.good();x["chunks"].append({})
        self.assertFalse(assess(x)["passed"])
    def test_quiet(self):
        x=self.good();x["audio"]["raw"]["gaps"][0]["seconds"]=1
        self.assertFalse(assess(x)["passed"])
