import unittest
from drama3_retry_gate import termination,defects,pick_first
class RetryTests(unittest.TestCase):
    def test_stop_and_accounting(self):
        self.assertTrue(termination("RETRY_TELEMETRY stop=1 frames=10 limit=540 samples=20480",20480)[0])
        self.assertFalse(termination("RETRY_TELEMETRY stop=0 frames=10 limit=540 samples=20480",20480)[0])
        self.assertFalse(termination("RETRY_TELEMETRY stop=1 frames=10 limit=10 samples=20480",20480)[0])
        self.assertFalse(termination("RETRY_TELEMETRY stop=1 frames=10 limit=540 samples=20480",20479)[0])
    def test_short_pause_is_not_failure(self):
        r=dict(natural_stop=True,asr_confident=True,wer=0,duration=12,valid_signal=True,max_internal_ms=559,quiet_50_149=99)
        self.assertEqual(defects(r),[])
        r["max_internal_ms"]=2000
        self.assertIn("extended internal quiet",defects(r))
    def test_order_and_failure(self):
        a={"seed":124,"issues":["bad"],"eligible":False}
        b={"seed":42,"issues":[],"eligible":True}
        c={"seed":927,"issues":[],"eligible":True}
        self.assertEqual(pick_first([c,a,b]),b)
        self.assertIsNone(pick_first([a]))
if __name__=="__main__":unittest.main()
