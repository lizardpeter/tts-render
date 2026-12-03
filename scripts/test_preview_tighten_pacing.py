import unittest
import numpy as np
from preview_tighten_pacing import tighten
class TestPacing(unittest.TestCase):
    def test_trim(self):
        sr=44100
        speech=np.full(sr,.1)
        x=np.r_[speech,np.zeros(sr),speech,np.zeros(3*sr)]
        y,cuts=tighten(x,sr)
        self.assertEqual(len(cuts),2)
        self.assertEqual(len(y),round(2.44*sr))
        self.assertEqual(np.count_nonzero(y>.09),2*sr)
    def test_preserve_short_pause(self):
        sr=44100
        x=np.r_[np.full(sr,.1),np.zeros(round(.15*sr)),np.full(sr,.1)]
        y,cuts=tighten(x,sr)
        self.assertFalse(cuts)
        np.testing.assert_array_equal(x,y)
    def test_stereo(self):
        x=np.zeros((44100,2))
        x[:22050]=.1
        y,cuts=tighten(x,44100)
        self.assertEqual(y.shape,(31752,2))
if __name__=="__main__":unittest.main()
