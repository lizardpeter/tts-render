import unittest
from audit_hidden_quiet import classify
class TestHidden(unittest.TestCase):
    def test_contiguous_aligned_words_do_not_hide_quiet(self):
        words=[{"word":"we","start_s":0.1,"end_s":0.5},{"word":"go","start_s":0.5,"end_s":1.2}]
        gaps=[{"after":"we","before":"go","kind":"within_phrase","start_s":.5,"end_s":.5,"gap_ms":0}]
        r=classify([(.44,.56),(.65,.74)],words,[],gaps,1.3)
        self.assertEqual(len(r),2)
        self.assertEqual(r[0]["kind"],"within_phrase")
        self.assertTrue(r[0]["hidden_in_alignment"])
        self.assertEqual(r[1]["kind"],"inside_word")
    def test_long_pause_within_word_retained(self):
        w=[{"word":"go","start_s":.1,"end_s":5}]
        r=classify([(1,4)],w,[],[],5.5)
        self.assertEqual(r[0]["quiet_ms"],3000)
        self.assertEqual(r[0]["kind"],"inside_word")
if __name__=="__main__":unittest.main()
