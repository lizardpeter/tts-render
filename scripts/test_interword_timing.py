import unittest
from audit_interword_timing import script_words,boundary_map,gaps_for,summarize
class TestTiming(unittest.TestCase):
    def test_short_pauses_and_punctuation(self):
        words=[(0,.2,"we"),(.26,.4,"go"),(.55,.7,"now"),(1.1,1.3,"yes")]
        kinds=boundary_map(script_words("We go now. Yes"),words)
        r=summarize(gaps_for(words,kinds,[(.21,.25),(.42,.54),(.8,1.0)]))
        self.assertEqual(r["counts_by_gap_ms"]["50-100"],1)
        self.assertEqual(r["counts_by_gap_ms"]["150-200"],1)
        self.assertEqual(len(r["review_candidates"]),2)
        self.assertEqual(r["all_boundaries"][-1]["kind"],"sentence")
    def test_contractions_and_acronyms(self):
        self.assertEqual(boundary_map(script_words("We're in MW3."),[(0,.1,"we"),(.1,.2,"'re"),(.2,.3,"in"),(.3,.4,"m"),(.4,.5,"w"),(.5,.6,"three")]),["within_word","within_phrase","within_phrase","within_phrase","within_phrase"])
    def test_wrong_transcript_rejected(self):
        with self.assertRaises(ValueError):boundary_map(script_words("go now"),[(0,1,"gone")])
    def test_quiet_outside_boundary_not_counted(self):
        g=gaps_for([(0,.2,"a"),(.3,.5,"b")],["within_phrase"],[(.1,.19),(.21,.26),(.31,.4)])[0]
        self.assertEqual(g["gap_ms"],100)
        self.assertEqual(g["quiet_ms"],50)
if __name__=="__main__":unittest.main()
