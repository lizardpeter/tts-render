import unittest
from native_alignment import align

class AlignmentTests(unittest.TestCase):
    def test_monotonic_path_with_subword(self):
        logits = [[[8 if j == x else -8 for j in range(3)] for _ in range(6)]
                  for x in [0, 0, 1, 1, 2, 2]]
        result = align(logits, [0, 1, 1], ["Have", "INSANE"],
                       frame_samples=2048, sample_rate=44100, chunk_start_sample=4096)
        self.assertEqual([(w["start_sample"],w["end_sample"]) for w in result["words"]],
                         [(4096,8192),(8192,16384)])
    def test_clamps_last_frame(self):
        result = align([[[4]],[[4]]],[0],["Hello"],frame_samples=2048,
                       sample_rate=44100,audio_end_sample=3500)
        self.assertEqual(result["words"][0]["end_sample"],3500)
    def test_rejects_invalid_inputs(self):
        for logits, mapping in [([[[1,2]]],[0,1]),([[[float("nan")]]],[0]),
                                ([[[1,2]],[[1,2]]],[0,2])]:
            with self.assertRaises(ValueError):
                align(logits,mapping,["Hello"],frame_samples=2048,sample_rate=44100)

if __name__ == "__main__":
    unittest.main()
