# Creator-01 controlled prosody experiments

The original voice candidate is preserved. Independent small.en ASR of the original first chunk returned: "Have you ever heard of these insane spots on Modern Warfare 3 maps? Today, we're going to be taking a look at the top five infected spots in MW3." This is an ASR-derived transcript, not human approval. The original second chunk hit the limit and is not used for conditioning.

Baseline reference-conditioned run 47019420154 compares Q8 at temperatures 1.0 and 0.7, top-k 30. The extended workflow uses the exact same prepared reference artifact (15678631521), model revision, and sampling parameters except for the named experiment:
- Q8 0.85, original script, seed 124.
- FP16 0.7, original script, seed 124, top-k 30: precision control against Q8 0.7.
- Q8 0.7, original script, seed 124, top-k 15: sampling control.
- Q8 0.7, unseen script, seeds 124 and 927: voice identity and delivery generalization.

The fixed runtime uses one chunk for bounded short narration. The waveform audit now uses 10 ms frames and records quiet intervals from 80 ms, separately from long gaps, without changing audio. Do not reject ordinary consonant closures or breaths on this signal alone. Every candidate requires natural termination, sample accounting, duration and long-gap checks, and independent ASR. Manual listening across several scripts is required to decide if prosody and identity are acceptable. Same-code whole/streaming decoder test remains the direct isolation of decoder effects. Upstream's published full-precision stage checks are useful context but do not verify this patched run.

Compare matched controls before changing default temperature or precision. A candidate passing the gates is not proof of human-like prosody. Avoid trimming or stretching speech to hide model failures.
