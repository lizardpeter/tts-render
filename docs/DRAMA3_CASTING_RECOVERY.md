# Casting recovery and subtle timing audit

Original run 47055654042: 20/24 audition recordings, 17/24 automated passes. Two complete two-seed jobs (bright-creator and calm-confident) failed before uploading; GitHub job logs returned BlobNotFound, so the infrastructure root cause is unknown. Grounded-deep seed 1236 had a 4.07 s internal quiet interval; relaxed-gamer seed 932 had 0.78 s; textured-creator seed 1442 had 5.1% ASR word error rate. These were rejected.

Targeted generation recovery uses one seed per runner (four exact missing seeds, three experimental temperature=0.9 variants of rejected seeds). Keep top-p=1.0, uncapped top-k and the proven mixed precision configuration. Pin the Q8 hash to the archived voice profile. Save per-run memory/cgroup diagnostics and publish audio and failures independently. Temperature changes can alter voice identity, so these are alternative auditions, not repairs to an approved voice. Exact seeds across different CPUs are not guaranteed identical. Do not claim a fix until results are measured.

Independent forced alignment runs across the prior audition bundle, restricted to exact independently verified transcripts. The audit reports 50 ms+ within-phrase gaps and phone duration estimates. A passing audit does not certify naturalness; some gaps are absorbed into adjacent words and listening remains necessary. No timing edits. Original voice files and prior rejected takes remain unchanged.

Paired reference test 47049117249: top-p=1.0 passed both scripts; top-p=0.9 failed MW3 at 24.98 s and 15.4% WER. Do not lower top-p as a generic fix. Separate temperature experiment is exploratory.
