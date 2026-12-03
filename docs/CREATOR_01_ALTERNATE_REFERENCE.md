# Alternate-reference repair

The first reference contains the opening two sentences of the failing target and inherits an approximately 0.92-second quiet interval. With the original reference, an unrelated script completed naturally and passed the signal gate (9.06 seconds, run 47020270483). This motivates reference selection as a potential repair, not proof of the cause.

Two alternatives are derived without time stretching, pause removal or pitch adjustment:
1. Original opening question only, using independently recognized word boundaries and a second transcription of the extracted contiguous excerpt.
2. Full successful unrelated-script candidate, gated on the prior signal report and an independent exact normalized transcript match. This is a synthetic derivative, not yet an approved replacement voice.

Both generate the same previously failing target using Q8, seed 124, temperature 0.7, top-k 30. No change to the target text or inference parameters, except the reference. Compare natural EOS, WER, quiet runs, and EOS rank against prior exact-target baseline. A different recording alters the acoustic conditioning as well as text overlap, so results cannot isolate text overlap alone. Listening remains necessary to approve identity and prosody. A preparation failure is a rejected candidate, not permission to substitute an unverified transcript.
