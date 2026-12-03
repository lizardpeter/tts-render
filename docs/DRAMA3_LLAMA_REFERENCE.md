# Upstream llama.cpp evaluation

As of 2026-12-03, upstream docs describe Drama 3 voice cloning using a projector containing the codec encoder, but ggml-org/drama-3-GGUF's model card explicitly states its published conversion does not support voice cloning yet. The published files are 36.9 GB Q8_0, 20.6 GB Q4_K_M, 2.94 GB BF16 projector. The source marker is PRIMARY=78e5ab79e49aa9a25abe8799eff2c4d73a1c3216; this differs from the previously identified speech.cpp upstream revision. Therefore the independent comparison is not a controlled runtime-only experiment.

References:
- https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal/tts.md#drama-3
- https://huggingface.co/ggml-org/drama-3-GGUF
- https://huggingface.co/ggml-org/drama-3-GGUF/tree/main

The existing matched voice experiment remains in flight. If the encoder is unavailable, use the independent no-reference stock-voice Q4_K_M and Q8_0 smoke workflow. It preserves the same script and logs model source revision and hashes; do not claim voice identity parity. The Q4 run is primarily a RAM/throughput feasibility check and does not replace Q8 as a quality default. Both use native upstream sampling rather than our patches. No audio trimming. Keep existing production backend unchanged until actual audio is checked.

Hidden waveform audit 47148240980 analyzed all 18 exact-transcript takes with zero errors. Three takes have no internal quiet intervals at least 50 ms: crisp-presenter-1957, textured-creator-629, warm-storyteller-1033. Relaxed-gamer-1751 has 11 short within-phrase/inside-word review candidates (all overlap aligned word spans); smooth-baritone-225 has six; subtle-gravel-1235 has three. These counts include natural consonant closures and require listening; not all are unnatural pauses. The old alignment-only zero-gap result does not rule them out.
