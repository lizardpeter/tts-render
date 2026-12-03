# Native word timing (experimental)

Reference research: [Drama 3 attention timestamps design](https://github.com/Ranjit246/fish-audio-drama3-tts/blob/vllm-omni/TIMESTAMPS.md). Reported selected heads: L27 H9/H6/H0 and L31 H4/H6/H0. Their utility in our GGUF quantizations remains unverified. Native timing is not currently exposed by our speech.cpp executable.

## Pinned speech.cpp integration points

Upstream commit: 24e54f47902a662d05799b608d5c817fedd78c34.

- src/common/qwen35-decoder.cpp, Qwen35Decoder::attention_mixer: q and k after normalization and RoPE at lines 140-141. Add opt-in graph side outputs for selected heads, excluding reference and history keys. The normal inference graph must remain unchanged when disabled.
- src/families/drama3/prompt.cpp, Prompt::rows: the final user turn is appended independently after reference and history. Record exact tokenizer row positions and map spoken token columns back to source words, excluding instructions, tags, speaker markers and system text. Do not use substring search on token IDs.
- src/families/drama3/synthesizer.cpp, Synthesizer::speak: the final prefill row predicts the first generated audio frame; later single-row text_.run calls predict subsequent frames. Associate each captured query with the frame it predicts. Do not count prompt rows or EOS as audio.
- Use the codec's actual samples per generated frame and native sample rate; 2048 samples at 44100 Hz is approximately 46.44 ms. Offset chunk timestamps by the actual emitted sample count, not text length.
- Export raw capture plus word mapping for debugging. Reference audio may be used only with permission.

## Implemented in this repository

scripts/native_alignment.py: dependency-free monotone path decoder over supplied attention logits, with subword-to-word grouping and sample-domain timing. The decoder is a first-pass baseline, not an exact port of the research's DTW scoring algorithm. It does not capture attention itself. Unit tests use synthetic attention and cannot establish real speech accuracy.

## Acceptance criteria

1. Verify no change to generated PCM with tracing disabled; compare fixed-seed tracing on/off in the same binary and runner.
2. Capture actual target-only logits at all six selected heads; verify tensor dimensions and frame/query indexing.
3. Compare native and reference aligner word boundaries on multiple real clips, including cues and speaker changes; report median and p95 absolute boundary differences, missing words, and duration mismatch.
4. Reject incomplete or invalid traces; never fabricate a timestamp when the transcript or audio is inconsistent.
5. Keep raw native WAV as the canonical sample domain; remap to 48 kHz or editor project frames explicitly.
6. Compare with actual listening/manual timestamps, especially for emphatic delivery, whispering and pauses.

Reference Q6 directed-timing workflow: https://github.com/lizardpeter/tts-render/actions/runs/47005710251. Native attention capture remains outstanding.
