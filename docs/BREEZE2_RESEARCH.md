# Breeze TTS 2 research evaluation

The open weights and self-hosted outputs are noncommercial/research only, not authorized for monetized video production. Code is Apache-2.0. Do not make Breeze a production backend without appropriate license.

Pinned upstream a43d19e718b322e1cb3b2aa66f6d37d7945f4b21. The streaming wrapper explicitly rejects CPU, even without fast flags; the documented direct model.generate API is separate. The research harness uses the unmodified upstream load_runtime (BF16, eager) and prepare_inputs, CFG 4, default generation settings, three male creator descriptions, the same MW3 script, raw float WAV, independent ASR and waveform timing. No silence trim. The cap of 400 generated steps is a bounded short-script test; EOS row evidence is required. CPU feasibility and actual output quality are unverified. Qwen-Audio 3.1 TTS Plus is hosted only, distinct from Apache-2.0 Qwen3-TTS 1.7B.

https://github.com/breezeblue-ai/breeze-tts
https://huggingface.co/BreezeBlue/Breeze-TTS-2
