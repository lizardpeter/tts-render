# Creator 01 — Medium-Deep Creator

**Preferred voice identity, explicitly selected by the user on December 2, 2026.** Preserve the timbre, accent and vocal character while correcting unnatural interword pacing. Approval applies to this exact stock-runtime take, not the similarly named single-chunk take or the seed alone.

[Original source artifact](https://github.com/lizardpeter/tts-render/actions/runs/47012771285/artifacts/15677561203). The SHA-256 values in profile.json were calculated from the user's uploaded ZIP, not inferred from the name.

The original WAVs are archived without editing. The archive workflow checks both hashes before committing them. The runtime generated two chunks; the second reached its duration limit. The total raw length is 50.34 seconds, with a 39.1-second trailing low-energy interval detected by the original audit. The user also reported unnatural smaller pauses between words. These are known defects, not preferred stylistic features.

## Intended script (not a verified spoken transcript)

Have you ever heard of these INSANE spots on Modern Warfare 3 maps?!? Today we’re going to be taking a look at the top five infected spots in MW3. Let’s jump into it. At number five we have Renaissance.

## Next steps

- Use the original raw audio as the source of truth for this voice's identity.
- Review the first chunk (0–10.3561 s) and determine a clean excerpt, checking the actual spoken words rather than assuming the script was followed.
- Encode that excerpt plus its exact transcript into a reusable .voice.gguf profile, then compare across new scripts.
- Keep the unmodified source and profile separate. Do not clone the long quiet tail or treat this take as production-ready.
- Do not substitute a different voice simply because its generation terminates normally.
