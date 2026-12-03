# Drama 3: high-precision CPU inference on memory-constrained runners

**Status:** Experimental Linux CPU loader; Q4 and Q8 file-backed inference verified. FP16 download verified, file-backed FP16 inference pending. Snapshot of results as of 2026-12-02 (US Eastern time).

## Objective

Evaluate high-quality speech synthesis using the complete Drama 3 mixture-of-experts model on a nominal 4-core, 16 GB RAM GitHub-hosted Ubuntu runner. Preserve checkpoint precision rather than prune experts merely to fit RAM. This is a software runtime and reproducibility benchmark, not a general-purpose hosted audio production service.

## Verified results

Weight-file sizes below are decimal GB; RSS is binary GiB. A successful job validates non-silent, finite, native 44.1 kHz WAV output. Subjective quality and exact script adherence still require listening or independent transcription. Different quantizations and runtimes are not assumed to produce identical audio.

| Checkpoint | GB | Loading method | Result | Evidence |
|---|---:|---|---|---|
| Drama 3 Small IQ3_XXS | 10.46 | audio.cpp CPU | Pass | [Initial benchmark](https://github.com/lizardpeter/blender-render/actions/runs/46730011272) |
| Full Q2 | 17.05 | audio.cpp CPU staged configuration | Pass | [Samples](https://github.com/lizardpeter/blender-render/actions/runs/46986342125/artifacts/15661867931) |
| Full Q3 | 20.33 | audio.cpp CPU staged configuration | Pass | [Samples](https://github.com/lizardpeter/blender-render/actions/runs/46986342125/artifacts/15663431931) |
| Expressive Medium IQ4 | 22.51 | audio.cpp CPU staged configuration | Pass | [Samples](https://github.com/lizardpeter/blender-render/actions/runs/46986342125/artifacts/15663953617) |
| Full Q4, 4-bit backbone | 23.37 | audio.cpp CPU staged configuration | Pass | [Samples](https://github.com/lizardpeter/blender-render/actions/runs/46986342125/artifacts/15661902753) |
| Full Q4, 8-bit backbone | 24.60 | audio.cpp CPU staged configuration | Pass | [Samples](https://github.com/lizardpeter/blender-render/actions/runs/46986342125/artifacts/15662148949) |
| Full Q4, FP32 routers | 24.66 | audio.cpp CPU staged configuration | Pass | [Samples](https://github.com/lizardpeter/blender-render/actions/runs/46986342125/artifacts/15663336900) |
| Full Q4 Enhanced | 25.63 | audio.cpp CPU staged configuration | Pass | [Samples](https://github.com/lizardpeter/blender-render/actions/runs/46986342125/artifacts/15664133378) |
| Q4_K | 20.79 | speech.cpp conventional CPU | Pass | [Samples](https://github.com/lizardpeter/blender-render/actions/runs/46986342125/artifacts/15664585603) |
| Q5_K | 25.21 | speech.cpp proactive swap | Pass after retry | [Samples](https://github.com/lizardpeter/blender-render/actions/runs/47000140216/artifacts/15669318990) |
| Q6_K | 29.90 | speech.cpp conventional CPU / swap workflow | Pass | [Samples](https://github.com/lizardpeter/blender-render/actions/runs/46986342125/artifacts/15665493152) |
| Q4_K | 20.79 | speech.cpp direct mmap | Pass | [Samples](https://github.com/lizardpeter/blender-render/actions/runs/47001824281/artifacts/15671067026) |
| Q8_0 | 38.47 | speech.cpp direct mmap | **Pass** | [Samples](https://github.com/lizardpeter/blender-render/actions/runs/47001824281/artifacts/15671122290) |
| F16 | 71.61 | speech.cpp conventional CPU + swap | Download passes; allocation fails | [Diagnostics](https://github.com/lizardpeter/blender-render/actions/runs/47000140216/artifacts/15670237445) |
| F16 | 71.61 | speech.cpp direct mmap | Pending | [Run](https://github.com/lizardpeter/blender-render/actions/runs/47001824281) |

The audio.cpp rows record the workflow configuration, not an independently verified internal CPU expert-streaming mechanism. Consult each artifact's successful-mode and runtime logs for the actual path. The speech.cpp mmap rows have an explicit runtime marker proving mapped tensor allocation.

### Measured file-backed inference

Both tests use the same excited gaming-setup text and seed 123, a single short recording, four CPU threads, and a 30-second output cap. Measurements are whole inference process wall time, excluding build/download/hash. These are single observations on different hosted machines, not a controlled throughput study.

| Metric | Q4_K | Q8_0 |
|---|---:|---:|
| Exact GGUF bytes | 20,787,264,352 | 38,465,601,376 |
| Mapped tensor bytes | 20,777,094,148 | 38,455,431,172 |
| Mapped tensors | 1,531 | 1,531 |
| Peak RSS (KiB) | 14,992,164 | 15,312,992 |
| Peak RSS (GiB) | 14.30 | 14.60 |
| Wall time (seconds) | 95.27 | 260.42 |
| Major page faults | 141,097 | 633,877 |
| Audio seconds | 7.7090 | 7.7090 |
| Wall seconds per audio second | 12.36 | 33.78 |
| Native rate | 44,100 Hz | 44,100 Hz |
| Normalized PCM peak | 0.63776 | 0.42410 |

Source: [Q4 job](https://github.com/lizardpeter/blender-render/actions/runs/47001824281/job/143896237357), [Q8 job](https://github.com/lizardpeter/blender-render/actions/runs/47001824281/job/143896236879). Q8 uses approximately 2.4 times nominal physical RAM in weight-file bytes; this is not the same as resident RAM usage. Both jobs retained existing 3 GiB runner swap and allocated 4 GiB auxiliary swap. Q8 telemetry observed about 808 MiB of used swap near completion; this is a sampled value, not a guaranteed peak.

### Why the conventional FP16 loader failed

The full F16 GGUF (71,612,483,232 bytes) downloaded successfully using Xet. The runner reported 119,084,257,280 free bytes before download. Available storage permitted only 44,248,248,320 bytes of additional swap (41.2 GiB), besides existing 3 GiB swap. The conventional loader requested a 71,602,313,120-byte CPU weight buffer and failed before generating any audio.

Keeping both the checkpoint and a separately allocated weight copy can require approximately twice the weight size across disk and memory, plus runtime overhead. mmap instead allows clean file-backed pages to be reclaimed and reloaded from the original checkpoint; a large separate anonymous copy is unnecessary.

Earlier failures:
- Writing MODEL_REV and MODEL_BYTES to GITHUB_ENV does not export them into the same shell step. Read them from the generated model metadata in that step.
- The ordinary HF downloader rejected the >50 GB FP16 file. Install hf_xet and enable Xet; set the chunk cache size to zero to conserve disk.
- An attempted is_xet_available import from huggingface_hub.utils was incompatible with the installed package. Verify hf_xet imports and use the actual download result.
- First mmap experiment failed at shell parsing due to indentation of a Python heredoc; fixed in commit 404d0d173e50322493681bb7491d987bfd0a16e1.
- Initial Q5/Q8 inference failures lack accessible job logs. Do not claim an established cause. Q5 subsequently passed with proactive swap, and Q8 passed via mmap.

## Runtime design

Upstream [speech.cpp](https://github.com/nyosegawa/speech.cpp), pinned commit `24e54f47902a662d05799b608d5c817fedd78c34`; its ggml submodule is `2e0321200c448d94b3528ff69e432125967a8430`.

The opt-in patch is currently applied by the workflow, not merged into upstream. Source targets: `src/common/model-file.h`, `src/common/model-file.cpp`. See [mmap workflow](../.github/workflows/tts-drama3-mmap.yml) for the actual patch and build instructions.

- Enable with `SPEECH_FILE_BACKED_WEIGHTS=1` on Linux.
- Map the original GGUF read-only with `mmap(PROT_READ, MAP_PRIVATE)`.
- Wrap the file mapping with ggml's `ggml_backend_cpu_buffer_from_ptr`.
- Bind tensor addresses at the checked GGUF data offset plus each tensor's stored offset; skip the normal fread / tensor_set copy for those tensors.
- Keep the mapping alive until backend buffers are destroyed; preserve ordinary copy constructors, GPU placement and the disabled-flag path.
- Emit `FILE_BACKED_WEIGHTS:` with mapped tensor count, tensor bytes and file bytes.
- Preserve checkpoint quantization and tensor contents; rely on kernel demand paging.
- Retain small auxiliary swap for non-weight allocations, not a second full copy of weights.

This is an experimental loader for compatible immutable GGUF CPU tensors. It is not a blanket mmap guarantee for other runtimes, GPU buffers, mutable weights, other OSes, or models with huge activation/KV memory. Prefer it for oversized compatible CPU models after control validation. Retain resident loading for smaller models and where benchmarks show it is preferable.

## Reproduction and validation

1. Open the [mmap Actions workflow](https://github.com/lizardpeter/tts-render/actions/workflows/tts-drama3-mmap.yml) on main; dispatch it for eligible runtime testing.
2. Jobs reclaim unused runner SDK space, compile the pinned CPU runtime, retrieve exact model metadata, download the named checkpoint with Xet, verify size and record SHA-256. The hash is recorded for repeatability; a locally computed hash alone is not an independent upstream authenticity check.
3. Run the pinned-seed sample and record elapsed time, RSS, page faults, swap, disk, raw WAV, mastered WAV and command/log.
4. Require the mapped-loader marker and a non-silent valid 44.1 kHz output. Inspect duration and text adherence separately.
5. [Regression workflow](../.github/workflows/tts-drama3-mmap-validation.yml) compares the Q4 control waveform to the prior baseline and reports model/engine identity, bit equality, prefix error and SNR. The comparison is pending; different builds/CPUs can affect deterministic output. A matched-seed same-machine A/B is a stronger future test.

Models for speech.cpp: [sakasegawa/drama-3-GGUF](https://huggingface.co/sakasegawa/drama-3-GGUF), revision `9a01354d04ab6eb521bc9cdfc56ab6824c474af2` in the logged tests. audio.cpp models: [Jmica/Drama-3-GGUF](https://huggingface.co/Jmica/Drama-3-GGUF), [Expressive Medium](https://huggingface.co/pentacoxian-dev/drama3-expressive-medium-GGUF). Review upstream model licenses, particularly the Fish Audio Community License, before commercial use.

## Voice auditions

- [Professional/cinematic workflow](../.github/workflows/tts-drama3-professional-narration.yml): [completed run](https://github.com/lizardpeter/blender-render/actions/runs/46989796975).
- [Natural TikTok workflow](../.github/workflows/tts-drama3-tiktok-narration.yml): [completed run](https://github.com/lizardpeter/blender-render/actions/runs/46989997655).
- [Q6 MW3 audition](../.github/workflows/tts-drama3-q6-mw3.yml): [four file-backed jobs](https://github.com/lizardpeter/blender-render/actions/runs/47003719888), pending at this snapshot. Four American male deep/medium voice directions, exact script preserved, different seeds, native and mastered WAVs. No reference voice supplied.

Artifacts expire according to retention settings. Raw output is preferred for model comparisons; mastered 48 kHz/24-bit files apply filtering, compression and loudness normalization and do not add source detail.

## Next steps

1. Verify full 71.61 GB F16 mmap inference and Q6 audition outputs.
2. Inspect Q4 regression report and perform same-machine same-revision resident/mmap comparison.
3. Extract shared loader patch and benchmark scripts from duplicated workflow YAML into reusable versioned source files.
4. Measure cold/warm cache behavior, time to first audio, per-token speed, major faults, peak RSS, and total disk read volume.
5. Validate pronunciation, script fidelity and listening preferences before claiming any precision level sounds better.
6. Consider targeted expert prefetch only if profiling shows a benefit. Do not alter model precision or prune experts as an implicit fallback.

No paid compute was provisioned for these tests. Hosted runner capacity and quotas may vary; use only eligible software testing under GitHub's Actions terms.

## Repository migration

The workflows and this document were copied to tts-render. Historical run and artifact links intentionally still point to blender-render. New runs belong in tts-render; manual regression validation requires both baseline and mmap run IDs from the new repository. Existing in-flight tests remain in blender-render. No model weights or generated WAV binaries were copied into Git.
