# TTS Render

Dedicated repository for reproducible speech synthesis runtime experiments, CPU memory management, model comparisons and voice auditions.

## Start here

- [Drama 3 CPU memory findings](docs/DRAMA3_CPU_MEMORY.md) — verified results, failure analysis, mmap architecture and reproduction.
- [Actions](https://github.com/lizardpeter/tts-render/actions) — manually dispatch benchmark workflows. The creator bundle workflow automatically follows its benchmark.
- [Original benchmark history](https://github.com/lizardpeter/blender-render/actions) — existing recordings and in-flight tests remain in the original repository.

The experimental Linux CPU mmap loader is opt-in and has generated audio with full Q4 and Q8 weights. FP16 remains under evaluation. The Q6 MW3 audition preserves the supplied text and compares four voice directions. Model files are fetched from upstream at runtime, not committed to Git.

For cross-run Q4 regression validation, first run the conventional memory ladder in this repository, then dispatch the validation workflow with the baseline and mmap run IDs. The legacy FP16 retry is retained for reproducibility; prefer the mmap workflow for oversized models.

## Roadmap

Extract shared runtime patch and benchmark scripts, maintain a model registry, add same-machine regression checks, measure paging and latency, and verify speech fidelity independently. Review upstream model licenses. Use hosted runners only for eligible software testing, not general-purpose audio production.
