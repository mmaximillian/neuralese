# Neuralese — Glass-Box Cross-Model Latent Communication

Variable-bandwidth cross-model latent communication (**Qwen3-4B ↔ Phi-4-mini**, both zero-token open weights) with Matryoshka rate-distortion bottlenecks, live wiretap probes, causal mid-flight concept surgery, and latent vector algebra (`α + β`, `SLERP`, `β − α`).

## Quickstart

```bash
uv sync
uv run neuralese-verify
```

## GPU Runs

All future GPU runs go through `scripts/gpu_run.sh` (with `--alone` for latency numbers); scripts that take `experiments/concept_gap/.gpu.lock` themselves must skip it when `NEURALESE_GPU_LOCK_HELD=1`, or they will wait forever on the launcher's own lock.

## Interactive Concept Mockups

Open `mockups/index.html` in a browser to preview the four target live views.
