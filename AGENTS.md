# Neuralese Agent Instructions

- **GPU runs (mandatory):** All future GPU runs must go through `scripts/gpu_run.sh --reserve <GB> --name <NAME> -- <command>`, using `--alone` for short latency micro-benchmarks. Any inner script that acquires `experiments/concept_gap/.gpu.lock` itself must skip lock acquisition when `NEURALESE_GPU_LOCK_HELD=1`, or it will wait forever on the launcher's own lock.
