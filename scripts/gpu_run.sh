#!/usr/bin/env bash
# Shared GPU launcher for Neuralese experiments (Wave 3+ / ModelValet integration).
#
# Ordering invariant:
#   1. Acquire Neuralese's atomic `.gpu.lock` FIRST (so we never hold a ModelValet
#      memory reservation while waiting behind another Neuralese chunk).
#   2. Export NEURALESE_GPU_LOCK_HELD=1 so inner scripts skip re-acquiring `.gpu.lock`.
#   3. Run the command under `modelvalet run --reserve <GB> ... -- <cmd>`.
#   4. Always release `.gpu.lock` on EXIT/INT/TERM.
#
# Recommended --reserve GB values (with mx.set_cache_limit=2GB, single model/process):
#   14  -> 4B inference / state extraction / latency (Phi-4-mini, Qwen3-4B)
#   18  -> 4B LoRA / Q-Former training or multi-layer MEMIT solves
#   24  -> 8B bf16 (Llama-3.1-8B) or 26B 4-bit (Gemma 4) inference
#   32  -> 8B LoRA training
#
# Usage:
#   scripts/gpu_run.sh --reserve 14 --name guard-phi -- .venv/bin/python experiments/.../run.py
#   scripts/gpu_run.sh --reserve 18 --name memit-s1 --wait 120 -- .venv/bin/python experiments/.../stage1.py
#   scripts/gpu_run.sh --no-modelvalet -- .venv/bin/python ...   # local lock-only fallback

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK_DIR="${NEURALESE_GPU_LOCK:-$REPO_ROOT/experiments/concept_gap/.gpu.lock}"
MODELVALET_BIN="${MODELVALET_BIN:-/Users/guyma/code/open-source/lmapi/bin/modelvalet}"

RESERVE_GB=14
JOB_NAME=""
WAIT_MIN=""
INTERACTIVE=0
ALONE=0
USE_MODELVALET=1
LOCK_POLL_SEC=5

usage() {
  cat <<'EOF'
Usage: scripts/gpu_run.sh [options] -- COMMAND [args...]

Options:
  --reserve GB       Memory to reserve with ModelValet (default: 14)
  --name NAME        Job name shown in ModelValet control panel
  --wait MINUTES     Max minutes to wait in ModelValet queue (default: 60 if --alone, else 720)
  --alone            Exclusive GPU mode for latency micro-benchmarks (keep runs <= a few min!)
  --interactive      Pass --interactive to modelvalet run (priority over background work)
  --no-modelvalet    Acquire .gpu.lock only, without calling modelvalet run
  -h, --help         Show this help

Inner scripts should check `os.environ.get("NEURALESE_GPU_LOCK_HELD") == "1"` and skip
re-acquiring experiments/concept_gap/.gpu.lock when set.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --reserve)
      RESERVE_GB="${2:?missing GB for --reserve}"
      shift 2
      ;;
    --name)
      JOB_NAME="${2:?missing NAME for --name}"
      shift 2
      ;;
    --wait)
      WAIT_MIN="${2:?missing MINUTES for --wait}"
      shift 2
      ;;
    --alone)
      ALONE=1
      shift
      ;;
    --interactive)
      INTERACTIVE=1
      shift
      ;;
    --no-modelvalet)
      USE_MODELVALET=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      echo "[gpu_run] unknown option: $1 (use -- before COMMAND)" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ $# -eq 0 ]]; then
  echo "[gpu_run] missing COMMAND after --" >&2
  usage >&2
  exit 2
fi

if [[ "$USE_MODELVALET" -eq 1 ]] && ! command -v "$MODELVALET_BIN" >/dev/null 2>&1; then
  echo "[gpu_run] error: '$MODELVALET_BIN' not found on PATH (pass --no-modelvalet only if intentionally bypassing)" >&2
  exit 127
fi

LOCK_ACQUIRED=0
CHILD_PID=""
cleanup() {
  local rc=$?
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  if [[ "$LOCK_ACQUIRED" -eq 1 ]]; then
    rmdir "$LOCK_DIR" 2>/dev/null || true
    LOCK_ACQUIRED=0
  fi
  exit "$rc"
}
on_signal() {
  local sig=$1
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill "-$sig" "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  if [[ "$LOCK_ACQUIRED" -eq 1 ]]; then
    rmdir "$LOCK_DIR" 2>/dev/null || true
    LOCK_ACQUIRED=0
  fi
  if [[ "$sig" == "INT" ]]; then
    exit 130
  fi
  exit 143
}
trap cleanup EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM

# Step 1: Acquire Neuralese local GPU lock FIRST (never hold ModelValet RAM while waiting).
mkdir -p "$(dirname "$LOCK_DIR")"
if [[ "${NEURALESE_GPU_LOCK_HELD:-0}" == "1" ]]; then
  echo "[gpu_run] warning: NEURALESE_GPU_LOCK_HELD=1 already set; refusing nested lock" >&2
  exit 2
fi

waited=0
while ! mkdir "$LOCK_DIR" 2>/dev/null; do
  if (( waited % 60 == 0 )); then
    echo "[gpu_run] waiting for $LOCK_DIR (${waited}s)..." >&2
  fi
  sleep "$LOCK_POLL_SEC"
  waited=$((waited + LOCK_POLL_SEC))
done
LOCK_ACQUIRED=1

export NEURALESE_GPU_LOCK_HELD=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# Step 2: Run under ModelValet reservation (or direct if --no-modelvalet).
set +e
if [[ "$USE_MODELVALET" -eq 1 ]]; then
  MV_ARGS=(run --reserve "$RESERVE_GB")
  if [[ "$ALONE" -eq 1 ]]; then
    MV_ARGS+=(--alone)
    if [[ -z "$WAIT_MIN" ]]; then
      WAIT_MIN=60
    fi
  fi
  if [[ -n "$JOB_NAME" ]]; then
    MV_ARGS+=(--name "$JOB_NAME")
  fi
  if [[ -n "$WAIT_MIN" ]]; then
    MV_ARGS+=(--wait "$WAIT_MIN")
  fi
  if [[ "$INTERACTIVE" -eq 1 ]]; then
    MV_ARGS+=(--interactive)
  fi
  "$MODELVALET_BIN" "${MV_ARGS[@]}" -- "$@" &
  CHILD_PID=$!
else
  "$@" &
  CHILD_PID=$!
fi
wait "$CHILD_PID"
rc=$?
CHILD_PID=""
exit "$rc"
