#!/bin/zsh
# usage: run1.sh [--smoke]
set -e
cd "$(dirname "$0")"
for p in qwen_val phi_cal fit phi_val choose qwen_test phi_test; do ../../.venv/bin/python -u stage1.py $p $1; done
../../.venv/bin/python verdict1.py $1
