#!/usr/bin/env bash
# Regenerate both-model few-shot results. Usage: ./reproduce.sh PORT_15B PORT_05B
set -euo pipefail
cd "$(dirname "$0")"
P15="${1:-8081}"; P05="${2:-8082}"
. .venv/bin/activate
[ -f data/gsm8k_test.jsonl ] || { mkdir -p data; curl -sL https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl -o data/gsm8k_test.jsonl; }
python tools/run_sweep.py --port "$P15" --model qwen-fs   --n 40 --shots "0,1,2,4,8" --out results/fs.jsonl
python tools/run_sweep.py --port "$P05" --model qwen-fs05 --n 40 --shots "0,1,2,4,8" --out results/fs_0.5b.jsonl
python tools/verify.py
echo "regenerated results; see bench_results/frontier.md (regenerate with the dual-model analysis)"
