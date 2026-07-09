"""Run the few-shot sweep: for each shot count and GSM8K question, build a k-shot prompt
from a fixed exemplar pool and score the answer at temperature 0. Also record the prompt
token count so the cost per shot is visible. Writes results/fs.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fewshot import build_prompt, parse_gold, parse_pred, correct  # noqa: E402


def ask(url: str, model: str, prompt: str) -> tuple[str, int]:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0.0, "max_tokens": 400, "seed": 1}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            j = json.loads(r.read())
        return (str(j["choices"][0]["message"]["content"]),
                int(j.get("usage", {}).get("prompt_tokens", 0)))
    except Exception:  # noqa: BLE001
        return "", 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="8081")
    ap.add_argument("--model", default="qwen-fs")
    ap.add_argument("--data", default="data/gsm8k_test.jsonl")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--shots", default="0,1,2,4,8")
    ap.add_argument("--out", default="results/fs.jsonl")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    rows = [json.loads(x) for x in open(args.data)]
    test = rows[: args.n]
    pool = rows[100:120]   # exemplar pool, disjoint from the test set
    shots = [int(x) for x in args.shots.split(",")]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    total = len(shots) * len(test)
    done = 0
    with open(args.out, "w", buffering=1) as out:
        for k in shots:
            for qi, r in enumerate(test):
                prompt = build_prompt(r["question"], pool, k)
                text, ptok = ask(url, args.model, prompt)
                ok = correct(parse_pred(text), parse_gold(r["answer"]))
                out.write(json.dumps({"shots": k, "q_idx": qi, "correct": ok,
                                      "prompt_tokens": ptok}) + "\n")
                done += 1
            print(f"  {k}-shot done  [{done}/{total}]", flush=True)
    print("# SWEEP_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
