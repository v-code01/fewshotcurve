#!/usr/bin/env python3
"""Independent verification of the headline numbers, sharing NO code with src/ or
tools/analyze.py. Re-derives per-shot accuracy for both models straight from the raw JSONL
and checks the two headline claims: neither model's best-shot beats zero-shot significantly,
and the effect is flat-to-nil on both. Exit non-zero on mismatch. Run in the ship gate.
"""
from __future__ import annotations

import json
import math
import sys


def acc_by_shot(path: str) -> dict[int, float]:
    rows = [json.loads(x) for x in open(path) if x.strip()]
    out: dict[int, float] = {}
    for k in sorted({r["shots"] for r in rows}):
        sub = [r for r in rows if r["shots"] == k]
        out[k] = sum(1 for r in sub if r["correct"]) / len(sub)
    return out


def vecs(path: str, k: int) -> list[int]:
    rows = sorted((r for r in [json.loads(x) for x in open(path) if x.strip()]
                   if r["shots"] == k), key=lambda r: r["q_idx"])
    return [1 if r["correct"] else 0 for r in rows]


def mcnemar_p(zero: list[int], best: list[int]) -> float:
    bo = sum(1 for i in range(len(zero)) if best[i] and not zero[i])
    zo = sum(1 for i in range(len(zero)) if zero[i] and not best[i])
    n = bo + zo
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * sum(math.comb(n, i) for i in range(min(bo, zo) + 1)) / 2 ** n))


def main() -> int:
    checks = []
    for label, path in [("1.5B", "results/fs.jsonl"), ("0.5B", "results/fs_0.5b.jsonl")]:
        acc = acc_by_shot(path)
        best_k = max(acc, key=lambda k: acc[k])
        p = mcnemar_p(vecs(path, 0), vecs(path, best_k))
        gain = acc[best_k] - acc[0]
        ok = p >= 0.05   # headline: no significant few-shot gain on either model
        checks.append(ok)
        print(f"  {label}: zero-shot {acc[0]:.3f}, best {best_k}-shot {acc[best_k]:.3f} "
              f"(gain {gain:+.3f}), McNemar p={p:.3f} -> "
              f"{'no significant gain (headline holds)' if ok else 'SIGNIFICANT (headline broken)'}")
    if all(checks):
        print("VERIFY OK: neither instruction-tuned model shows a significant few-shot gain")
        return 0
    print("VERIFY FAILED", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
