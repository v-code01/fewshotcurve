# fewshotcurve

Few-shot prompting, showing the model a few worked examples before the real question, is a
standard way to raise accuracy. It is essential for base models. This asks whether it still
helps INSTRUCTION-TUNED models, which have already been trained to follow the task format,
and whether the answer holds across model sizes. The oracle is exact-match on GSM8K. No judge.

**Pre-registered prediction (written before running):** few-shot would be roughly flat,
because instruction tuning already supplies the answer format that exemplars would demonstrate.

## The finding (few-shot barely helps, and it transfers across sizes)

Qwen2.5-1.5B-Instruct and Qwen2.5-0.5B-Instruct, both Q4_K_M, 40 GSM8K questions,
temperature 0, exemplars from a disjoint pool. Full numbers in
[`bench_results/frontier.md`](bench_results/frontier.md).

| shots | 1.5B accuracy | 0.5B accuracy | mean prompt tokens |
|------:|--------------:|--------------:|-------------------:|
| 0 | 0.55 | 0.35 |   90 |
| 1 | 0.65 | 0.35 |  365 |
| 2 | 0.65 | 0.33 |  520 |
| 4 | 0.60 | 0.33 |  792 |
| 8 | 0.62 | 0.35 | 1417 |

- **No significant gain on either model.** The best few-shot beats zero-shot by +0.10 on the
  1.5B (McNemar p=0.219) and by 0.00 on the 0.5B (p=1.000). Neither clears significance at
  n=40; the honest statement is a null, not a precise estimate.
- **The near-null transfers, and sharpens across size.** The 1.5B shows a small positive
  trend that saturates immediately (by one shot). The 0.5B shows nothing, even a hair
  negative. If few-shot carried a real hidden benefit, the weaker 0.5B should gain MORE, not
  less; it gains less, which argues against a suppressed real effect.
- **Every shot costs tokens for that non-gain.** One shot already quadruples the prompt (90
  to 365 tokens) and eight shots is 16x (1417), which is latency and price on every request.

So for an instruction-tuned model on a task it was tuned for, few-shot prompting is a poor
trade: no significant accuracy gain, a large and growing token cost, and a smaller model
benefits even less. The pre-registered prediction (roughly flat) held on both models.

## Mechanism

Instruction tuning teaches the model to read a question and produce a worked, answer-ending
solution. That is exactly what a few-shot exemplar demonstrates, so the exemplars are
near-redundant: they re-teach a format the model already has. On a base (non-instruction-
tuned) model the exemplars supply a format the model was never taught, which is why few-shot
is essential there and near-useless here.

## What would change or overturn this

- **A base (non-instruction-tuned) model** should show a large few-shot gain; that is the
  regime few-shot was built for and the clearest falsifier.
- **A task the model was not tuned for**, or a format the exemplars introduce (a specific
  output schema, a rare notation), would give the exemplars something to teach.
- **Larger N.** At n=40 the 1.5B's +0.10 trend is not significant; a larger run could either
  confirm a small real gain or tighten the null. This run is honest about that limit.

## Limitations (named, not hidden)

- Two model sizes of one family (Qwen2.5-Instruct), one task (GSM8K), 40 questions, one fixed
  exemplar pool, temperature 0. The exemplar choice could shift the numbers; the cross-model
  transfer on the same pool is the defense. The result is a null with stated power, not a
  precise effect size.

## How it is measured

1. **Prompt builder (`src/fewshot.py`).** A k-shot GSM8K prompt from a disjoint exemplar
   pool (calculator annotations stripped, each exemplar ending in the answer), plus exact
   scoring.
2. **Sweep (`tools/run_sweep.py`).** For each shot count and question, ask the model at
   temperature 0 and record correctness and prompt tokens. Run once per model.
3. **Frontier + verify (`bench_results/frontier.md`, `tools/verify.py`).** The dual-model
   accuracy table with bootstrap CIs and paired best-vs-zero significance, plus an
   independent recompute that shares no code with the analysis.

## Build and test

```
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python -m pytest -q          # 6 tests
./scripts/gate.sh            # ruff + mypy --strict + pytest + ASCII + independent verify
```

## Reproduce the frontier

Needs a local llama-server per model (a 1.5B on one port, a 0.5B on another) and a GSM8K
test jsonl at `data/gsm8k_test.jsonl`:

```
./reproduce.sh 8081 8082   # 1.5B port, 0.5B port
```

## License

MIT. See [`LICENSE`](LICENSE).
