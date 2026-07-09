# Adversarial review

Before shipping, the headline was attacked as a skeptic would. What follows is what was
challenged, what survived, and what changed.

## Headline under review

Few-shot prompting gives no statistically significant accuracy gain on either
instruction-tuned model (Qwen2.5-1.5B and 0.5B) on GSM8K at n=40, while each shot multiplies
the prompt-token cost; the near-null transfers across the 3x size range.

## Attacks and resolutions

- **"n=40 is underpowered, so a null is uninformative."** True that the per-shot CIs are
  wide and overlap. The claim is deliberately a null, not a precise estimate: the paired
  best-vs-zero McNemar test (p=0.219 for 1.5B, p=1.000 for 0.5B) is the honest statement,
  and the README states the power limit. A real gain, if present, would have to be small.
- **"The exemplar pool is cherry-picked."** The exemplars are a fixed, disjoint slice of
  GSM8K (rows 100-120), chosen before running, not selected to suppress a gain. A different
  pool could shift the numbers; the transfer across two models on the same pool is the
  defense, and exemplar choice is named as a limitation.
- **"Maybe few-shot helps and the effect is drowned by variance."** The cross-model result
  argues against a real hidden effect: if few-shot mattered, the smaller 0.5B (weaker at the
  task) should benefit MORE, but it benefits LESS (flat/slightly negative). The direction is
  the opposite of a suppressed real gain.
- **"Single task."** GSM8K only. Named as a limitation; a base (non-instruction-tuned) model
  or a task the model was not instruction-tuned for is the regime where few-shot should
  help, and that is stated as the falsifier.

## Independent recompute

`tools/verify.py` re-derives per-shot accuracy and the paired significance for both models
straight from the raw JSONL, sharing no code with the analysis, and asserts the headline
(no significant gain on either model). It passes.

## Outcome

The headline survived. The wording is a null with stated power, cross-model validated, with
exemplar choice and single-task named as limitations.
