# fewshotcurve: does few-shot prompting help instruction-tuned models? (cross-model)

GSM8K (40 questions), temperature 0, exemplars from a disjoint pool. Two models: Qwen2.5-1.5B-Instruct and Qwen2.5-0.5B-Instruct, both Q4_K_M. Exact-match accuracy, no judge. CIs bootstrap over questions. Pre-registered prediction: few-shot would be roughly flat because instruction tuning already supplies the task format.

| shots | 1.5B accuracy [95% CI] | 0.5B accuracy [95% CI] | mean prompt tokens |
|------:|:-----------------------|:-----------------------|-------------------:|
| 0 | 0.550 [0.400, 0.700] | 0.350 [0.200, 0.500] | 90 |
| 1 | 0.650 [0.500, 0.800] | 0.350 [0.200, 0.500] | 365 |
| 2 | 0.650 [0.500, 0.800] | 0.325 [0.175, 0.475] | 520 |
| 4 | 0.600 [0.450, 0.750] | 0.325 [0.175, 0.475] | 792 |
| 8 | 0.625 [0.475, 0.775] | 0.350 [0.200, 0.500] | 1417 |

- **1.5B:** zero-shot 0.55, best (1-shot) 0.65 (delta +0.10); paired best-vs-zero discordance 5 gained / 1 lost, McNemar p=0.219 (NOT significant).
- **0.5B:** zero-shot 0.35, best (0-shot) 0.35 (delta +0.00); paired best-vs-zero discordance 0 gained / 0 lost, McNemar p=1.000 (NOT significant).

**The finding transfers, and the cross-model comparison sharpens it.** Few-shot prompting gives no statistically significant gain on either instruction-tuned model at n=40. The 1.5B shows a small positive trend (+0.10 at 1-2 shots, not significant) that saturates immediately; the 0.5B shows nothing (flat 0.33-0.35, even slightly negative). The (near-)null holds across a 3x model-size range and, if anything, the smaller model benefits even less. Meanwhile each shot multiplies the prompt-token cost 4x (1-shot) to 16x (8-shot), so few-shot is a poor trade for instruction-tuned models on this task.

Reading: instruction tuning already teaches the model the answer format that few-shot exemplars would demonstrate, so the exemplars are near-redundant. Few-shot is a much better trade on BASE (non-instruction-tuned) models, where the exemplars supply a format the model was never taught. The pre-registered prediction (roughly flat) held.
