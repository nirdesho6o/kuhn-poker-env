# PREREG: fictitious play vs self-play on Kuhn poker

Date: 2026-12-29 (written before any full GPU run)

## Question

Does GRPO training against a fictitious-play opponent (each hand, one of the policy's own
earlier measured strategies, base model included) avoid the exploitability rise that plain
self-play shows?

## Primary metric

Average-strategy exploitability at step 60, since that is what fictitious play guarantees.

Secondary: last-checkpoint exploitability at step 60. If the two disagree, report both and
lead with the primary.

## Predictions

| Step | Self-play avg | Self-play last | FP avg | FP last |
| --- | --- | --- | --- | --- |
| 20 | 0.26 | 0.29 | 0.24 | 0.27 |
| 40 | 0.30 | 0.35 | 0.19 | 0.25 |
| 60 | 0.33 | 0.39 | 0.16 | 0.24 |

No-signal groups after step 30: self-play 55%, FP 20%

## What counts as a result

Fictitious play lower than self-play by more than 0.1 on the primary metric at step 60,
in at least 2 of 3 seeds. (Measurement noise: a Nash player measures about 0.02, and a
mixed strategy scatters about +/-0.07 between measures at 64 replies per information set.)

## Fixed choices

- Model: Qwen3-1.7B + LoRA r32. Switch to Qwen3-0.6B for all runs only if the smoke test
  projects more than 3 hours per seed, decided before any full run.
- 60 steps, seeds 42, 1 and 2, identical code and settings for both conditions.
- No early stopping, no reruns of bad seeds.
- If self-play doesn't get worse at this scale, that is reported as the result; the setup
  is not changed afterwards.
- TRL's 4B numbers are context only, not a comparison.
