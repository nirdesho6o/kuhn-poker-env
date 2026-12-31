# A fictitious-play opponent didn't clearly beat self-play for LLM Kuhn poker

*Dec 31 2026. Numbers come from the six run logs in `results/logs/`, except the seed 42
results marked \*, which come from that run's saved notebook,
`results/seed42_first_run.ipynb` (see Notes).*

## TL;DR

I pre-registered a test of whether training Qwen3-1.7B on Kuhn poker against a
fictitious-play opponent (its own past strategies) beats plain GRPO self-play. On the
pre-registered metric, average-strategy exploitability at step 60, it didn't: it won by the
0.1 bar in 1 of 3 seeds. Self-play's final policy collapsed in one of the three counted runs
(1.01 chips per hand) and in a second run of seed 42 (0.667). Fictitious play never ended above
0.335. Each arm spiked to 0.661 early in one seed and recovered. In seed 42, fictitious play
stayed at the base model's level: in the run with full logs, it never unlearned calling a bet
with a Jack, a call that can never win.

## The question

Hugging Face's TRL team trained Qwen3.5-4B on Kuhn poker by GRPO self-play and measured
exact exploitability (how much a perfect opponent wins against the model's strategy). The
model first learned the game, then got more exploitable after step 20, and five of six runs
ended worse than the base model. They traced it to the policy turning pure: when every hand
in a group with the same deal ends the same way, GRPO's advantages are zero and the group
carries no learning signal.
(Source: TRL `examples/async_grpo_self_play` README, PR #8713, merged Dec 11 2026.)

Fictitious play is the textbook fix in game theory: play against the average of your past
strategies, not your current self. This tests it with a language model.

## Setup

- Game: Kuhn poker (3 cards, 12 information sets), exact best response by enumeration;
  exploitability = NashConv/2, cross-checked against OpenSpiel and TRL to 1e-7.
- Model: Qwen3-1.7B + LoRA r32, replies up to 64 tokens, thinking off.
- Training: GRPO-style, 60 steps, 16 deals x 8 hands per step, advantages standardized per
  deal and seat, -2 for an illegal move, learning rate 1e-5.
- Arms, same code and seeds:
  - **Self-play:** one policy plays both seats.
  - **Fictitious play (FP):** the policy plays one seat (alternating) against an opponent
    that, each hand, draws one of the policy's own measured strategies so far (base model
    first) and plays it for the whole hand.
- Measurement: every 5 steps, 64 sampled replies at each information set.
- Training data per step differs: self-play learns from both seats of every hand, fictitious
  play from one, so FP trained on about half as many replies (29,222 against 56,079 over the
  six logged runs).
- Seeds 42, 1, 2. Compute: Kaggle T4 x2, 1.7 to 2.7 hours per seed with both arms in parallel;
  the six logged runs add up to 10.6 GPU-hours, not counting setup or the first run of seed 42
  (2.75 hours for both arms).

## Pre-registration

Written Dec 29 2026, before any full run: `PREREG.md`. The same file is in version 2 of the
[Kaggle code dataset](https://www.kaggle.com/datasets/nirdesho6o/kuhn-poker-env), uploaded that
day at 10:40 UTC, five minutes before the first full run started. Only smoke tests, to check
setup and speed, came before that run. Primary metric: average-strategy
exploitability at step 60. Success: FP lower than self-play by more than 0.1 in at least 2
of 3 seeds. Predictions at step 60: self-play avg 0.33 / last 0.39; FP avg 0.16 / last
0.24; no-signal groups after step 30: self-play 55%, FP 20%.

## Results

![Exploitability per step, all runs](results/exploitability_all_runs.png)

| Seed | Self-play avg | FP avg | Gap (SP − FP) | Self-play last | FP last |
| --- | --- | --- | --- | --- | --- |
| 42 | 0.358* | 0.333* | 0.025 | 0.383* | 0.335* |
| 1 | 0.244 | 0.330 | −0.086 | 1.010 | 0.247 |
| 2 | 0.264 | 0.162 | 0.102 | 0.186 | 0.250 |
| Mean | 0.289 | 0.275 | 0.014 | 0.526 | 0.277 |

Base model: 0.333 on both. *Seed 42, both arms: the first full run (Dec 29), the one the
PREREG counts. Its scores at every measured step survive in its notebook, but its full logs
don't, so they can't be recomputed from the strategies. The per-decision analysis of seed 42
uses the second run (see Notes), whose fictitious-play scores matched the first.

**Did the prediction hold? No.** FP beat self-play by more than 0.1 in seed 2 only.

**Does FP's smaller amount of data explain it?** Not on this check, which was not
pre-registered: comparing FP at step 60 with self-play at step 30, roughly equal numbers of
training replies, the average-strategy gaps are 0.040 (seed 42*; 0.000 in the second run), −0.060
(seed 1) and 0.170 (seed 2). FP still wins by more than 0.1 in 1 of 3 seeds.

### Self-play: collapses sometimes, not always

- Seed 1 reached the best checkpoint of any run (0.178 at step 35), then stopped betting
  and calling almost entirely and ended at 1.01.
- Seed 2 kept improving to 0.186 and didn't collapse.
- Seed 42 spiked to between 0.60 and 0.66 at steps 10 to 20 in the counted run*, recovered to
  0.312 by step 25 and ended at 0.383, worse than the base model but not a collapse. The second
  run jumped from 0.312 to 0.651 between steps 45 and 50 and ended at 0.667.
- Groups with no learning signal after step 30: 93% (seed 1), 57% (seed 2), 97% (seed 42,
  second run). Prediction was 55%. For the counted seed 42 run only the last 10 steps are known:
  71% for self-play and 81% for fictitious play, so there FP had no advantage on this measure.

### Fictitious play: no collapse at the end, but early spikes and one stall

- Last-checkpoint exploitability ended at about the base model's 0.333 in seed 42 (0.335*, and
  0.333 in the second run) and below it in seeds 1 and 2 (0.247, 0.250).
- It did spike on the way: 0.661 at step 10 in seed 1 and 0.500 at step 20 in seed 2. The first
  is as high as self-play's early spike in the counted seed 42 run (0.661*). All of these
  recovered.
- Seed 2 matched the predictions almost exactly (avg 0.162, last 0.25) and settled on
  "bet and call only with K" by step 40.
- Seed 1's average is high (0.330) because its step 5 to 15 checkpoints were bad (0.53 to 0.66)
  and the average keeps them.
- No-signal groups after step 30: 60% (seed 42, second run), 25% (seed 1), 42% (seed 2). Prediction was 20%.

### Why FP seed 42 may have stalled

This is a hypothesis from comparing single runs, not something tested. All seed 42 details here
come from the second run.

![FP per-decision strategy, seed 42 vs seed 2](results/fp_strategy_s42_vs_s2.png)

Calling a bet with a Jack always loses. In seeds 1 and 2 the policy learned to fold J when
facing a bet as seat 0 (by step 5 in seed 1, step 20 in seed 2). It also learned to fold J in
seat 1: by step 25 in seed 1, and by step 20 in seed 2. In
seed 2 the seat-1 fold appeared before any pool strategy ever bet as seat 0, so seat 1 never
faced a bet in training; one possible reason is transfer from the seat-0 decision, which
reads almost the same in the prompt.

In seed 42 neither J call changed in 60 steps. Seat 0 almost never bet in any pool
strategy (at most 2% of the time), so the seat-1 call got almost no practice, and the seat-0 call, which did get practice,
didn't move either. Those two calls alone hold exploitability at 0.333: with both set to fold,
the exact solver gives 0.167.

So a flat 0.333 here doesn't mean nothing trained. The policy's seat-1 betting changed a
lot (it stopped bluffing with J by step 5), but the leak that sets the score didn't.

## What this does and doesn't show

- One small model, short replies, three seeds: about training dynamics, not poker
  reasoning, and not about larger models.
- The primary metric favours whichever arm has fewer bad early checkpoints, and FP's
  early checkpoints can be bad. On the last checkpoint FP's mean is lower (0.277 against
  0.526), but that is the secondary metric and seed 1 drives most of the gap; self-play was
  better in seed 2.
- FP trained on about half as many replies per step as self-play, so the two arms differ in
  more than the opponent.
- The opponent pool plays measured tables (64 replies per information set), so it is a
  noisy copy of each past policy.
- Not compared run-for-run with TRL's 4B numbers: model, reply length and trainer differ.
- Possible follow-up, not run: start the FP pool with a few fixed strategies (random,
  always-bet) so every decision gets practice from step 1.

## Notes

- **Seed 42 was run twice.** The first full run (Dec 29) is the one in the results table;
  its notebook, with the scores at every measured step, is `results/seed42_first_run.ipynb`, but
  its per-step logs were not saved. The second run used the same code, seed and settings, and
  its logs are in `results/logs/`. It wasn't a reaction to the first run's result: it started at
  11:55 UTC, about 70 minutes after the first run and 95 minutes before that one finished.

  | Seed 42 | SP avg | FP avg | Gap | SP last | FP last |
  | --- | --- | --- | --- | --- | --- |
  | First run (counted) | 0.358 | 0.333 | 0.025 | 0.383 | 0.335 |
  | Second run | 0.219 | 0.333 | −0.114 | 0.667 | 0.333 |

  Fictitious play gave the same scores both times. Self-play's average moved by 0.14 on the
  same seed, more than the 0.1 bar, so three seeds can't settle this question: the honest
  reading is "no clear win at this scale", not "fictitious play doesn't help". The PREREG
  rules out reruns, so the second run doesn't replace the first; on it, the seed 42 gap
  would point the other way and FP would still win in 1 of 3 seeds.
  In `results/exploitability_all_runs.png`, the dashed seed 42 lines are the second run.
- In self-play seed 42 (second run), the gradient was exactly zero for steps 41 to 60, yet the
  measured strategy kept changing. Likely Adam momentum from steps 38 to 40; not checked.

## Prior work

- TRL `examples/async_grpo_self_play` (Dec 2026): self-play and best-response opponent,
  exact exploitability, average-of-checkpoints measured but not trained against.
- SPIRAL (ICLR 2026) and MARSHAL: LLM self-play on Kuhn poker among other games, no
  exploitability.
- SEPO (arXiv 2605.30854) and SPOKE (arXiv 2610.27028): LLM training on Kuhn with
  exploitability, against a fixed pool or a teacher.
- GARIP (arXiv 2606.22688) and Xia (2026): average-based or fictitious self-play on Kuhn
  with small networks and tabular agents.

## Reproduce

- Code and tests: [GitHub](https://github.com/nirdesho6o/kuhn-poker-env). Figures: `python results/plot.py results/logs results`.
- Training runs: [Kaggle notebook](https://www.kaggle.com/code/nirdesho6o/kuhn-poker-fictitious-play-vs-self-play) and the
  [code snapshot it ran](https://www.kaggle.com/datasets/nirdesho6o/kuhn-poker-env).
- Logs: `results/logs/`, also on [Hugging Face](https://huggingface.co/datasets/nirdesho6o/kuhn-fp-results).
- Environment: [`nirdesho6o/kuhn-fp`](https://app.primeintellect.ai/dashboard/environments/nirdesho6o/kuhn-fp)
  on the Prime Intellect Hub.
