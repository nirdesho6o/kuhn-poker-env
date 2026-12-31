# Kuhn poker: fictitious-play opponent, design

Written Dec 28 2026, before the runs, and trimmed afterwards to what was run. Results are in
WRITEUP.md; the pre-registration is PREREG.md.

## 0. Prior work and what this adds

| Prior work | What it does | Gap it leaves |
| --- | --- | --- |
| verifiers repo, `environments/kuhn_poker` | Self-play env, both seats are models, reward = chips won | No exploitability, no scripted opponents |
| Environments Hub `nph4rd/kuhn-poker` (0.1.0, Mar 2026) | Two-model self-play over several rounds on TextArena, verifiers v0, reward = chips | No scripted opponents, no exploitability |
| Environments Hub `primeintellect/gtbench-eval` (0.1.1, Sep 2026) | GTBench games as a verifiers v1 eval; its Kuhn poker task plays a scripted Nash or random opponent | No past-strategy pool or custom tables, no exploitability |
| TRL `examples/async_grpo_self_play` (merged Dec 11 2026) | GRPO self-play, Qwen3.5-4B LoRA, exact exploitability, average-of-checkpoints exploitability, 30% best-response opponent, 3 seeds | Measures the average of past checkpoints but never trains against it |
| StrategyBench, riverline | Exact exploitability evaluation of LLMs | Eval only |
| SPIRAL (ICLR 2026), MARSHAL | LLM self-play on Kuhn among other games | No opponent pool, no exploitability |
| SEPO (arXiv 2605.30854), SPOKE (arXiv 2610.27028) | LLM training on Kuhn with exploitability: penalty vs a fixed pool; teacher distillation | Neither uses past checkpoints as opponents |
| Xia 2026 (journal), GARIP (arXiv 2606.22688) | Fictitious / average-anchored self-play on Kuhn | Tabular Q-learning, DQN, small MLPs, not LLMs |
| MAFP (arXiv 2606.19308) | Fictitious play by prompting LLMs at inference | No training |

Searched Dec 28 2026 (Lacuna, OpenAlex, web). The two Hub environments were read from source on
Dec 31 2026. Not searched: GitHub issues (no GitHub access
here) and the comments on TRL's pull request (page didn't load).

What this adds: the textbook fix (fictitious play) for the failure TRL documented, tested with
an LLM at small scale against self-play trained with the same code. TRL's published numbers
are context, not a baseline.

## 1. Construct
How close a model's Kuhn poker strategy is to equilibrium, measured as exact
exploitability (chips per hand a best responder wins, NashConv/2). It matters because
exploitability is a worst-case measure of a strategic agent, which win rate against one
opponent hides (TRL's policies stop losing to Nash while becoming more exploitable).

## 2. Unit of evaluation
- Training: one hand vs a scripted opponent drawn from the pool of the policy's own
  measured strategies; reward = chips won (+1/+2/-1/-2); illegal move = forfeit (-2).
- Evaluation: one checkpoint. Its strategy is estimated from k sampled replies at each of
  the 12 information sets; label = exact exploitability of that table.

## 3. Verifier
Programmatic. Payoffs are the game's rules; exploitability is exact game-tree
enumeration (all 64 pure strategies per seat). No LLM judge anywhere.

## 4. Environment
Two artifacts. (a) Training: `kaggle/grpo_kuhn.py`, a small GRPO loop modeled on TRL's
example, with self-play and fictitious play behind one flag. (b) Portable: a verifiers v1
`Env` (`kuhn_fp/`) with one model seat and a host-side scripted opponent (Nash, random,
fixed table, or a fictitious-play pool read from a JSONL file), null
harness, for prime-rl or the Environments Hub. The model sees only its card, the betting so
far and its legal actions.

## 5. Data
Deals are seeded and uniform over the 6 card pairs; seats alternate. No dataset.

## 6. Task wording
Rules in the system prompt, legal moves listed each turn, exactly one bracketed action.
Ambiguity risk: replies naming both actions. Rule (as in verifiers): two bracketed legal
actions = invalid, one retry, then forfeit.

## 7. The six checks
1. Validity: chips won against one fixed opponent can be maximised by exploiting that
   opponent, which is the point of measuring exploitability separately. The training
   reward is not the headline metric.
2. Ground truth: closed-form Nash family (Kuhn 1950); exploitability code agrees with
   OpenSpiel (200 random + reference strategies) and TRL (100 random) to 1e-7; Nash
   family gives 0, uniform random 0.4583, king-only 0.25, always check/fold 1.0.
3. Judge reliability: no LLM judge.
4. Statistics: at k=64 replies per infoset a Nash player measures about 0.02 (biased up
   near equilibrium) and a mixed strategy scatters about +/-0.07 (uniform random, true
   0.458, measured 0.37-0.51 across seeds). Report k, a bootstrap 95% CI, and the Nash
   floor at the same k. 3 seeds per condition.
5. Gaming resistance: the model can't see the opponent's table, the grader, or any
   probabilities; parser tests for double brackets, case, illegal moves, empty replies;
   a leakage test that no strategy number appears in a rendered prompt.
6. Difficulty: base models sit at 0.27-0.36, far from 0 and from 1, so not saturated.

## 8. Controls
- Positive: scripted Nash player through the same sampling path scores about 0 (only
  sampling bias); best response vs a known table recovers the closed-form value.
- Negative: uniform random 0.458, always-passive 1.0; a model that always forfeits gets
  -2 chips per hand (the forfeit reward).

## 9. Models
Qwen3-1.7B, both conditions trained with the same code, so the comparison is within this
scale; TRL's Qwen3.5-4B numbers are context only.

## 10. Pre-registration
See PREREG.md, written before the first full run.

## 11. Known limitations
Kuhn is tiny (12 infosets): a result here says little about larger games. The pool
opponent plays measured tables (64 replies per infoset), so it is a noisy copy of each past
policy and lags by up to 5 steps. Fictitious play guarantees the average, not the last
iterate, so the last checkpoint may stay exploitable even if the method works. The
measurement prompt shows seat 0's earlier [check] as a bare reply, not its full reasoning
(same as TRL). Novelty rests on the searches above, not an exhaustive review.
