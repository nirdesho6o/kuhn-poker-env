# kuhn-fp

One hand of Kuhn poker per rollout. The model plays one seat against a scripted
opponent, and the reward is its net chips for the hand (−2 to +2). An illegal reply after
one retry forfeits the hand for −2 (`--env.forfeit-reward`), so it is always worse than
folding. A hand cut off by a provider error gets no payoff.

Kuhn poker has 3 cards (J, Q, K), one ante each and one round of betting, so its 12
decision points can be solved exactly. That makes it a clean test bed for multi-agent RL
with language models: any strategy's exploitability can be computed exactly, not estimated.

## Opponents

`--env.opponent` picks one:

| Opponent | What it plays |
| --- | --- |
| `nash` (default) | A Nash equilibrium; `--env.opponent-alpha` sets seat 0's J bluff rate (0 to 1/3) |
| `random` | 50/50 at every decision |
| `always_bet`, `always_check`, `king_only` | Fixed reference strategies |
| `table` | A strategy table from `--env.opponent-path` (JSON) |
| `pool` | Fictitious play: each hand draws one strategy from a JSONL pool of past strategies |

The model's seat alternates by hand (`--env.model-seat -1`), or pin it with 0 or 1.

## Quick start

```sh
prime env install nirdesho6o/kuhn-fp
prime eval run kuhn-fp -m openai/gpt-4.1-mini -n 20
```

## Measuring exploitability

`python -m kuhn_fp.measure` samples a model's replies at all 12 decision points through
any OpenAI-compatible endpoint and reports its exact exploitability (NashConv/2, chips per
hand: 0 for Nash, 0.458 for uniform random). The solver is checked against OpenSpiel to 1e-7.

## Other Kuhn poker environments on the Hub

- `nph4rd/kuhn-poker`: two-model self-play over several rounds (verifiers v0, TextArena).
- `primeintellect/gtbench-eval`: includes Kuhn poker against a scripted Nash or random opponent.

This one adds opponents loaded from strategy files, a fictitious-play pool, and exact
exploitability measurement.

## Related study

A small pre-registered study trained Qwen3-1.7B on the same game and prompts, with a separate
training loop, against a fictitious-play pool and against itself (3 seeds, 60 GRPO steps). The
result was inconclusive: fictitious play won by the pre-registered margin in 1 of 3 seeds.
[Write-up](https://github.com/nirdesho6o/kuhn-poker-env/blob/main/WRITEUP.md).

## License
MIT.
