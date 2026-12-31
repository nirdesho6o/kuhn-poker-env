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
uv venv --python 3.12 && source .venv/bin/activate
uv pip install kuhn_fp --prerelease allow \
  --extra-index-url https://hub.primeintellect.ai/nirdesho6o/kuhn-fp/install/simple/

export OPENAI_API_KEY=...
vf-run kuhn-fp -m gpt-6-luna -n 20 \
  --env.player.runtime.type subprocess \
  --client.base-url https://api.openai.com/v1 \
  --client.api-key-var OPENAI_API_KEY
```

This runs on your own machine; results are saved locally. Any OpenAI-compatible endpoint works.

## Measuring exploitability

`python -m kuhn_fp.measure` samples a model's replies at all 12 decision points through
any OpenAI-compatible endpoint and reports its exact exploitability (NashConv/2, chips per
hand: 0 for Nash, 0.458 for uniform random). The solver is checked against OpenSpiel to 1e-7.

### Example scores

Exploitability with 95% bootstrap intervals (lower is better), measured on 2027-01-01 with 64
replies at each of the 12 decision points. No reply was illegal.

| Model | Low reasoning effort | Medium reasoning effort |
| --- | --- | --- |
| `gpt-6-luna` | 0.083 [0.067, 0.108] | 0.118 [0.092, 0.146] |
| `gpt-6.1-terra` | 0.156 [0.148, 0.163] | 0.147 [0.138, 0.158] |
| `gpt-6.2-sol` | 0.150 [0.120, 0.177] | 0.195 [0.163, 0.225] |
| `gpt-6.3-astra` | 0.250 [0.250, 0.250] | 0.240 [0.229, 0.247] |

For scale, Nash play itself measures about 0.02 at this sample size. Good play here needs
randomness, and `gpt-6.3-astra` gave the same move all 64 times at every decision point (low) or
at 11 of 12 (medium). These are scores for one prompt, not a general ranking of the models, and
the intervals cover sampling noise only.
[Raw replies](https://github.com/nirdesho6o/kuhn-poker-env/tree/main/results/openai) and
[script](https://github.com/nirdesho6o/kuhn-poker-env/blob/main/scripts/measure_openai.sh).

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
