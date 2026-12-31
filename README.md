# kuhn-poker-env

Does training a language model against a **fictitious-play opponent** (a random draw from its
own past strategies) avoid the exploitability rise that self-play can show in Kuhn poker?

**Result: inconclusive.** With Qwen3-1.7B, 60 GRPO steps and 3 seeds, fictitious play beat
self-play by the pre-registered margin (0.1 on average-strategy exploitability) in 1 of 3
seeds; the bar was 2 of 3. Rerunning self-play on one seed moved its score by 0.14, more than
the margin itself, so three seeds can't settle the question.

![Exploitability per step, all runs](results/exploitability_all_runs.png)

| Seed | Self-play avg | FP avg | Self-play last | FP last |
| --- | --- | --- | --- | --- |
| 42* | 0.358 | 0.333 | 0.383 | 0.335 |
| 1 | 0.244 | 0.330 | 1.010 | 0.247 |
| 2 | 0.264 | 0.162 | 0.186 | 0.250 |

Exploitability at step 60 in chips per hand; lower is better, 0 is a Nash equilibrium, the base
model is 0.333. *Seed 42 was run twice and the first run counts. Its scores come from its saved
notebook, `results/seed42_first_run.ipynb`; the full logs in `results/logs/` are from the second
run (dashed in the figure). Fictitious play also trained on about half as many
replies as self-play. [WRITEUP.md](WRITEUP.md) has the details and
[PREREG.md](PREREG.md) the pre-registration.

## Links
- [Environment on the Prime Intellect Hub](https://app.primeintellect.ai/dashboard/environments/nirdesho6o/kuhn-fp): `prime env install nirdesho6o/kuhn-fp`
- [Training notebook on Kaggle](https://www.kaggle.com/code/nirdesho6o/kuhn-poker-fictitious-play-vs-self-play) and the [code snapshot it ran](https://www.kaggle.com/datasets/nirdesho6o/kuhn-poker-env)
- [Results and write-up on Hugging Face](https://huggingface.co/datasets/nirdesho6o/kuhn-fp-results)

## Layout
- `kuhn_exploit/`: exact Kuhn poker best response and exploitability (NashConv/2, chips
  per hand), Nash family and reference strategies. Pure Python.
- `kuhn_fp/`: verifiers v1 environment, the model vs a scripted opponent (`nash`,
  `random`, `always_bet`, `always_check`, `king_only`, `table`, `pool`), plus
  `kuhn_fp.measure` for any OpenAI-compatible endpoint.
- `environments/kuhn_fp/`: the package published to the Prime Intellect Environments Hub.
- `kaggle/`: the training loop (`grpo_kuhn.py`), the notebook that ran it on free T4s, and the
  scripts that turn runs into tables and figures.
- `results/`: logs of six runs, the notebook of the first seed 42 run, the figures, and the
  script that draws them.
- `DESIGN.md`: design choices and prior work.
- `tests/`: 38 tests.

## Checks
- Exploitability matches OpenSpiel on 200+ strategies to 1e-7; Nash family 0, uniform random
  0.4583, king-only 0.25, always check/fold 1.0. It was also checked against TRL's
  implementation; set `TRL_GAMES` to TRL's `examples/async_grpo_self_play/games.py` to rerun
  that test.
- The environment: payoffs, forfeits, provider errors, seat alternation, pool files, and no
  strategy numbers in any prompt.
- The training loop on CPU with a tiny random Qwen3: game logic, padded log-probabilities
  (against an unpadded forward pass), gradients only on LoRA, save and resume.

## Quick start
```sh
pip install -e ".[test]" torch transformers peft matplotlib
PYTHONPATH=. pytest -q tests                            # 37 passed, 1 skipped (TRL check)
python -m kuhn_fp.measure --mock nash --samples 64      # positive control, no model needed
python results/plot.py results/logs results             # redraw the figures
vf-run kuhn-fp -m <model> -n 20 --env.opponent nash
```

## Publishing to the Environments Hub
The root packages are the source. After changing them, run `scripts/build_hub_env.sh` and bump
`version` in `environments/kuhn_fp/pyproject.toml`; `tests/test_env.py` fails if the copy is stale.
```sh
prime login
prime env push kuhn-fp --visibility PRIVATE   # run from the repo root
```

## License
MIT, see [LICENSE](LICENSE).
