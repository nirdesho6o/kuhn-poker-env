"""Measure a model's Kuhn poker strategy and its exact exploitability.

For each of the 12 information sets, sample k replies from an OpenAI-compatible chat
endpoint with the environment's own prompts, estimate P(bet or call) over legal replies,
and report exploitability (NashConv/2, chips per hand) with a 95% bootstrap interval over
the k replies per information set.

    python -m kuhn_fp.measure --base-url http://localhost:8000/v1 --model my-lora \
        --samples 64 --temperature 1.0 --history runs/history.jsonl --label step-20

    python -m kuhn_fp.measure --mock nash --samples 64      # positive control, no model
    python -m kuhn_fp.measure --mock random --samples 64    # negative control

The API key, if the endpoint needs one, is read from the environment variable named by
--api-key-env (default OPENAI_API_KEY). It is never written to the output.

Sampling noise matters at small k. Near equilibrium the plug-in estimate is biased upward
(Nash measures about 0.02 at k=64 and 0.007 at k=256, not 0); for a mixed non-equilibrium
strategy it scatters both ways (uniform random, true 0.458, measures 0.37 to 0.51 at k=64).
Always report the bootstrap interval and the --mock nash floor at the same k.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kuhn_exploit import strategies
from kuhn_exploit.core import DECISIONS, INFOSETS, average_strategy, exploitability, per_seat_exploitability

from .prompts import parse_action, system_prompt, turn_prompt


def infoset_messages(seat: int, card: str, history: str) -> list[dict]:
    """The chat at an information set. Seat 0 facing a bet after its own check sees its
    check as an assistant turn, as it would have in the game."""
    msgs = [{"role": "system", "content": system_prompt(seat, card)}]
    if history == "check-bet":
        msgs.append({"role": "user", "content": turn_prompt(0, "")})
        msgs.append({"role": "assistant", "content": "[check]"})
    msgs.append({"role": "user", "content": turn_prompt(seat, history)})
    return msgs


def chat(base_url, model, messages, temperature, max_tokens, api_key, timeout=300):
    body = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    ).encode()
    req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"].get("content") or ""


def sample_replies(args) -> dict:
    """infoset -> list of parsed actions (None for an illegal reply)."""
    rng = random.Random(args.seed)
    mock = None
    if args.mock:
        mock = {"nash": strategies.nash(1 / 3), "random": strategies.uniform_random(),
                "king_only": strategies.king_only()}[args.mock]
    api_key = os.environ.get(args.api_key_env) if not args.mock else None
    jobs = [(k, i) for k in INFOSETS for i in range(args.samples)]

    def one(job):
        (seat, card, history), _ = job
        legal = DECISIONS[history][1]
        if mock is not None:
            # Same parsing path as a real model: render a reply, then parse it.
            reply = f"[{legal[1] if rng.random() < mock[(seat, card, history)] else legal[0]}]"
        else:
            reply = chat(args.base_url, args.model, infoset_messages(seat, card, history),
                         args.temperature, args.max_tokens, api_key)
        return job[0], parse_action(reply, legal), reply

    out = {k: [] for k in INFOSETS}
    raw = []
    with ThreadPoolExecutor(max_workers=1 if mock is not None else args.concurrency) as pool:
        for key, action, reply in pool.map(one, jobs):
            out[key].append(action)
            if len(raw) < args.keep_raw:
                raw.append({"infoset": "|".join(map(str, key)), "reply": reply, "parsed": action})
    return out, raw


def estimate(actions: dict) -> tuple[dict, float]:
    table, illegal, total = {}, 0, 0
    for key, acts in actions.items():
        aggressive = DECISIONS[key[2]][1][1]
        legal = [a for a in acts if a is not None]
        illegal += len(acts) - len(legal)
        total += len(acts)
        # No legal reply at all: 0.5, and the illegal rate flags it.
        table[key] = sum(a == aggressive for a in legal) / len(legal) if legal else 0.5
    return table, illegal / max(total, 1)


def bootstrap_ci(actions: dict, n_boot: int, seed: int) -> tuple[float, float]:
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        resampled = {k: [rng.choice(v) for _ in v] for k, v in actions.items()}
        vals.append(exploitability(estimate(resampled)[0]))
    vals.sort()
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default=None)
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mock", choices=["nash", "random", "king_only"], default=None)
    p.add_argument("--history", default=None, help="JSONL; appends this measure and reports the average strategy")
    p.add_argument("--label", default=None)
    p.add_argument("--keep-raw", type=int, default=24, help="raw replies kept in the output, for hand checks")
    args = p.parse_args(argv)
    if not args.mock and not args.model:
        p.error("--model is required unless --mock is set")

    actions, raw = sample_replies(args)
    table, illegal_rate = estimate(actions)
    lo, hi = bootstrap_ci(actions, args.bootstrap, args.seed)
    result = {
        "label": args.label,
        "model": args.model or f"mock:{args.mock}",
        "samples_per_infoset": args.samples,
        "temperature": args.temperature,
        "exploitability": exploitability(table),
        "exploitability_ci95": [lo, hi],
        **per_seat_exploitability(table),
        "illegal_rate": illegal_rate,
        "strategy": {"|".join(map(str, k)): v for k, v in table.items()},
        "raw_sample": raw,
    }
    if args.history:
        path = Path(args.history)
        past = [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []
        tables = [{tuple(int(x) if i == 0 else x for i, x in enumerate(k.split("|"))): v
                   for k, v in h["strategy"].items()} for h in past] + [table]
        result["average_strategy_exploitability"] = exploitability(average_strategy(tables))
        result["history_size"] = len(tables)
        with path.open("a") as f:
            f.write(json.dumps({k: v for k, v in result.items() if k != "raw_sample"}) + "\n")
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
