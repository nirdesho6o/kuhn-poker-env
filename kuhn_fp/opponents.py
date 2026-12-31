"""Scripted opponents: each is a function (seat, card, history, rng) -> action."""

from __future__ import annotations

import json
import random
from pathlib import Path

from kuhn_exploit import strategies
from kuhn_exploit.core import DECISIONS, INFOSETS


def _parse_key(key: str) -> tuple:
    """Keys as written by TRL's Kuhn poker code ("0 | J | check bet") or
    by this package ("0|J|check-bet")."""
    seat, card, history = [p.strip() for p in key.split("|")]
    return (int(seat), card, history.replace(" ", "-"))


def load_table(obj: dict) -> dict:
    table = {_parse_key(k): float(v) for k, v in obj.items()}
    missing = [k for k in INFOSETS if k not in table]
    if missing:
        raise ValueError(f"strategy table is missing {missing}")
    return table


def load_pool(path: str | Path) -> list[dict]:
    """A JSONL pool: one strategy per line, either the table itself or under "strategy"."""
    pool = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            obj = json.loads(line)
            pool.append(load_table(obj.get("strategy", obj)))
    if not pool:
        raise ValueError(f"empty pool: {path}")
    return pool


def table_policy(table: dict):
    def act(seat: int, card: str, history: str, rng: random.Random) -> str:
        passive, aggressive = DECISIONS[history][1]
        return aggressive if rng.random() < table[(seat, card, history)] else passive

    return act


def make_opponent(kind: str, *, alpha: float = 1 / 3, path: str | None = None):
    """Returns (per_hand_factory, description). The factory takes an rng and returns the
    policy for one hand, so a pool opponent draws one past strategy per hand (fictitious play)."""
    named = {
        "nash": lambda: strategies.nash(alpha),
        "random": strategies.uniform_random,
        "always_bet": strategies.always_aggressive,
        "always_check": strategies.always_passive,
        "king_only": strategies.king_only,
    }
    if kind in named:
        policy = table_policy(named[kind]())
        return (lambda rng: policy), kind
    if kind == "table":
        policy = table_policy(load_table(json.loads(Path(path).read_text())))
        return (lambda rng: policy), f"table:{path}"
    if kind == "pool":
        pool = [table_policy(t) for t in load_pool(path)]
        return (lambda rng: rng.choice(pool)), f"pool:{path} ({len(pool)} strategies)"
    raise ValueError(f"unknown opponent {kind!r}")
