"""kuhn-fp: one Kuhn poker hand per rollout, the model in one seat and a scripted
opponent in the other (Nash, random, a fixed table, or a fictitious-play pool of past
strategies). Reward = the model's chips for the hand. Exploitability is measured
separately with `python -m kuhn_fp.measure` (see the README)."""

from __future__ import annotations

import random
from collections.abc import Iterator
from itertools import count

from pydantic import Field

import verifiers.v1 as vf

from kuhn_exploit.core import DECISIONS, is_terminal, next_history, payoff0

from .opponents import make_opponent
from .prompts import parse_action, system_prompt, turn_prompt

CARDS = ("J", "Q", "K")


class KuhnFPData(vf.TaskData):
    info: dict
    """The hand's seed: deal, model seat and opponent draws are reproducible from it."""


class KuhnFPTask(vf.Task[KuhnFPData]):
    def passed(self, trace: vf.Trace) -> bool:
        reward = trace.rewards.get("payoff")
        return reward is not None and reward.score > 0


class KuhnFPConfig(vf.TasksetConfig):
    pass


class KuhnFPEnvConfig(vf.EnvConfig):
    player: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})
    opponent: str = "nash"
    """nash | random | always_bet | always_check | king_only | table | pool"""
    opponent_alpha: float = Field(1 / 3, ge=0.0, le=1 / 3)
    """Nash family parameter for opponent=nash (seat 0's bluffing rate with J)."""
    opponent_path: str | None = None
    """JSON strategy table (opponent=table) or JSONL pool (opponent=pool)."""
    model_seat: int = Field(-1, ge=-1, le=1)
    """0 or 1 to pin the model's seat; -1 alternates by hand index."""
    invalid_retries: int = Field(1, ge=0)
    """Re-prompts (with feedback) before an unparseable move forfeits the hand."""
    forfeit_reward: float = Field(-2.0, le=-1.0)
    """Reward for a forfeited hand. -2 (the worst legal outcome, as in the Kaggle training
    runs) keeps an illegal reply worse than folding; -1 would make the two equal."""


def deal_and_seat(seed: int, model_seat: int) -> tuple[tuple[str, str], int]:
    rng = random.Random(f"deal-{seed}")
    cards = tuple(rng.sample(CARDS, 2))
    seat = model_seat if model_seat in (0, 1) else seed % 2
    return cards, seat


class KuhnFPEnv(vf.Env[KuhnFPEnvConfig]):
    def __init__(self, config: KuhnFPEnvConfig) -> None:
        super().__init__(config)
        self._opponent_factory, self._opponent_name = make_opponent(
            config.opponent, alpha=config.opponent_alpha, path=config.opponent_path
        )

    async def run(self, task, agents):
        seed = task.data.info["seed"]
        cards, seat = deal_and_seat(seed, self.config.model_seat)
        opp_rng = random.Random(f"opponent-{seed}")
        opponent = self._opponent_factory(opp_rng)
        seat_task = KuhnFPTask(
            KuhnFPData(
                idx=task.data.idx,
                info=task.data.info,
                prompt=None,
                system_prompt=system_prompt(seat, cards[seat]),
            )
        )
        history = ""
        forfeited = False

        async def ask(interaction) -> str | None:
            legal = DECISIONS[history][1]
            prompt = turn_prompt(seat, history)
            for _ in range(self.config.invalid_retries + 1):
                segment = await interaction.turn(prompt)
                if segment.terminated:
                    return None
                action = parse_action(segment.last_reply, legal)
                if action is not None:
                    return action
                prompt = f"That was not a legal move. Reply with exactly one of [{legal[0]}] or [{legal[1]}]."
            return None

        async with agents.player.interaction(seat_task) as interaction:
            while not is_terminal(history):
                actor = DECISIONS[history][0]
                if actor == seat:
                    action = await ask(interaction)
                    if action is None:
                        forfeited = True
                        break
                else:
                    action = opponent(actor, cards[actor], history, opp_rng)
                history = next_history(history, action)
        trace = interaction.trace
        if forfeited:
            chips = self.config.forfeit_reward
        else:
            net0 = payoff0(history, cards)
            chips = net0 if seat == 0 else -net0
        # A provider or runtime error is not the model's move: no payoff, no forfeit. Running
        # out of a turn or token budget is not an error, so it still forfeits.
        errored = trace.has_error
        if not trace.is_format_violation and not errored:
            trace.record_reward("payoff", float(chips))
            trace.record_metric("forfeit", float(forfeited))
        trace.record_metric("model_seat", float(seat))
        trace.info["kuhn"] = {
            "seat": seat,
            "cards": list(cards),
            "history": history,
            "seed": seed,
            "forfeited": forfeited and not errored,
            "errored": errored,
            "opponent": self._opponent_name,
        }


class KuhnFPTaskset(vf.Taskset[KuhnFPTask, KuhnFPConfig]):
    INFINITE = True

    def load(self) -> Iterator[KuhnFPTask]:
        for i in count():
            yield KuhnFPTask(KuhnFPData(name=f"hand#{i}", prompt=None, info={"seed": i}))
