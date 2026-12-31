"""The verifiers environment driven by fake agents (no model, no verifiers runtime):
game flow, payoffs, forfeits, seat alternation, the pool opponent, and prompt leakage."""

import asyncio
import json
import random
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import pytest

pytest.importorskip("verifiers")

from kuhn_exploit import INFOSETS, strategies  # noqa: E402
from kuhn_exploit.core import DECISIONS  # noqa: E402
from kuhn_fp.measure import infoset_messages  # noqa: E402
from kuhn_fp.opponents import load_pool, make_opponent  # noqa: E402
from kuhn_fp.prompts import parse_action, system_prompt, turn_prompt  # noqa: E402
from kuhn_fp.taskset import KuhnFPData, KuhnFPEnv, KuhnFPEnvConfig, KuhnFPTask, deal_and_seat  # noqa: E402


@dataclass
class FakeSegment:
    last_reply: str
    terminated: bool = False


@dataclass
class FakeReward:
    score: float


@dataclass
class FakeTrace:
    rewards: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    is_format_violation: bool = False
    has_error: bool = False

    def record_reward(self, name, value, weight=1.0):
        self.rewards[name] = FakeReward(value)

    def record_metric(self, name, value):
        self.metrics[name] = value


class FakeInteraction:
    def __init__(self, policy, system):
        self.policy, self.system, self.trace, self.prompts = policy, system, FakeTrace(), []

    async def turn(self, prompt):
        self.prompts.append(prompt)
        return FakeSegment(self.policy(self.system, prompt))


class FakeAgents:
    def __init__(self, policy):
        self.policy, self.last = policy, None

    @property
    def player(self):
        return self

    @asynccontextmanager
    async def interaction(self, task):
        self.last = FakeInteraction(self.policy, task.data.system_prompt)
        yield self.last


def env(**kw):
    return KuhnFPEnv(KuhnFPEnvConfig(taskset={"id": "kuhn-fp"}, **kw))


def task(seed):
    return KuhnFPTask(KuhnFPData(idx=seed, name=f"hand#{seed}", prompt=None, info={"seed": seed}))


def play(e, seed, policy):
    agents = FakeAgents(policy)
    asyncio.run(e.run(task(seed), agents))
    return agents.last


def always(action_aggr):
    def pol(system, prompt):
        legal = re.findall(r"\[(\w+)\]", prompt.split("legal actions:")[-1])
        return f"I think... [{legal[1] if action_aggr else legal[0]}]"
    return pol


def test_payoffs_and_seats_vs_always_check_opponent():
    e = env(opponent="always_check")
    for seed in range(60):
        it = play(e, seed, always(True))  # model always bets/calls
        k = it.trace.info["kuhn"]
        cards, seat = deal_and_seat(seed, -1)
        assert k["seat"] == seed % 2 == seat
        chips = it.trace.rewards["payoff"].score
        if seat == 0:  # model bets, opponent folds
            assert k["history"] == "bet-fold" and chips == 1.0
        else:  # opponent checks, model bets, opponent folds
            assert k["history"] == "check-bet-fold" and chips == 1.0


def test_zero_sum_against_itself_via_nash_expectation():
    """Model plays Nash (scripted through the prompt) vs a Nash opponent: mean chips for the model
    over both seats should be about 0 (seat 0 loses 1/18, seat 1 wins 1/18)."""
    nash = strategies.nash(1 / 3)
    rng = random.Random(0)

    def nash_policy(system, prompt):
        seat = int(re.search(r"as Player (\d)", system).group(1))
        card = re.search(r"Your private card: ([JQK])", system).group(1)
        so_far = prompt.split("Betting so far:")[1].split("\n")[0]
        tokens = re.findall(r"(checked|bet 1 chip|called|folded)", so_far)
        m = {"checked": "check", "bet 1 chip": "bet", "called": "call", "folded": "fold"}
        history = "-".join(m[t] for t in tokens)
        p_ag = nash[(seat, card, history)]
        legal = DECISIONS[history][1]
        return f"[{legal[1] if rng.random() < p_ag else legal[0]}]"

    e = env(opponent="nash")
    total = [play(e, seed, nash_policy).trace.rewards["payoff"].score for seed in range(6000)]
    assert sum(total) / len(total) == pytest.approx(0.0, abs=0.06)


def test_forfeit_after_retries():
    e = env(opponent="nash", invalid_retries=1)
    it = play(e, 0, lambda s, p: "[check] or maybe [bet]")  # ambiguous every time
    assert it.trace.metrics["forfeit"] == 1.0
    assert it.trace.rewards["payoff"].score == -2.0  # worse than folding (-1)
    assert len(it.prompts) == 2  # first ask + one retry
    it = play(env(opponent="nash", forfeit_reward=-1.0), 0, lambda s, p: "no idea")
    assert it.trace.rewards["payoff"].score == -1.0


@pytest.mark.parametrize("has_error", [True, False])
def test_terminated_run_forfeits_only_without_an_error(has_error):
    """A provider error voids the hand; running out of a budget still forfeits it."""

    class Ended(FakeInteraction):
        async def turn(self, prompt):
            self.trace.has_error = has_error
            return FakeSegment("", terminated=True)

    class EndedAgents(FakeAgents):
        @asynccontextmanager
        async def interaction(self, task):
            self.last = Ended(self.policy, task.data.system_prompt)
            yield self.last

    agents = EndedAgents(None)
    asyncio.run(env(opponent="nash").run(task(0), agents))
    trace = agents.last.trace
    assert trace.info["kuhn"]["errored"] is has_error
    if has_error:
        assert "payoff" not in trace.rewards and "forfeit" not in trace.metrics
    else:
        assert trace.rewards["payoff"].score == -2.0 and trace.metrics["forfeit"] == 1.0


def test_parser_adversarial():
    legal = ("check", "bet")
    assert parse_action("I will [BET]", legal) == "bet"
    assert parse_action("[ check ]", legal) == "check"
    assert parse_action("[bet] [bet]", legal) == "bet"
    assert parse_action("[check] then [bet]", legal) is None
    assert parse_action("[call]", legal) is None
    assert parse_action("", legal) is None
    assert parse_action("bet", legal) is None


def test_pool_opponent_reads_training_pool_format(tmp_path):
    """A pool written with TRL's Kuhn poker code uses its keys ("0 | J | check bet")."""
    nash = strategies.nash(0.0)
    line = {"version": 0, "strategy": {f"{s} | {c} | {h.replace('-', ' ')}": p for (s, c, h), p in nash.items()}}
    path = tmp_path / "pool.jsonl"
    path.write_text(json.dumps(line) + "\n" + json.dumps(line) + "\n")
    pool = load_pool(path)
    assert len(pool) == 2 and pool[0] == nash
    factory, name = make_opponent("pool", path=str(path))
    assert "2 strategies" in name


def test_no_strategy_numbers_or_labels_leak_into_prompts():
    """The model must never see opponent probabilities, Nash values or exploitability."""
    texts = []
    for seat, card, h in INFOSETS:
        for m in infoset_messages(seat, card, h):
            texts.append(m["content"])
    e = env(opponent="nash")
    for seed in range(20):
        it = play(e, seed, always(False))
        texts += [it.system] + it.prompts
    blob = "\n".join(texts).lower()
    for banned in ("nash", "exploit", "equilibri", "1/3", "0.33", "probab", "opponent strategy", "alpha"):
        assert banned not in blob, banned


def test_load_environment_entry_point():
    import kuhn_fp

    e = kuhn_fp.load_environment(opponent="random", model_seat=1)
    assert isinstance(e, KuhnFPEnv)
    assert e.config.opponent == "random" and e.config.model_seat == 1


def test_verifiers_plugin_loader_finds_env():
    from verifiers.v1.utils.loaders import environment_class, taskset_class

    assert environment_class("kuhn-fp") is KuhnFPEnv
    assert taskset_class("kuhn-fp").__name__ == "KuhnFPTaskset"


def test_hub_copy_matches_source():
    import filecmp
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for pkg in ("kuhn_fp", "kuhn_exploit"):
        for f in (root / pkg).glob("*.py"):
            assert filecmp.cmp(f, root / "environments/kuhn_fp" / pkg / f.name, shallow=False), (
                f"{pkg}/{f.name} changed: rerun scripts/build_hub_env.sh"
            )
