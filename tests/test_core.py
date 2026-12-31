"""Outside checks for the exploitability code.

1. Known closed-form values (Kuhn 1950 Nash family, uniform random 0.4583, ...).
2. OpenSpiel's independent implementation (skipped if open_spiel isn't installed).
3. Hugging Face TRL's independent implementation (skipped unless TRL_GAMES points at
   trl/examples/async_grpo_self_play/games.py).
"""

import importlib.util
import os
import random

import pytest

from kuhn_exploit import (
    INFOSETS, GAME_VALUE_SEAT0, average_strategy, best_response, expected_value0,
    exploitability, per_seat_exploitability, strategies,
)

TOL = 1e-9


def random_strategy(rng):
    return {k: rng.random() for k in INFOSETS}


@pytest.mark.parametrize("alpha", [0.0, 0.05, 1 / 6, 0.3, 1 / 3])
def test_nash_family_is_unexploitable(alpha):
    s = strategies.nash(alpha)
    assert exploitability(s) == pytest.approx(0.0, abs=TOL)
    assert expected_value0(s, s) == pytest.approx(GAME_VALUE_SEAT0, abs=TOL)


@pytest.mark.parametrize(
    "name,expected",
    [
        ("uniform_random", 11 / 24),  # 0.4583, matches OpenSpiel and TRL README
        ("king_only", 0.25),  # TRL README: 0.25
        ("always_passive", 1.0),  # StrategyBench: always check/fold 1.000
        ("always_aggressive", 1 / 3),
    ],
)
def test_reference_values(name, expected):
    assert exploitability(strategies.REFERENCE[name]()) == pytest.approx(expected, abs=TOL)


def test_trl_reported_pure_strategy():
    # TRL README: "betting with every card in both seats and calling a bet only with
    # the king (0.42)". Their table shows 0.417 = 5/12.
    s = {k: (1.0 if k[2] in ("", "check") else float(k[1] == "K")) for k in INFOSETS}
    assert exploitability(s) == pytest.approx(5 / 12, abs=TOL)


def test_perturbing_nash_is_exploitable():
    s = strategies.nash(1 / 3)
    s[(1, "Q", "bet")] = 0.9  # over-calling with the queen
    assert exploitability(s) > 0.01


def test_exploitability_nonnegative_and_seat_split_consistent():
    rng = random.Random(0)
    for _ in range(200):
        s = random_strategy(rng)
        e = exploitability(s)
        split = per_seat_exploitability(s)
        assert e >= -TOL
        assert split["seat0_exploited"] >= -TOL and split["seat1_exploited"] >= -TOL
        assert (split["seat0_exploited"] + split["seat1_exploited"]) / 2 == pytest.approx(e, abs=TOL)


def test_best_response_beats_or_ties_every_pure_strategy():
    rng = random.Random(1)
    s = random_strategy(rng)
    br, v = best_response(s, 1)
    for _ in range(50):
        alt = {k: float(rng.random() < 0.5) for k in INFOSETS if k[0] == 1}
        full = dict(s)
        full.update(alt)
        assert -expected_value0(full, full) <= v + TOL


def test_average_of_pure_strategies_is_realisation_equivalent():
    """Average of always-bet and always-check for seat 0 vs any opponent should give the
    mean of the two values (realisation equivalence)."""
    rng = random.Random(2)
    a, b = strategies.always_aggressive(), strategies.always_passive()
    avg = average_strategy([a, b])
    opp = random_strategy(rng)
    def mix(s0):
        full = dict(opp)
        full.update({k: v for k, v in s0.items() if k[0] == 0})
        return full
    v_avg = expected_value0(mix(avg), mix(avg))
    v_mean = (expected_value0(mix(a), mix(a)) + expected_value0(mix(b), mix(b))) / 2
    assert v_avg == pytest.approx(v_mean, abs=TOL)


# ---------- OpenSpiel cross-check ----------
pyspiel = pytest.importorskip("pyspiel") if importlib.util.find_spec("pyspiel") else None


def _openspiel_exploitability(strategy):
    from open_spiel.python import policy as policy_lib
    from open_spiel.python.algorithms import exploitability as os_expl

    game = pyspiel.load_game("kuhn_poker")
    pol = policy_lib.TabularPolicy(game)
    cards = {"0": "J", "1": "Q", "2": "K"}
    hist = {"": "", "p": "check", "b": "bet", "pb": "check-bet"}
    for info, idx in pol.state_lookup.items():
        # OpenSpiel info state string: "<card><actions>", actions p=pass b=bet
        card, h = cards[info[0]], hist[info[1:]]
        seat = 0 if h in ("", "check-bet") else 1
        p = strategy[(seat, card, h)]
        pol.action_probability_array[idx] = [1 - p, p]
    return os_expl.exploitability(game, pol)


@pytest.mark.skipif(pyspiel is None, reason="open_spiel not installed")
def test_matches_openspiel():
    rng = random.Random(3)
    cases = [f() for f in strategies.REFERENCE.values()]
    cases += [random_strategy(rng) for _ in range(100)]
    cases += [{k: float(rng.random() < 0.5) for k in INFOSETS} for _ in range(100)]
    for s in cases:
        assert exploitability(s) == pytest.approx(_openspiel_exploitability(s), abs=1e-7)


# ---------- TRL cross-check ----------
TRL_GAMES = os.environ.get("TRL_GAMES")


@pytest.mark.skipif(not TRL_GAMES or not os.path.exists(TRL_GAMES or ""), reason="set TRL_GAMES")
def test_matches_trl():
    spec = importlib.util.spec_from_file_location("trl_games", TRL_GAMES)
    trl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trl)
    rng = random.Random(4)
    for _ in range(100):
        s = random_strategy(rng)
        theirs = {(seat, card, h.replace("-", " ")): p for (seat, card, h), p in s.items()}
        assert exploitability(s) == pytest.approx(trl.exploitability(theirs), abs=1e-7)
