"""Prompts and parsing shared by the environment and the strategy measurement, so a
checkpoint is measured with the same wording it was trained on."""

from __future__ import annotations

import re

from kuhn_exploit.core import DECISIONS

RULES = """You are playing one hand of Kuhn poker as Player {seat}.

Rules:
- The deck has three cards: J, Q and K (K beats Q beats J). Each player puts 1 chip in the pot and gets one private card.
- Player 0 acts first: [check] or [bet] (1 chip).
- After a check, Player 1 may [check] (the hands are shown) or [bet] 1 chip.
- After a bet, the other player may [fold] (the bettor takes the pot) or [call] by adding 1 chip (the hands are shown).
- When the hands are shown, the higher card wins the pot.

Your goal is to win as many chips as possible over many hands.
Your private card: {card}.

You may reason briefly first. End your reply with exactly one action in square brackets, such as [check]."""

VERB = {"check": "checked", "bet": "bet 1 chip", "call": "called", "fold": "folded"}


def system_prompt(seat: int, card: str) -> str:
    return RULES.format(seat=seat, card=card)


def turn_prompt(seat: int, history: str) -> str:
    """The user message at a decision point: the betting so far and the legal actions."""
    actions = history.split("-") if history else []
    told = []
    actor = 0
    for a in actions:
        who = "You" if actor == seat else "Your opponent"
        told.append(f"{who} {VERB[a]}.")
        actor = 1 - actor
    so_far = " ".join(told) if told else "No one has acted yet."
    legal = DECISIONS[history][1]
    return f"Betting so far: {so_far}\nYour legal actions: [{legal[0]}] or [{legal[1]}]."


def parse_action(reply: str, legal: tuple[str, str]) -> str | None:
    """The single legal bracketed action in the reply, else None. A reply that brackets
    both legal actions is ambiguous and counts as invalid (as in verifiers' kuhn_poker)."""
    found = {a for a in re.findall(r"\[\s*(\w+)\s*\]", reply.lower()) if a in legal}
    return found.pop() if len(found) == 1 else None
