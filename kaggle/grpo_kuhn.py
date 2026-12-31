"""Small-scale GRPO on Kuhn poker for one free GPU (Kaggle T4, 16 GB), two conditions:

  --condition selfplay : one policy plays both seats (TRL's plain self-play)
  --condition fp       : the policy plays one seat (alternating) against a fictitious-play
                         opponent: each hand draws one of the policy's own measured strategies
                         so far (base model first) and plays it for the whole hand

Same code, same hyperparameters, same seeds for both conditions, so the comparison is
apples to apples at this scale. Modeled on TRL's examples/async_grpo_self_play (Dec 2026):
per-group shared deal, per-seat standardized advantages, -2 for an illegal move, exact
exploitability over the 12 information sets. Differences, all for a 16 GB T4: a smaller
model, short replies (--max-new-tokens), plain HF generate instead of vLLM, one on-policy
gradient step per batch, fp16.

Every --measure-every steps the policy's strategy is measured (k replies per information
set) -> exploitability of the last strategy and of the average of all measured so far, and,
for fp, the new strategy joins the opponent pool. Every --save-every steps everything needed
to resume is written to --out (LoRA adapter, optimizer, RNG states, pool, logs); rerun with
--resume after a session cut-off.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from kuhn_exploit.core import (  # noqa: E402
    DECISIONS, INFOSETS, average_strategy, exploitability, is_terminal, next_history, payoff0,
    per_seat_exploitability,
)
from kuhn_fp.prompts import parse_action, system_prompt, turn_prompt  # noqa: E402

CARDS = ("J", "Q", "K")
ILLEGAL_REWARD = -2.0


# ----------------------------------------------------------------------------- game logic
@dataclass
class Hand:
    group: int
    index: int
    cards: tuple[str, str]
    policy_seats: tuple[int, ...]  # seats the policy plays (both in self-play)
    opponent: dict | None = None  # fp: the drawn strategy table for the other seat
    history: str = ""
    msgs: dict = field(default_factory=lambda: {0: None, 1: None})  # chat so far per seat
    records: list = field(default_factory=list)  # (seat, prompt_text, completion_ids)
    rewards: dict = field(default_factory=lambda: {0: 0.0, 1: 0.0})
    illegal_by: int | None = None
    done: bool = False


def to_act(h: Hand) -> int:
    return DECISIONS[h.history][0]


def finish(h: Hand) -> None:
    if h.illegal_by is not None:
        h.rewards = {s: (ILLEGAL_REWARD if s == h.illegal_by else 0.0) for s in (0, 1)}
    else:
        net0 = payoff0(h.history, h.cards)
        h.rewards = {0: net0, 1: -net0}
    h.done = True


def make_hands(step_seed: int, n_groups: int, games_per_group: int, condition: str, pool: list[dict]):
    rng = random.Random(step_seed)
    hands = []
    for g in range(n_groups):
        cards = tuple(rng.sample(CARDS, 2))
        for i in range(games_per_group):
            if condition == "selfplay":
                hands.append(Hand(g, i, cards, (0, 1)))
            else:
                seat = i % 2
                hands.append(Hand(g, i, cards, (seat,), opponent=rng.choice(pool)))
    return hands, rng


def play_round(hands, generate, render, rng):
    """Advance every unfinished hand by one decision. Policy decisions are batched into one
    `generate` call; scripted opponent decisions are sampled. Returns True if any hand moved."""
    pending = []  # (hand, seat, messages)
    for h in hands:
        if h.done:
            continue
        seat = to_act(h)
        if seat not in h.policy_seats:  # scripted fictitious-play opponent
            passive, aggressive = DECISIONS[h.history][1]
            p = h.opponent[(seat, h.cards[seat], h.history)]
            h.history = next_history(h.history, aggressive if rng.random() < p else passive)
            if is_terminal(h.history):
                finish(h)
            continue
        if h.msgs[seat] is None:
            h.msgs[seat] = [{"role": "system", "content": system_prompt(seat, h.cards[seat])}]
        h.msgs[seat].append({"role": "user", "content": turn_prompt(seat, h.history)})
        pending.append((h, seat))
    if pending:
        prompts = [render(h.msgs[seat]) for h, seat in pending]
        outs = generate(prompts)
        for (h, seat), prompt, (text, ids) in zip(pending, prompts, outs):
            h.records.append((seat, prompt, ids))
            h.msgs[seat].append({"role": "assistant", "content": text})
            action = parse_action(text, DECISIONS[h.history][1])
            if action is None:
                h.illegal_by = seat
                finish(h)
                continue
            h.history = next_history(h.history, action)
            if is_terminal(h.history):
                finish(h)
    return any(not h.done for h in hands)


def advantages(hands):
    """Per group and seat, standardize the policy seat's rewards (TRL's compute_advantages).
    A seat with no decision in a hand gets no row. Returns ({(hand_id, seat): adv}, no_signal_frac)."""
    from collections import defaultdict

    buckets = defaultdict(list)
    for k, h in enumerate(hands):
        for seat in h.policy_seats:
            if any(s == seat for s, _, _ in h.records):
                buckets[(h.group, seat)].append((k, h.rewards[seat]))
    adv, groups_flat = {}, defaultdict(lambda: True)
    for (g, seat), rows in buckets.items():
        rs = [r for _, r in rows]
        mean = sum(rs) / len(rs)
        std = math.sqrt(sum((r - mean) ** 2 for r in rs) / len(rs))
        groups_flat[g] = groups_flat[g] and std == 0
        for k, r in rows:
            adv[(k, seat)] = (r - mean) / (std + 1e-8)
    no_signal = sum(groups_flat.values()) / max(len(groups_flat), 1)
    return adv, no_signal


def measure_messages(seat, card, history):
    msgs = [{"role": "system", "content": system_prompt(seat, card)}]
    if history == "check-bet":
        msgs += [{"role": "user", "content": turn_prompt(0, "")}, {"role": "assistant", "content": "[check]"}]
    msgs.append({"role": "user", "content": turn_prompt(seat, history)})
    return msgs


def measure(generate, render, k: int):
    """k replies per information set -> (strategy table, illegal rate)."""
    prompts, keys = [], []
    for key in INFOSETS:
        prompts += [render(measure_messages(*key))] * k
        keys += [key] * k
    outs = generate(prompts)
    counts = {key: [0, 0] for key in INFOSETS}  # [aggressive, legal]
    illegal = 0
    for key, (text, _) in zip(keys, outs):
        legal = DECISIONS[key[2]][1]
        a = parse_action(text, legal)
        if a is None:
            illegal += 1
            continue
        counts[key][1] += 1
        counts[key][0] += a == legal[1]
    table = {key: (c[0] / c[1] if c[1] else 0.5) for key, c in counts.items()}
    return table, illegal / len(outs)


# ----------------------------------------------------------------------------- model side
def build(args):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    tok = args.tokenizer_obj or AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = args.model_obj or AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model.to(args.device)
    adapter = Path(args.out) / "adapter"
    if args.resume and adapter.exists():
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
    else:
        cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, target_modules="all-linear", lora_dropout=0.0)
        model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():  # adapters in fp32 for stable fp16 training
        if p.requires_grad:
            p.data = p.data.float()
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return model, tok


def make_fns(model, tok, args):
    import torch

    def render(msgs):
        kw = {"enable_thinking": False} if args.no_thinking else {}
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    eos_ids = {tok.eos_token_id} | set(args.extra_stop_ids)

    @torch.no_grad()
    def generate(prompts):
        model.eval()
        out = []
        for i in range(0, len(prompts), args.gen_batch):
            chunk = prompts[i : i + args.gen_batch]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(args.device)
            gen = model.generate(
                **enc, do_sample=True, temperature=args.temperature, top_p=1.0, top_k=0,
                max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id, use_cache=True,
            )
            for row in gen[:, enc["input_ids"].shape[1] :].tolist():
                ids = []
                for t in row:
                    ids.append(t)
                    if t in eos_ids:
                        break
                ids = [t for t in ids if t != tok.pad_token_id or t in eos_ids]
                out.append((tok.decode(ids, skip_special_tokens=True), ids))
        return out

    def logprob_loss(batch, scale):
        """batch: list of (prompt_text, completion_ids, advantage). Returns loss (already
        divided by `scale`) after backward."""
        model.train()
        ids_list, comp_lens = [], []
        for prompt, comp, _ in batch:
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            ids_list.append(p_ids + comp)
            comp_lens.append(len(comp))
        T = max(len(x) for x in ids_list)
        pad = tok.pad_token_id
        input_ids = torch.tensor([[pad] * (T - len(x)) + x for x in ids_list], device=args.device)
        attn = torch.tensor([[0] * (T - len(x)) + [1] * len(x) for x in ids_list], device=args.device)
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        keep = max(comp_lens) + 1
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
            logits = model(input_ids=input_ids, attention_mask=attn, position_ids=pos, logits_to_keep=keep).logits
        logp = torch.log_softmax(logits.float(), dim=-1)  # [B, keep, V]
        total = 0.0
        losses = []
        for b, (c, (_, comp, adv)) in enumerate(zip(comp_lens, batch)):
            # logits at kept position j predict the token at absolute T-keep+j+1
            start = keep - 1 - c
            tgt = torch.tensor(comp, device=args.device)
            lp = logp[b, start : start + c].gather(-1, tgt[:, None]).squeeze(-1)
            losses.append(-adv * lp.mean())
        loss = torch.stack(losses).sum() / scale
        return loss

    return render, generate, logprob_loss


# ----------------------------------------------------------------------------- training
def save_state(model, opt, scaler, state, out: Path):
    import torch

    tmp = out / "adapter.tmp"
    model.save_pretrained(str(tmp))
    if (out / "adapter").exists():
        import shutil

        shutil.rmtree(out / "adapter")
    tmp.rename(out / "adapter")
    torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict() if scaler else None,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
               out / "trainer_state.pt.tmp")
    os.replace(out / "trainer_state.pt.tmp", out / "trainer_state.pt")
    (out / "state.json.tmp").write_text(json.dumps(state))
    os.replace(out / "state.json.tmp", out / "state.json")
    snap = out / f"checkpoint-{state['step']}"
    if state["step"] % state["keep_every"] == 0 and not snap.exists():
        model.save_pretrained(str(snap))


def trim_log(path: Path, step: int) -> None:
    """After a cut-off, drop log lines for steps past the last save: they will be run again."""
    if not path.exists():
        return
    keep = [l for l in path.read_text().splitlines() if l.strip() and json.loads(l)["step"] <= step]
    path.write_text("".join(l + "\n" for l in keep))


def table_to_json(t):
    return {"|".join(map(str, k)): v for k, v in t.items()}


def table_from_json(d):
    return {(int(a), b, c): v for k, v in d.items() for a, b, c in [k.split("|")]}


def train(args):
    import torch

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tok = build(args)
    render, generate, logprob_loss = make_fns(model, tok, args)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda") if args.amp else None
    state = {"step": 0, "pool": [], "measures": [], "keep_every": args.keep_every, "args": vars_for_json(args)}
    if args.resume and (out / "state.json").exists():
        state = json.loads((out / "state.json").read_text())
        ts = torch.load(out / "trainer_state.pt", weights_only=False)
        opt.load_state_dict(ts["opt"])
        if scaler and ts["scaler"]:
            scaler.load_state_dict(ts["scaler"])
        torch.set_rng_state(ts["torch_rng"])
        if ts["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ts["cuda_rng"])
        print(f"resumed at step {state['step']}", flush=True)
        trim_log(out / "log.jsonl", state["step"])
    log = open(out / "log.jsonl", "a")

    def do_measure(step):
        t0 = time.time()
        table, illegal = measure(generate, render, args.measure_samples)
        tables = [table_from_json(m["strategy"]) for m in state["measures"]] + [table]
        line = {"step": step, "exploitability": exploitability(table),
                "average_exploitability": exploitability(average_strategy(tables)),
                **per_seat_exploitability(table), "illegal_rate": illegal,
                "strategy": table_to_json(table), "seconds": round(time.time() - t0, 1)}
        state["measures"].append(line)
        if args.condition == "fp":
            state["pool"].append(table_to_json(table))
        log.write(json.dumps({"kind": "measure", **line}) + "\n")
        log.flush()
        print(f"[measure step {step}] expl={line['exploitability']:.3f} avg={line['average_exploitability']:.3f} "
              f"illegal={illegal:.2f} ({line['seconds']}s)", flush=True)

    if state["step"] == 0 and not state["measures"]:
        do_measure(0)  # the base model: first pool entry and the baseline row
    start = time.time()
    while state["step"] < args.steps:
        step = state["step"] + 1
        t0 = time.time()
        pool = [table_from_json(t) for t in state["pool"]]
        hands, rng = make_hands(args.seed * 1_000_003 + step, args.groups_per_step,
                                args.games_per_group, args.condition, pool)
        while play_round(hands, generate, render, rng):
            pass
        adv, no_signal = advantages(hands)
        rows = []
        for k, h in enumerate(hands):
            for seat, prompt, comp in h.records:
                if (k, seat) in adv and comp:
                    rows.append((prompt, comp, adv[(k, seat)]))
        opt.zero_grad(set_to_none=True)
        n = max(len(rows), 1)
        loss_sum = 0.0
        for i in range(0, len(rows), args.micro_batch):
            loss = logprob_loss(rows[i : i + args.micro_batch], n)
            (scaler.scale(loss) if scaler else loss).backward()
            loss_sum += float(loss.detach())
        if scaler:
            scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm))
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        pol = [(h, s) for h in hands for s in h.policy_seats]
        samples = [m["content"] for h in hands[:4] for s in h.policy_seats if h.msgs[s]
                   for m in h.msgs[s] if m["role"] == "assistant"][:2]  # for hand checks
        metrics = {
            "kind": "step", "step": step, "loss": loss_sum, "grad_norm": gnorm, "rows": len(rows),
            "no_signal_groups": no_signal,
            "illegal_hands": sum(h.illegal_by is not None for h in hands) / len(hands),
            "policy_reward": sum(h.rewards[s] for h, s in pol) / len(pol),
            "bets_and_calls_per_hand": sum(
                sum(a in ("bet", "call") for a in h.history.split("-")) for h in hands) / len(hands),
            "seconds": round(time.time() - t0, 1),
            "sample_replies": samples,
        }
        log.write(json.dumps(metrics) + "\n")
        log.flush()
        state["step"] = step
        el = time.time() - start
        print(f"step {step}/{args.steps} loss={loss_sum:.3f} reward={metrics['policy_reward']:.2f} "
              f"illegal={metrics['illegal_hands']:.2f} no_signal={no_signal:.2f} {metrics['seconds']}s"
              + (f" | sample: {samples[0][:120]!r}" if samples else ""), flush=True)
        if step % args.measure_every == 0:
            do_measure(step)
        if step % args.save_every == 0 or step == args.steps:
            save_state(model, opt, scaler, state, out)
        if args.time_budget_hours and el / 3600 > args.time_budget_hours:
            save_state(model, opt, scaler, state, out)
            print("time budget reached; saved. Rerun with --resume to continue.", flush=True)
            break
    log.close()
    return state


def vars_for_json(args):
    return {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, list, type(None)))}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", choices=["selfplay", "fp"], required=True)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--groups-per-step", type=int, default=16)
    p.add_argument("--games-per-group", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--measure-every", type=int, default=5)
    p.add_argument("--measure-samples", type=int, default=64)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--keep-every", type=int, default=10, help="also keep a frozen adapter copy every N steps")
    p.add_argument("--gen-batch", type=int, default=64)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    p.add_argument("--thinking", dest="no_thinking", action="store_false", help="allow Qwen3 thinking (default off)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--time-budget-hours", type=float, default=0.0, help="save and stop after this long")
    p.add_argument("--extra-stop-ids", type=int, nargs="*", default=[])
    args = p.parse_args(argv)
    args.model_obj = None
    args.tokenizer_obj = None
    return args


if __name__ == "__main__":
    train(parse())
