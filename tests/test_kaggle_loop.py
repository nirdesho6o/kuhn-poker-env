"""kaggle/grpo_kuhn.py: game logic with a scripted sampler, and a real forward/backward,
generate, save and resume on a tiny random Qwen3 with a char-level tokenizer (CPU)."""

import importlib.util
import json
import random
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("grpo_kuhn", ROOT / "kaggle" / "grpo_kuhn.py")
G = importlib.util.module_from_spec(spec)
import sys  # noqa: E402

sys.modules["grpo_kuhn"] = G
spec.loader.exec_module(G)

from kuhn_exploit import exploitability, strategies  # noqa: E402
from kuhn_exploit.core import DECISIONS  # noqa: E402


def render(msgs):
    return "\n".join(f"<{m['role']}>{m['content']}" for m in msgs) + "\n<assistant>"


def scripted(table, seed=0):
    rng = random.Random(seed)

    def gen(prompts):
        out = []
        for p in prompts:
            seat = int(re.findall(r"as Player (\d)", p)[0])
            card = re.findall(r"Your private card: ([JQK])", p)[0]
            last = p.rsplit("<user>", 1)[1]
            toks = re.findall(r"(You|Your opponent) (checked|bet 1 chip|called|folded)", last)
            m = {"checked": "check", "bet 1 chip": "bet", "called": "call", "folded": "fold"}
            hist = "-".join(m[v] for _, v in toks)
            legal = DECISIONS[hist][1]
            a = legal[1] if rng.random() < table[(seat, card, hist)] else legal[0]
            out.append((f"[{a}]", [1, 2, 3]))
        return out

    return gen


def test_measure_recovers_table():
    table, illegal = G.measure(scripted(strategies.king_only()), render, 16)
    assert illegal == 0 and exploitability(table) == pytest.approx(0.25)


def test_selfplay_pure_policy_has_no_signal_and_is_zero_sum():
    hands, rng = G.make_hands(1, 6, 8, "selfplay", [])
    while G.play_round(hands, scripted(strategies.king_only()), render, rng):
        pass
    assert all(h.done and h.rewards[0] == -h.rewards[1] for h in hands)
    adv, no_signal = G.advantages(hands)
    assert no_signal == 1.0 and all(a == 0 for a in adv.values())


def test_fp_policy_seat_alternates_and_mixed_pool_gives_signal():
    hands, rng = G.make_hands(1, 6, 8, "fp", [strategies.nash(1 / 3)])
    while G.play_round(hands, scripted(strategies.king_only()), render, rng):
        pass
    for h in hands:
        assert h.policy_seats == (h.index % 2,)
        assert all(s == h.index % 2 for s, _, _ in h.records)
    adv, no_signal = G.advantages(hands)
    assert no_signal < 1.0


def test_illegal_reply_ends_hand_with_minus_two():
    hands, rng = G.make_hands(2, 1, 2, "selfplay", [])
    while G.play_round(hands, lambda ps: [("no idea", [5]) for _ in ps], render, rng):
        pass
    for h in hands:
        assert h.illegal_by == 0 and h.rewards == {0: -2.0, 1: 0.0}


# ---------------- real model path on a tiny random Qwen3 (CPU) ----------------
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")


def tiny_model_and_tokenizer():
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    chars = [chr(i) for i in range(32, 127)] + ["\n"]
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, **{c: i + 3 for i, c in enumerate(chars)}}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    t.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>", pad_token="<pad>", unk_token="<unk>")
    tok.chat_template = (
        "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}"
    )
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                      eos_token_id=1, pad_token_id=0, bos_token_id=1, tie_word_embeddings=False)
    return Qwen3ForCausalLM(cfg), tok


def tiny_args(tmp_path, **kw):
    args = G.parse(["--condition", kw.pop("condition", "fp"), "--out", str(tmp_path), "--device", "cpu",
                    "--dtype", "fp32", "--no-amp", "--no-grad-ckpt", "--steps", str(kw.pop("steps", 2)),
                    "--groups-per-step", "2", "--games-per-group", "4", "--measure-samples", "2",
                    "--max-new-tokens", "8", "--measure-every", "1", "--save-every", "1", "--keep-every", "2",
                    "--lora-r", "4", "--gen-batch", "16", "--micro-batch", "4"] + kw.pop("extra", []))
    args.model_obj, args.tokenizer_obj = tiny_model_and_tokenizer()
    return args


def test_logprob_indexing_matches_unpadded_forward(tmp_path):
    args = tiny_args(tmp_path)
    model, tok = G.build(args)
    render_fn, generate, logprob_loss = G.make_fns(model, tok, args)
    prompts = ["<user>short\n<assistant>", "<user>a much longer prompt here\n<assistant>"]
    comps = [tok("[bet]", add_special_tokens=False)["input_ids"] + [1], tok("[c]", add_special_tokens=False)["input_ids"]]
    model.eval()
    batch_loss = logprob_loss([(prompts[0], comps[0], 1.0), (prompts[1], comps[1], 1.0)], 1.0)
    manual = 0.0
    for p, c in zip(prompts, comps):
        ids = tok(p, add_special_tokens=False)["input_ids"] + c
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([ids])).logits[0]
        lp = torch.log_softmax(lg.float(), -1)
        n = len(c)
        tok_lp = [lp[len(ids) - n - 1 + j, c[j]] for j in range(n)]
        manual += -float(sum(tok_lp) / n)
    assert float(batch_loss) == pytest.approx(manual, rel=1e-4, abs=1e-4)


def test_gradients_reach_lora_only(tmp_path):
    args = tiny_args(tmp_path)
    model, tok = G.build(args)
    _, _, logprob_loss = G.make_fns(model, tok, args)
    loss = logprob_loss([("<user>x\n<assistant>", [5, 6, 7], 1.0)], 1.0)
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
    assert grads and all("lora" in n for n in grads)
    assert any(g is not None and g.abs().sum() > 0 for g in grads.values())


def test_train_save_resume_fp(tmp_path):
    args = tiny_args(tmp_path, steps=2)
    state = G.train(args)
    assert state["step"] == 2
    assert (tmp_path / "adapter").exists() and (tmp_path / "checkpoint-2").exists()
    lines = [json.loads(l) for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [l["step"] for l in lines if l["kind"] == "measure"] == [0, 1, 2]
    assert len(state["pool"]) == 3  # base + two measures
    # resume to step 3
    args2 = tiny_args(tmp_path, steps=3, extra=["--resume"])
    state2 = G.train(args2)
    assert state2["step"] == 3 and len(state2["pool"]) == 4
    steps = [json.loads(l)["step"] for l in (tmp_path / "log.jsonl").read_text().splitlines()
             if json.loads(l)["kind"] == "step"]
    assert steps == [1, 2, 3]


def test_train_selfplay_runs(tmp_path):
    state = G.train(tiny_args(tmp_path, condition="selfplay", steps=1))
    assert state["step"] == 1 and state["pool"] == []


def test_trim_log_drops_unsaved_steps(tmp_path):
    log = tmp_path / "log.jsonl"
    rows = [{"kind": "measure", "step": 0}, {"kind": "step", "step": 1}, {"kind": "step", "step": 2},
            {"kind": "measure", "step": 2}, {"kind": "step", "step": 3}]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    G.trim_log(log, 2)
    assert [json.loads(l)["step"] for l in log.read_text().splitlines()] == [0, 1, 2, 2]


def test_time_budget_stop_saves_and_resumes(tmp_path):
    args = tiny_args(tmp_path, steps=3, extra=["--time-budget-hours", "0.0000001"])
    state = G.train(args)
    assert state["step"] == 1 and (tmp_path / "state.json").exists()
    state2 = G.train(tiny_args(tmp_path, steps=3, extra=["--resume"]))
    assert state2["step"] == 3


def test_report_runs_on_both_arms(tmp_path):
    runs = tmp_path / "runs"
    for cond in ("selfplay", "fp"):
        G.train(tiny_args(runs / f"{cond}-s7", condition=cond, steps=2))
    (runs / "smoke-fp").mkdir()  # must be ignored
    spec2 = importlib.util.spec_from_file_location("report", ROOT / "kaggle" / "report.py")
    R = importlib.util.module_from_spec(spec2)
    sys.modules["report"] = R
    spec2.loader.exec_module(R)
    pytest.importorskip("matplotlib")
    R.main([str(runs), "--out", str(tmp_path / "rep"), "--label", "TEST"])
    res = json.loads((tmp_path / "rep" / "results.json").read_text())
    assert set(res["final"]["7"]) == {"selfplay", "fp"} and len(res["fp_minus_selfplay"]["last"]) == 1
    assert (tmp_path / "rep" / "exploitability.png").stat().st_size > 10_000
    assert "TEST" in (tmp_path / "rep" / "results.md").read_text()
