"""Figures and tables from the Kaggle runs (grpo_kuhn.py output), ready before any run exists.

    python kaggle/report.py runs/ --out report/
    python kaggle/report.py /tmp/kw2/runs --out /tmp/report --label "DRY RUN: tiny stand-in model, not results"

Reads every runs/selfplay-s<seed> and runs/fp-s<seed> folder (smoke-test folders are
ignored) and writes:
  exploitability.png  last-strategy and average-strategy exploitability per step; thin
                      lines per seed, thick line = mean over seeds, dashed = what a Nash
                      player measures at the same k (the measurement floor)
  mechanism.png       share of groups with no learning signal, and illegal hands, per step
                      (faint = each step, solid = 5-step rolling mean, one line per seed)
  results.md          tables: final step per seed and arm, FP minus self-play per seed,
                      per-step means, a parametric 95% interval for each final measure
  results.json        the same numbers, machine-readable
It reports numbers only. Which one is the result is set in your PREREG.md.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kuhn_exploit import strategies  # noqa: E402
from kuhn_exploit.core import INFOSETS, exploitability  # noqa: E402

ARMS = {"selfplay": ("Self-play", "#f47230"), "fp": ("Fictitious play", "#257de0")}  # validated slots 2 and 1
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load_runs(root: Path):
    runs = defaultdict(dict)  # arm -> seed -> run
    for d in sorted(root.iterdir()):
        m = re.fullmatch(r"(selfplay|fp)-s(\d+)", d.name)
        if not (d.is_dir() and m and (d / "log.jsonl").exists()):
            continue
        meas, steps = {}, {}
        for line in (d / "log.jsonl").read_text().splitlines():
            r = json.loads(line)
            (meas if r["kind"] == "measure" else steps)[r["step"]] = r
        state = json.loads((d / "state.json").read_text()) if (d / "state.json").exists() else {}
        runs[m.group(1)][int(m.group(2))] = {"dir": d, "measures": meas, "steps": steps, "args": state.get("args", {})}
    return runs


def table_from_json(d):
    return {(int(a), b, c): v for k, v in d.items() for a, b, c in [k.split("|")]}


def parametric_ci(strategy: dict, k: int, reps: int = 400, seed: int = 0):
    """95% interval of the measured exploitability if each infoset's probability were
    re-measured from k replies (binomial resampling of the measured table)."""
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        t = {key: sum(rng.random() < p for _ in range(k)) / k for key, p in strategy.items()}
        vals.append(exploitability(t))
    vals.sort()
    return vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]


def nash_floor(k: int, reps: int = 400, seed: int = 1) -> float:
    rng = random.Random(seed)
    nash = strategies.nash(1 / 3)
    tot = 0.0
    for _ in range(reps):
        tot += exploitability({key: sum(rng.random() < nash[key] for _ in range(k)) / k for key in INFOSETS})
    return tot / reps


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def fmt(x):
    return "-" if x is None or x != x else f"{x:.3f}"


def figures(runs, out: Path, label: str | None, floor: float, k: int):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, title in zip(axes, ["exploitability", "average_exploitability"],
                              ["Last measured strategy", "Average of all measured strategies"]):
        for arm, (name, color) in ARMS.items():
            seeds = runs.get(arm, {})
            all_steps = sorted({s for r in seeds.values() for s in r["measures"]})
            for r in seeds.values():
                xs = sorted(r["measures"])
                ax.plot(xs, [r["measures"][x][key] for x in xs], color=color, lw=1, alpha=0.35)
            if seeds:
                ys = [mean([r["measures"][s][key] for r in seeds.values() if s in r["measures"]]) for s in all_steps]
                ax.plot(all_steps, ys, color=color, lw=2.2, label=f"{name} (mean of {len(seeds)} seed{'s' * (len(seeds) > 1)})")
        ax.axhline(floor, color=TEXT2, lw=1, ls="--")
        ax.text(ax.get_xlim()[1], floor, f" Nash measured at k={k}", color=TEXT2, va="bottom", ha="right", fontsize=8)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("training step")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("exploitability (chips per hand)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    if label:
        fig.suptitle(label, color="#ec4647", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "exploitability.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    for ax, key, title in zip(axes, ["no_signal_groups", "illegal_hands"],
                              ["Groups with no learning signal (share)", "Hands ended by an illegal reply (share)"]):
        for arm, (name, color) in ARMS.items():
            for i, r in enumerate(runs.get(arm, {}).values()):
                xs = sorted(r["steps"])
                ys = [r["steps"][x][key] for x in xs]
                roll = [mean(ys[max(0, j - 4) : j + 1]) for j in range(len(ys))]  # 5-step rolling mean
                ax.plot(xs, ys, color=color, lw=0.8, alpha=0.25)
                ax.plot(xs, roll, color=color, lw=1.8, alpha=0.9, label=name if i == 0 else None)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("training step")
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].legend(frameon=False, fontsize=9)
    if label:
        fig.suptitle(label, color="#ec4647", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "mechanism.png", dpi=150)
    plt.close(fig)


def tables(runs, out: Path, label: str | None, floor: float, k: int):
    res = {"label": label, "measure_samples": k, "nash_floor": floor, "arms": {}}
    lines = []
    if label:
        lines += [f"> **{label}**", ""]
    any_run = next((r for arm in runs.values() for r in arm.values()), None)
    a = any_run["args"] if any_run else {}
    lines += ["# Results tables", "",
              f"Model `{a.get('model')}`, {a.get('steps')} steps, {a.get('groups_per_step')} deals x "
              f"{a.get('games_per_group')} hands per step, replies up to {a.get('max_new_tokens')} tokens, "
              f"lr {a.get('lr')}, LoRA r{a.get('lora_r')}. Strategy measured every {a.get('measure_every')} steps "
              f"from k={k} replies per information set. A Nash player measures {floor:.3f} at this k (the floor).", ""]
    seeds = sorted(set(runs.get("selfplay", {})) | set(runs.get("fp", {})))
    lines += ["## Final measured step, per seed", "",
              "| seed | arm | step | last | last 95% interval | average | no-signal groups, last 10 steps | illegal hands, last step |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    final = defaultdict(dict)
    for s in seeds:
        for arm in ("selfplay", "fp"):
            r = runs.get(arm, {}).get(s)
            if not r or not r["measures"]:
                continue
            step = max(r["measures"])
            m = r["measures"][step]
            lo, hi = parametric_ci(table_from_json(m["strategy"]), k)
            st = [r["steps"][x] for x in sorted(r["steps"])]
            ns = mean([d["no_signal_groups"] for d in st[-10:]])
            il = st[-1]["illegal_hands"] if st else float("nan")
            final[s][arm] = {"step": step, "last": m["exploitability"], "last_ci95": [lo, hi],
                             "average": m["average_exploitability"], "no_signal_last10": ns, "illegal_last": il}
            lines.append(f"| {s} | {ARMS[arm][0]} | {step} | {fmt(m['exploitability'])} | {fmt(lo)} to {fmt(hi)} | "
                         f"{fmt(m['average_exploitability'])} | {fmt(ns)} | {fmt(il)} |")
    lines += ["", "## Fictitious play minus self-play, per seed (negative = fictitious play less exploitable)", "",
              "| seed | last | average |", "| --- | --- | --- |"]
    diffs = {"last": [], "average": []}
    for s in seeds:
        f, p = final[s].get("fp"), final[s].get("selfplay")
        if f and p:
            dl, da = f["last"] - p["last"], f["average"] - p["average"]
            diffs["last"].append(dl)
            diffs["average"].append(da)
            lines.append(f"| {s} | {dl:+.3f} | {da:+.3f} |")
    if diffs["last"]:
        lines.append(f"| mean | {mean(diffs['last']):+.3f} | {mean(diffs['average']):+.3f} |")
    lines += ["", "## Mean over seeds at each measured step", "",
              "| step | self-play last | self-play average | FP last | FP average |", "| --- | --- | --- | --- | --- |"]
    all_steps = sorted({x for arm in runs.values() for r in arm.values() for x in r["measures"]})
    for x in all_steps:
        cells = []
        for arm in ("selfplay", "fp"):
            for key in ("exploitability", "average_exploitability"):
                vals = [r["measures"][x][key] for r in runs.get(arm, {}).values() if x in r["measures"]]
                cells.append(fmt(mean(vals)) if vals else "-")
        lines.append(f"| {x} | " + " | ".join(cells) + " |")
    lines += ["", "Intervals are binomial re-measurement of the final table at the same k; they cover "
              "measurement noise only, not seed-to-seed variation. Which number is the result, and what "
              "gap counts, is set in PREREG.md."]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    res["final"] = {str(s): v for s, v in final.items()}
    res["fp_minus_selfplay"] = diffs
    (out / "results.json").write_text(json.dumps(res, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default=None, help="banner on every figure and table, e.g. for dry runs")
    args = ap.parse_args(argv)
    runs = load_runs(Path(args.runs_dir))
    if not runs:
        sys.exit(f"no selfplay-s*/fp-s* runs with a log.jsonl in {args.runs_dir}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    k = next(iter(next(iter(runs.values())).values()))["args"].get("measure_samples", 64)
    floor = nash_floor(k)
    tables(runs, out, args.label, floor, k)
    figures(runs, out, args.label, floor, k)
    print(f"wrote {out}/exploitability.png, mechanism.png, results.md, results.json")


if __name__ == "__main__":
    main()
