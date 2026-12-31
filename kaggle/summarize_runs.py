"""Compare the self-play and fictitious-play runs of one or more seeds.

    python kaggle/summarize_runs.py runs/selfplay-s42 runs/fp-s42 [runs/selfplay-s1 runs/fp-s1 ...] --plot out.png

Reads each run's log.jsonl (written by grpo_kuhn.py) and prints, per measured step,
last-strategy and average-strategy exploitability, plus the mean no-signal-group share.
It tabulates; your PREREG.md decides which number is the result.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load(run):
    meas, steps = {}, {}
    for line in (Path(run) / "log.jsonl").read_text().splitlines():
        d = json.loads(line)
        (meas if d["kind"] == "measure" else steps)[d["step"]] = d
    state = json.loads((Path(run) / "state.json").read_text()) if (Path(run) / "state.json").exists() else {}
    cond = state.get("args", {}).get("condition") or ("fp" if "fp" in Path(run).name else "selfplay")
    return cond, meas, steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--plot", default=None)
    a = p.parse_args()
    by_cond = defaultdict(list)
    for r in a.runs:
        cond, meas, steps = load(r)
        by_cond[cond].append((r, meas, steps))
    for cond, runs in by_cond.items():
        print(f"\n### {cond} ({len(runs)} run(s))\n")
        all_steps = sorted({s for _, m, _ in runs for s in m})
        print("| step | " + " | ".join(f"{Path(r).name} last / avg" for r, _, _ in runs) + " |")
        print("| --- | " + " | ".join("---" for _ in runs) + " |")
        for s in all_steps:
            cells = []
            for _, m, _ in runs:
                d = m.get(s)
                cells.append(f"{d['exploitability']:.3f} / {d['average_exploitability']:.3f}" if d else "-")
            print(f"| {s} | " + " | ".join(cells) + " |")
        for r, _, st in runs:
            ns = [d["no_signal_groups"] for d in st.values()]
            il = [d["illegal_hands"] for d in st.values()]
            if ns:
                print(f"\n{Path(r).name}: mean no-signal groups {sum(ns)/len(ns):.2f}, last 10 steps "
                      f"{sum(ns[-10:])/len(ns[-10:]):.2f}; illegal hands first step {il[0]:.2f}, last {il[-1]:.2f}; "
                      f"{len(st)} steps, {sum(d['seconds'] for d in st.values())/3600:.2f} h of training")
    if a.plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        colors = {"selfplay": "tab:red", "fp": "tab:blue"}
        for cond, runs in by_cond.items():
            for r, m, _ in runs:
                xs = sorted(m)
                axes[0].plot(xs, [m[x]["exploitability"] for x in xs], color=colors.get(cond), alpha=0.7, label=Path(r).name)
                axes[1].plot(xs, [m[x]["average_exploitability"] for x in xs], color=colors.get(cond), alpha=0.7)
        for ax, title in zip(axes, ["Last strategy", "Average of measured strategies"]):
            ax.set_title(title); ax.set_xlabel("step"); ax.axhline(0, color="grey", lw=0.5)
        axes[0].set_ylabel("exploitability (chips/hand)")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=120)
        print(f"\nplot: {a.plot}")


if __name__ == "__main__":
    main()
