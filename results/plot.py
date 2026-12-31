import csv, json, sys, matplotlib
from pathlib import Path
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=sys.argv[1]; out=sys.argv[2]
def load(f): return [json.loads(l) for l in open(f"{d}/{f}.jsonl") if '"measure"' in l]
# The first (counted) seed 42 run: scores printed in its notebook, 3 decimals.
first=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(open(Path(d).parent/"seed42_first_run.csv"))]
fig,ax=plt.subplots(2,3,figsize=(12,6),sharex=True,sharey="row")
for j,s in enumerate(["42","1","2"]):
  for c,lab,col in [("sp","Self-play","#c0504d"),("fp","Fictitious play","#4f81bd")]:
    M=load(f"{c}-s{s}"); st=[m["step"] for m in M]
    kw=dict(color=col,label=lab)
    if s=="42":
      p={"sp":"selfplay","fp":"fp"}[c]
      for i,k in enumerate(["last","avg"]): ax[i,j].plot([r["step"] for r in first],[r[f"{p}_{k}"] for r in first],color=col,label=lab)
      kw=dict(color=col,label=lab+", second run",ls="--",lw=1.2,alpha=.7)
    ax[0,j].plot(st,[m["exploitability"] for m in M],**kw)
    ax[1,j].plot(st,[m["average_exploitability"] for m in M],**kw)
  ax[0,j].set_title(f"seed {s}"+(" (solid: counted run)" if s=="42" else ""))
  ax[1,j].set_xlabel("step")
ax[0,0].set_ylabel("last-checkpoint exploitability"); ax[1,0].set_ylabel("average-strategy exploitability")
for a in ax.flat: a.axhline(1/3,ls=":",color="gray",lw=1)
ax[0,0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{out}/exploitability_all_runs.png",dpi=130)
keys=["0|J|","0|Q|","0|K|","1|J|check","1|Q|check","1|K|check","1|J|bet","1|Q|bet","1|K|bet","0|J|check-bet","0|Q|check-bet","0|K|check-bet"]
lab=["s0 J bet","s0 Q bet","s0 K bet","s1 J bet after check","s1 Q bet after check","s1 K bet after check","s1 J call","s1 Q call","s1 K call","s0 J call","s0 Q call","s0 K call"]
fig,ax=plt.subplots(1,2,figsize=(11,5),sharey=True)
for a,f,t in [(ax[0],"fp-s42","FP seed 42 (second run)"),(ax[1],"fp-s2","FP seed 2")]:
  M=load(f); im=a.imshow([[m["strategy"][k] for m in M] for k in keys],aspect="auto",cmap="viridis",vmin=0,vmax=1)
  a.set_xticks(range(len(M))); a.set_xticklabels([m["step"] for m in M],fontsize=7); a.set_title(t,fontsize=9); a.set_xlabel("step")
ax[0].set_yticks(range(12)); ax[0].set_yticklabels(lab,fontsize=8)
fig.colorbar(im,ax=ax,label="P(bet or call)"); fig.savefig(f"{out}/fp_strategy_s42_vs_s2.png",dpi=130,bbox_inches="tight")
