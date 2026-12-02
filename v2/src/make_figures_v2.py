import json, numpy as np, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.expanduser("~/aiml-project-v2")
rows = [json.loads(l) for l in open(f"{ROOT}/results/sweeps.jsonl")]
pols = [("run_to_failure","Run-to-failure","#c53030","o"),("fixed_interval","Fixed interval","#d69e2e","s"),
        ("threshold","RUL threshold","#2b6cb0","^"),("twin_scheduler","Twin scheduler","#38a169","d")]
fig, axes = plt.subplots(1, 3, figsize=(14,4.2), sharey=False)
for ax, lv in zip(axes, (0.2,0.35,0.5)):
    sel = [r for r in rows if r["config"]["life_var"]==lv]
    sel.sort(key=lambda r: (r["config"]["cost_fail"], r["config"]["crews"]))
    x = np.arange(len(sel))
    for k,label,c,mk in pols:
        ax.plot(x, [r[k]["cost_mean"] for r in sel], marker=mk, ms=4, label=label, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(r['config']['cost_fail'])}/{r['config']['crews']}" for r in sel], rotation=45, fontsize=7)
    ax.set_title(f"lifetime variability ±{int(lv*100)}%")
    ax.set_xlabel("failure cost / crews"); ax.set_yscale("log")
axes[0].set_ylabel("Total cost per episode (log)")
axes[-1].legend(fontsize=8, loc="lower right")
plt.suptitle("Policy sweeps with out-of-fold twins (40 episodes per cell, policies tuned per cell)")
plt.tight_layout(); plt.savefig(f"{ROOT}/results/fig6_sweeps.png", dpi=130); plt.close()

sw = json.load(open(f"{ROOT}/results/twin_swap_oof.json"))
fig, ax = plt.subplots(figsize=(6.5,4))
labels = ["threshold","twin_scheduler"]
xs = np.arange(2); w=0.25
for i,(m,c) in enumerate([("data","#888"),("physics","#2b6cb0"),("hybrid","#38a169")]):
    ax.bar(xs+(i-1)*w, [sw[m][p]["cost_mean"] for p in labels], w, label=f"{m} twin", color=c)
ax.set_xticks(xs); ax.set_xticklabels(labels)
ax.set_ylabel("Total cost per episode"); ax.set_title("Twin-swap with out-of-fold predictions (same tuned policies)")
ax.legend(); plt.tight_layout(); plt.savefig(f"{ROOT}/results/fig7_twin_swap_oof.png", dpi=130); plt.close()
print("fig6, fig7 saved")
