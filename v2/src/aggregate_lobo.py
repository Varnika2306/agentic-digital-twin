"""Aggregate LOBO CV: mean+-std per twin, Wilcoxon paired tests, figure, OOF predictions for sim."""
import numpy as np, json, os, glob
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.expanduser("~/aiml-project-v2")

folds = {}
for f in sorted(glob.glob(f"{ROOT}/results/lobo/Bearing*.json")):
    b = os.path.basename(f)[:-5]
    folds[b] = json.load(open(f))
bearings = list(folds)
modes = ["data","physics","hybrid"]
table = {m: [folds[b][m]["rmse"] for b in bearings] for m in modes}
summary = {}
for m in modes:
    a = np.array(table[m])
    summary[m] = {"mean": round(float(a.mean()),4), "std": round(float(a.std()),4),
                  "median": round(float(np.median(a)),4)}
tests = {}
for a, b in [("data","physics"),("data","hybrid"),("physics","hybrid")]:
    w = stats.wilcoxon(table[a], table[b])
    wins = int((np.array(table[b]) < np.array(table[a])).sum())
    tests[f"{a}_vs_{b}"] = {"p": round(float(w.pvalue),4), f"{b}_wins_folds": wins, "of": len(bearings)}
out = {"n_folds": len(bearings), "window": 20, "seeds_per_fold": 3, "epochs": 30,
       "per_fold": {b: {m: folds[b][m]["rmse"] for m in modes} for b in bearings},
       "summary": summary, "wilcoxon": tests}
json.dump(out, open(f"{ROOT}/results/cv_results.json","w"), indent=1)
print(json.dumps({"summary": summary, "wilcoxon": tests}, indent=1))

# Figure: per-fold grouped bars + summary
x = np.arange(len(bearings)); w=0.27
plt.figure(figsize=(11,4.5))
for i,(m,label,c) in enumerate([("data","Data-driven","#888"),("physics","Physics-informed","#2b6cb0"),("hybrid","Hybrid","#38a169")]):
    plt.bar(x+(i-1)*w, table[m], w, label=f"{label} ({summary[m]['mean']:.3f}±{summary[m]['std']:.3f})", color=c)
plt.xticks(x, [b.replace("Bearing","") for b in bearings], rotation=45, fontsize=8)
plt.ylabel("RUL RMSE (fraction of life)")
plt.title("Leave-one-bearing-out CV, 17 folds x 3 seeds (uniform 100s sampling)")
plt.legend(); plt.tight_layout(); plt.savefig(f"{ROOT}/results/fig5_lobo_cv.png", dpi=130); plt.close()

# OOF prediction files per mode for the simulator (same format as v1 predictions_*.npz)
for m in modes:
    store = {}
    for b in bearings:
        p = dict(np.load(f"{ROOT}/results/lobo/pred_{b}.npz"))
        store[f"{b}__true"] = p["true"]; store[f"{b}__mean"] = p[f"{m}__mean"]; store[f"{b}__std"] = p[f"{m}__std"]
    np.savez_compressed(f"{ROOT}/results/predictions_oof_{m}.npz", **store)
print("OOF predictions saved for", modes)
