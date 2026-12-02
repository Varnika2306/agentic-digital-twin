"""Step 8/9: report figures from cached results."""
import numpy as np, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root, one level up from this file

# Fig 1: RUL prediction + uncertainty on held-out Bearing1_4
d = dict(np.load(f"{ROOT}/results/predictions_physics.npz"))
b = "Bearing1_4"
true, mean, sd = d[f"{b}__true"], d[f"{b}__mean"], d[f"{b}__std"]
x = np.arange(len(true))
plt.figure(figsize=(7,4))
plt.plot(x, true, "k-", lw=2, label="True RUL fraction")
plt.plot(x, mean, "b-", label="Twin prediction (ensemble mean)")
plt.fill_between(x, mean-2*sd, mean+2*sd, color="b", alpha=0.2, label="Uncertainty (±2 std)")
plt.xlabel("Time (snapshot index)"); plt.ylabel("RUL (fraction of life remaining)")
plt.title(f"Physics-informed twin on unseen {b}")
plt.legend(); plt.tight_layout(); plt.savefig(f"{ROOT}/results/fig1_rul_prediction.png", dpi=130); plt.close()

# Fig 2: twin ablation
ms = {m: json.load(open(f"{ROOT}/results/metrics_{m}.json")) for m in ["data","physics","hybrid"]}
plt.figure(figsize=(5.5,4))
names = ["Data-driven", "Physics-informed", "Hybrid"]
vals = [ms[m]["rmse_mean"] for m in ["data","physics","hybrid"]]
bars = plt.bar(names, vals, color=["#888","#2b6cb0","#38a169"])
for r,v in zip(bars, vals): plt.text(r.get_x()+r.get_width()/2, v, f"{v:.3f}", ha="center", va="bottom")
plt.ylabel("RUL RMSE (fraction of life)")
plt.title("Twin ablation, mean over 3 held-out bearings")
plt.tight_layout(); plt.savefig(f"{ROOT}/results/fig2_twin_ablation.png", dpi=130); plt.close()

# Fig 3: policy comparison
pr = json.load(open(f"{ROOT}/results/policy_results.json"))["physics_twin"]
order = [("run_to_failure","Run-to-failure"),("fixed_interval","Fixed interval"),
         ("threshold","RUL threshold"),("twin_scheduler","Twin scheduler")]
costs = [pr[k]["cost"]["mean"] for k,_ in order]
errs = [pr[k]["cost"]["std"] for k,_ in order]
fails = [pr[k]["failures"]["mean"] for k,_ in order]
fig, ax = plt.subplots(1,2, figsize=(10,4))
ax[0].bar([n for _,n in order], costs, yerr=errs, capsize=4, color=["#c53030","#d69e2e","#2b6cb0","#38a169"])
ax[0].set_ylabel("Total cost per episode"); ax[0].set_title("Policy cost (lower is better)")
ax[0].tick_params(axis="x", rotation=20)
ax[1].bar([n for _,n in order], fails, color=["#c53030","#d69e2e","#2b6cb0","#38a169"])
ax[1].set_ylabel("Unplanned failures per episode"); ax[1].set_title("Reliability (lower is better)")
ax[1].tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig(f"{ROOT}/results/fig3_policy_comparison.png", dpi=130); plt.close()

# Fig 4: twin swap
sw = json.load(open(f"{ROOT}/results/policy_results.json"))
labels = ["RUL threshold","Twin scheduler"]
phys = [sw["physics_twin"]["threshold"]["cost"]["mean"], sw["physics_twin"]["twin_scheduler"]["cost"]["mean"]]
dat = [sw["data_twin"]["threshold"]["cost"]["mean"], sw["data_twin"]["twin_scheduler"]["cost"]["mean"]]
xx = np.arange(2); w=0.35
plt.figure(figsize=(6,4))
plt.bar(xx-w/2, phys, w, label="Physics-informed twin", color="#2b6cb0")
plt.bar(xx+w/2, dat, w, label="Data-driven twin", color="#888")
plt.xticks(xx, labels); plt.ylabel("Total cost per episode")
plt.title("Better twin, better decisions (same policies)")
plt.legend(); plt.tight_layout(); plt.savefig(f"{ROOT}/results/fig4_twin_swap.png", dpi=130); plt.close()
print("figures saved")
