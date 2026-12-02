"""#5: simulator sweeps over life variability, failure cost, crew count.
Each policy tuned per config on tuning episodes, evaluated on fresh episodes."""
import numpy as np, json, os, sys
sys.path.insert(0, os.path.expanduser("~/aiml-project-v2"))
from sim.factory_v2 import FactoryEnv
from sim.policies import run_to_failure, FixedInterval, Threshold, TwinScheduler

def evaluate(policy, cfg, episodes, seed0, pred="physics"):
    costs, fails = [], []
    for e in range(episodes):
        env = FactoryEnv(pred=pred, seed=seed0+e, **cfg)
        obs = env._obs(); done = False
        while not done: obs, done = env.step(policy(obs, env))
        costs.append(env.total_cost()); fails.append(env.stats["failures"])
    return {"cost_mean": round(float(np.mean(costs)),1), "cost_std": round(float(np.std(costs)),1),
            "fail_mean": round(float(np.mean(fails)),2)}

def tuned_policy(name, cfg, pred="physics"):
    cands = {"fixed_interval": [FixedInterval(n) for n in (40,60,80)],
             "threshold": [Threshold(t) for t in (0.15,0.2,0.25,0.3,0.4)],
             "twin_scheduler": [TwinScheduler(g) for g in (0.7,0.75,0.8,0.85)]}[name]
    scored = [(evaluate(p, cfg, 15, 1000, pred)["cost_mean"], p) for p in cands]
    return min(scored, key=lambda x: x[0])[1]

grid = [{"life_var": lv, "cost_fail": cf, "crews": cr}
        for lv in (0.2,0.35,0.5) for cf in (500.0,1000.0,3000.0) for cr in (1,2,3)]
start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
end = int(sys.argv[2]) if len(sys.argv) > 2 else len(grid)
JL = os.path.expanduser("~/aiml-project-v2/results/sweeps.jsonl")
done_cfgs = set()
if os.path.exists(JL):
    for line in open(JL):
        r = json.loads(line); c = r["config"]
        done_cfgs.add((c["life_var"], c["cost_fail"], c["crews"]))
mode = "a"
for cfg in grid[start:end]:
    key = (cfg["life_var"], cfg["cost_fail"], cfg["crews"])
    if key in done_cfgs: continue
    row = {"config": cfg}
    row["run_to_failure"] = evaluate(run_to_failure, cfg, 40, 5000)
    for name in ("fixed_interval","threshold","twin_scheduler"):
        pol = tuned_policy(name, cfg)
        row[name] = evaluate(pol, cfg, 40, 5000)
    with open(JL, mode) as f:
        f.write(json.dumps(row)+"\n")
    print(cfg, {k: v["cost_mean"] for k,v in row.items() if k!="config"}, flush=True)

if "--swap" in sys.argv:
    base = {"life_var":0.2, "cost_fail":1000.0, "crews":1}
    swap = {}
    for pred in ("data","physics","hybrid"):
        th = tuned_policy("threshold", base, pred); sc = tuned_policy("twin_scheduler", base, pred)
        swap[pred] = {"threshold": evaluate(th, base, 40, 9000, pred),
                      "twin_scheduler": evaluate(sc, base, 40, 9000, pred)}
        print("swap", pred, swap[pred], flush=True)
    json.dump(swap, open(os.path.expanduser("~/aiml-project-v2/results/twin_swap_oof.json"),"w"), indent=1)
print("done")
