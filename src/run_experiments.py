"""Step 8: policy comparison experiments. Usage: run_experiments.py [tune|run]"""
import numpy as np, json, os, sys
sys.path.insert(0, os.path.expanduser("~/aiml-project"))
from sim.factory import FactoryEnv
from sim.policies import run_to_failure, FixedInterval, Threshold, TwinScheduler

def evaluate(policy, mode, episodes, seed0):
    rows = []
    for e in range(episodes):
        env = FactoryEnv(pred_mode=mode, seed=seed0+e)
        obs = env._obs(); done = False
        while not done:
            obs, done = env.step(policy(obs, env))
        s = env.stats
        rows.append({"cost": env.total_cost(), "downtime": s["downtime"],
                     "failures": s["failures"], "maintenances": s["maintenances"],
                     "unnecessary": s["unnecessary"], "production": s["production"]})
    agg = {k: {"mean": round(float(np.mean([r[k] for r in rows])),1),
               "std": round(float(np.std([r[k] for r in rows])),1)} for k in rows[0]}
    return agg

if sys.argv[1] == "tune":
    best = {}
    for theta in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
        agg = evaluate(Threshold(theta), "physics", 15, 1000)
        print(f"theta={theta}: cost {agg['cost']['mean']}+-{agg['cost']['std']}", flush=True)
        best[theta] = agg["cost"]["mean"]
    bt = min(best, key=best.get)
    gates = {}
    for gate in [0.70, 0.75, 0.80, 0.85, 0.90]:
        agg = evaluate(TwinScheduler(gate), "physics", 15, 1000)
        print(f"gate={gate}: cost {agg['cost']['mean']}+-{agg['cost']['std']}", flush=True)
        gates[gate] = agg["cost"]["mean"]
    bg = min(gates, key=gates.get)
    json.dump({"theta": bt, "gate": bg}, open(os.path.expanduser("~/aiml-project/results/tuned.json"),"w"))
    print("tuned:", bt, bg)
else:
    tuned = json.load(open(os.path.expanduser("~/aiml-project/results/tuned.json")))
    theta, gate = tuned["theta"], tuned["gate"]
    results = {}
    for name, pol in [("run_to_failure", run_to_failure), ("fixed_interval", FixedInterval(60)),
                      ("threshold", Threshold(theta)), ("twin_scheduler", TwinScheduler(gate))]:
        results[name] = evaluate(pol, "physics", 60, 5000)
        print(name, results[name], flush=True)
    # twin-swap experiment: same policies with data-driven twin
    swap = {}
    for name, pol in [("threshold", Threshold(theta)), ("twin_scheduler", TwinScheduler(gate))]:
        swap[name] = evaluate(pol, "data", 60, 9000)
        print("data-twin", name, swap[name], flush=True)
    json.dump({"physics_twin": results, "data_twin": swap, "theta": theta, "gate": gate,
               "episodes": 60}, open(os.path.expanduser("~/aiml-project/results/policy_results.json"),"w"), indent=1)
    print("saved policy_results.json")
