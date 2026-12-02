"""LIVE DEMO - Agentic digital twin for predictive maintenance.
Runs in seconds from cached features + pretrained weights.
  python3 demo.py twin [Bearing1_4]   -> live twin inference on a held-out bearing, saves demo_rul.png
  python3 demo.py factory             -> live factory simulation, 4 policies compared, saves demo_factory.png
"""
import sys, os, json
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__))

def _open_image(path):
    """Open the saved PNG with the default viewer (helps on Windows)."""
    try:
        if os.name == "nt":
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            os.system(f'open "{path}"')
    except Exception:
        pass

def demo_twin(bearing="Bearing1_4"):
    import pandas as pd, torch, torch.nn as nn
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    torch.set_num_threads(1)
    W = 30
    FEAT = [c for c in pd.read_csv(f"{ROOT}/data/features.csv", nrows=1).columns if c.startswith(("h_","v_"))]
    df = pd.read_csv(f"{ROOT}/data/features.csv")
    df["cond"] = df["bearing"].str.extract(r"Bearing(\d)_")[0]
    df = df.sort_values(["bearing","t"])
    TEST = ["Bearing1_4","Bearing2_5","Bearing3_2"]
    tr = df[~df["bearing"].isin(TEST)]
    cond_life = tr.groupby("cond")["t"].max().to_dict()
    scalers = {c:(g[FEAT].mean().values, g[FEAT].std().values+1e-9) for c,g in tr.groupby("cond")}
    class Twin(nn.Module):
        def __init__(s, nf):
            super().__init__()
            s.gru = nn.GRU(nf, 32, 2, batch_first=True, dropout=0.1)
            s.head = nn.Sequential(nn.Linear(32,16), nn.ReLU(), nn.Linear(16,1))
            s.logk = nn.Parameter(torch.zeros(3)); s.mix = nn.Parameter(torch.tensor(0.0))
        def forward(s, x):
            o,_ = s.gru(x); return torch.sigmoid(s.head(o).squeeze(-1))
    models = []
    for sd_ in range(5):
        m = Twin(len(FEAT)); m.load_state_dict(torch.load(f"{ROOT}/results/models/twin_physics_seed{sd_}.pt",
                                  weights_only=True)); m.eval(); models.append(m)
    g = df[df.bearing==bearing]; mu,sdv = scalers[g["cond"].iloc[0]]
    X = ((g[FEAT].values-mu)/sdv).astype(np.float32)
    y = g["rul_pct"].values.astype(np.float32)
    xs = np.stack([X[i-W:i] for i in range(W, len(X)+1)]); ys = y[W-1:]
    P = []
    with torch.no_grad():
        for m in models:
            out = [m(torch.tensor(xs[i:i+512]))[:, -1].numpy() for i in range(0, len(xs), 512)]
            P.append(np.concatenate(out))
    P = np.stack(P); mean, sd = P.mean(0), P.std(0)
    rmse = float(np.sqrt(np.mean((mean-ys)**2)))
    print(f"\n{bearing}: live ensemble inference on {len(xs)} time steps")
    print(f"RUL RMSE = {rmse:.3f} (fraction of life)   mean uncertainty = {sd.mean():.3f}")
    plt.figure(figsize=(7,4))
    x = np.arange(len(ys))
    plt.plot(x, ys, "k-", lw=2, label="True RUL")
    plt.plot(x, mean, "b-", label="Twin prediction")
    plt.fill_between(x, mean-2*sd, mean+2*sd, color="b", alpha=0.2, label="Uncertainty (±2 std)")
    plt.xlabel("Time (snapshot index)"); plt.ylabel("RUL (fraction of life)")
    plt.title(f"Live twin inference: {bearing} (unseen in training)")
    plt.legend(); plt.tight_layout(); plt.savefig(f"{ROOT}/demo_rul.png", dpi=130)
    print("saved demo_rul.png"); _open_image(f"{ROOT}/demo_rul.png")

def demo_factory():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sys.path.insert(0, ROOT)
    from sim.factory import FactoryEnv
    from sim.policies import run_to_failure, FixedInterval, Threshold, TwinScheduler
    tuned = json.load(open(f"{ROOT}/results/tuned.json"))
    pols = [("Run-to-failure", run_to_failure), ("Fixed interval", FixedInterval(60)),
            ("RUL threshold", Threshold(tuned["theta"])), ("Twin scheduler", TwinScheduler(tuned["gate"]))]
    print(f"\nFactory: 5 machines replaying real bearing failures, 1 maintenance crew, 30 episodes each")
    print(f"{'policy':<16}{'cost':>10}{'failures':>10}{'downtime':>10}{'maintenances':>14}")
    names, costs = [], []
    for name, pol in pols:
        cs, fs, ds, ms = [], [], [], []
        for e in range(30):
            env = FactoryEnv(pred_mode="physics", seed=100+e)
            obs = env._obs(); done = False
            while not done: obs, done = env.step(pol(obs, env))
            cs.append(env.total_cost()); fs.append(env.stats["failures"])
            ds.append(env.stats["downtime"]); ms.append(env.stats["maintenances"])
        names.append(name); costs.append(np.mean(cs))
        print(f"{name:<16}{np.mean(cs):>10.0f}{np.mean(fs):>10.1f}{np.mean(ds):>10.0f}{np.mean(ms):>14.1f}")
    plt.figure(figsize=(6,4))
    plt.bar(names, costs, color=["#c53030","#d69e2e","#2b6cb0","#38a169"])
    plt.ylabel("Total cost"); plt.title("Live factory simulation: policy comparison")
    plt.xticks(rotation=20); plt.tight_layout(); plt.savefig(f"{ROOT}/demo_factory.png", dpi=130)
    print("saved demo_factory.png"); _open_image(f"{ROOT}/demo_factory.png")

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "twin"
    if what == "twin":
        demo_twin(sys.argv[2] if len(sys.argv) > 2 else "Bearing1_4")
    else:
        demo_factory()
