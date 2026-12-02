"""LIVE DEMO - Agentic digital twin for predictive maintenance.
Runs in seconds from cached features + pretrained weights.
  python3 demo.py twin [Bearing1_4]   -> live twin inference on a held-out bearing, saves demo_rul.png
  python3 demo.py factory             -> live factory simulation, 4 policies compared, saves demo_factory.png
  python3 demo.py dashboard           -> live visual: twin RUL view + run-to-failure vs twin scheduler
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



def demo_dashboard(preview=False):
    """Live visual dashboard: twin RUL view + two factories side by side
    (run-to-failure vs twin scheduler), machines green->red, crew, costs."""
    import json
    import matplotlib
    if preview:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation, gridspec
    from matplotlib.patches import Circle, Rectangle
    sys.path.insert(0, ROOT)
    from sim.factory import FactoryEnv, N_MACHINES, HORIZON
    from sim.policies import run_to_failure, TwinScheduler

    tuned = json.load(open(f"{ROOT}/results/tuned.json"))
    envA = FactoryEnv(pred_mode="physics", seed=100)   # run to failure
    envB = FactoryEnv(pred_mode="physics", seed=100)   # twin scheduler (same fleet)
    polB = TwinScheduler(tuned["gate"])
    STEPS_PER_FRAME = 2
    NFRAMES = HORIZON // STEPS_PER_FRAME + 1
    cmap = plt.get_cmap("RdYlGn")

    fig = plt.figure(figsize=(12, 7.5))
    try: fig.canvas.manager.set_window_title("Agentic Digital Twin - live factory")
    except Exception: pass
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.1, 1.0], hspace=0.35, wspace=0.22)
    axR = fig.add_subplot(gs[0, :])
    axA = fig.add_subplot(gs[1, 0])
    axB = fig.add_subplot(gs[1, 1])
    doneA = doneB = False

    def draw_factory(ax, env, title):
        ax.clear(); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")
        s = env.stats
        cost = env.total_cost()
        ax.set_title(f"{title}\nCost {cost:,.0f}   failures {s['failures']}   "
                     f"maintenances {s['maintenances']}", fontsize=11, loc="left")
        for i, mach in enumerate(env.machines):
            x = 1.1 + i * 1.95; y = 2.0
            health = max(0.0, 1.0 - mach["p"])
            ax.add_patch(Circle((x, y), 0.62, facecolor=cmap(health),
                                edgecolor="black", linewidth=1.4, zorder=2))
            label = "BUSY" if mach["busy"] > 0 else f"{health*100:3.0f}%"
            ax.text(x, y, label, ha="center", va="center", fontsize=9,
                    weight="bold", zorder=3)
            ax.text(x, y - 1.0, f"M{i+1}: {mach['bearing'].replace('Bearing','B')}",
                    ha="center", va="center", fontsize=8)
            if mach["busy"] > 0 and mach.get("maint"):
                ax.add_patch(Rectangle((x + 0.55, y + 0.55), 0.5, 0.5,
                             facecolor="black", zorder=3))
                ax.text(x + 0.8, y + 1.25, "CREW", ha="center", fontsize=7,
                        weight="bold")
            elif mach["busy"] > 0:
                ax.text(x, y + 1.05, "FAILED", ha="center", fontsize=8,
                        color="#c53030", weight="bold")

    def draw_rul(ax):
        ax.clear()
        obs = envB._obs()
        free = [((1 - o[0]) + o[1], i) for i, o in enumerate(obs) if not o[3]]
        mi = max(free)[1] if free else 0
        mach = envB.machines[mi]
        x, t, m, sd = envB.curves[mach["bearing"]]
        p = min(mach["p"], 1.0)
        ax.plot(x, t, "--", color="#718096", lw=1.2, label="true RUL")
        ax.plot(x, m, color="#2b6cb0", lw=1.8, label="twin prediction")
        ax.fill_between(x, m - 2 * sd, m + 2 * sd, color="#2b6cb0", alpha=0.18,
                        label="uncertainty (2 std)")
        ax.axvline(p, color="#c53030", lw=1.6)
        ax.text(min(p + 0.02, 0.85), 0.92, f"now: M{mi+1} {mach['bearing']}",
                color="#c53030", fontsize=9)
        ax.set_xlim(0, 1); ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("life progressed (fraction)"); ax.set_ylabel("remaining useful life")
        pm, ps, pt = envB._observe(mach)
        ax.set_title(f"Live twin view - predicted RUL {pm:.2f} +- {2*ps:.2f}   "
                     f"(true {pt:.2f})", fontsize=11, loc="left")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    def update(frame):
        nonlocal doneA, doneB
        for _ in range(STEPS_PER_FRAME):
            if not doneA:
                obs, doneA = envA.step(run_to_failure(None, envA))
            if not doneB:
                obsB = envB._obs()
                _, doneB = envB.step(polB(obsB, envB))
        draw_rul(axR)
        draw_factory(axA, envA, "Policy 1: run to failure")
        draw_factory(axB, envB, "Policy 2: twin scheduler (agentic)")
        if frame == NFRAMES - 1:
            cA, cB = envA.total_cost(), envB.total_cost()
            fig.suptitle(f"FINAL over {HORIZON} steps:   run-to-failure {cA:,.0f}  "
                         f"({envA.stats['failures']} failures)   vs   twin scheduler "
                         f"{cB:,.0f} ({envB.stats['failures']} failures)   ->   "
                         f"{cA - cB:,.0f} saved", fontsize=12, weight="bold")
        return []

    print("dashboard: 5 machines, 1 crew, live twin. Close the window to exit.")
    if preview:
        import os
        outdir = f"{ROOT}/dashboard_preview"
        os.makedirs(outdir, exist_ok=True)
        for f in range(NFRAMES):
            update(f)
            if f % 6 == 0 or f == NFRAMES - 1:
                fig.savefig(f"{outdir}/frame_{f:03d}.png", dpi=90)
        print(f"saved preview frames to dashboard_preview/ ({NFRAMES//6 + 1} frames)")
    else:
        ani = animation.FuncAnimation(fig, update, frames=NFRAMES,
                                      interval=70, repeat=False)
        plt.show()
        fig.savefig(f"{ROOT}/demo_dashboard.png", dpi=130)
        print("saved demo_dashboard.png"); _open_image(f"{ROOT}/demo_dashboard.png")

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "twin"
    if what == "twin":
        demo_twin(sys.argv[2] if len(sys.argv) > 2 else "Bearing1_4")
    elif what == "dashboard":
        demo_dashboard(preview="--preview" in sys.argv)
    else:
        demo_factory()
