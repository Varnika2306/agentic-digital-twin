"""LIVE DEMO - Agentic digital twin for predictive maintenance.
Runs in seconds from cached features + pretrained weights.
  python3 demo.py twin [Bearing1_4]   -> live twin inference on a held-out bearing, saves demo_rul.png
  python3 demo.py factory             -> live factory simulation, 4 policies compared, saves demo_factory.png
  python3 demo.py dashboard           -> interactive dashboard (opens in browser, offline)
  python3 demo.py movie               -> animated version: twin RUL view + both factories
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



def _build_dashboard_payload():
    """Resample every cached twin curve onto a uniform life-progress grid and
    pack it with the tuned scheduler gate for the HTML dashboard."""
    import json
    import numpy as np
    d = dict(np.load(f"{ROOT}/results/predictions_physics.npz"))
    tuned = json.load(open(f"{ROOT}/results/tuned.json"))
    bearings = sorted({k.split("__")[0] for k in d if k.endswith("__true")})
    N = 201
    curves = {}
    for b in bearings:
        t = d[f"{b}__true"].astype(float); m = d[f"{b}__mean"].astype(float); sd = d[f"{b}__std"].astype(float)
        xo = np.linspace(0, 1, len(t)); xn = np.linspace(0, 1, N)
        curves[b] = {"x": [round(v, 6) for v in xn],
                     "t": [round(float(v), 6) for v in np.interp(xn, xo, t)],
                     "m": [round(float(v), 6) for v in np.interp(xn, xo, m)],
                     "s": [round(float(v), 6) for v in np.interp(xn, xo, sd)]}
    return {"bearings": bearings, "curves": curves, "gate": tuned["gate"]}


def demo_dashboard():
    """Interactive offline dashboard: writes dashboard.html (sim + twin curves
    embedded, no network, no installs) and opens it in the default browser."""
    import json, webbrowser
    payload = json.dumps(_build_dashboard_payload(), separators=(",", ":"))
    html = DASHBOARD_TEMPLATE.replace("/*__PAYLOAD__*/null", payload)
    try:
        with open(f"{ROOT}/results/rl_agent.json", encoding="utf-8") as rf:
            html = html.replace("/*__RL_WEIGHTS__*/null", rf.read().strip())
    except OSError:
        pass  # RL agent weights not exported yet; the RL policy stays disabled
    path = f"{ROOT}/dashboard.html"
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print("saved dashboard.html - opening it in your browser")
    print("(if it does not open, double-click dashboard.html in this folder)")
    try:
        if os.name == "nt":
            os.startfile(path)  # type: ignore[attr-defined]
        else:
            from pathlib import Path
            webbrowser.open(Path(path).as_uri())
    except Exception:
        pass


def demo_movie(preview=False, target_seconds=50.0):
    """Animated matplotlib movie: twin RUL view + two factories side by side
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
        import time
        plt.ion()
        fig.show()
        fig.canvas.flush_events()
        per_frame = target_seconds / NFRAMES  # pace the loop so she can talk over it
        for f in range(NFRAMES):
            if not plt.fignum_exists(fig.number):
                break                       # she closed the window early
            update(f)
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            time.sleep(per_frame)
        plt.ioff()
        if plt.fignum_exists(fig.number):
            print("done - the final summary stays on screen; close the window when ready")
            plt.show()                      # block on the final verdict frame
        fig.savefig(f"{ROOT}/demo_dashboard.png", dpi=130)
        print("saved demo_dashboard.png"); _open_image(f"{ROOT}/demo_dashboard.png")

DASHBOARD_TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Agentic Digital Twin - Factory Dashboard</title>
<style>
  :root { --ink:#1a202c; --muted:#718096; --line:#e2e8f0; --accent:#2b6cb0; }
  * { box-sizing: border-box; }
  body { font-family: "Segoe UI", system-ui, Arial, sans-serif; margin:0; background:#f7fafc; color:var(--ink); }
  header { background:#1a202c; color:#fff; padding:10px 18px; display:flex; align-items:baseline; gap:16px; flex-wrap:wrap; }
  header h1 { font-size:17px; margin:0; font-weight:600; }
  header .sub { color:#a0aec0; font-size:12.5px; }
  #verdict { display:none; background:#38a169; color:#fff; padding:8px 18px; font-weight:600; font-size:14.5px; }
  .bar { display:flex; gap:18px; align-items:center; padding:10px 18px; background:#fff; border-bottom:1px solid var(--line); flex-wrap:wrap; font-size:13px; }
  button { font:inherit; padding:6px 14px; border:1px solid var(--line); border-radius:6px; background:#edf2f7; cursor:pointer; }
  button:hover { background:#e2e8f0; }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
  .ctl { display:flex; align-items:center; gap:6px; }
  .ctl b { min-width:34px; text-align:right; font-weight:600; }
  main { padding:12px 18px 24px; max-width:1180px; margin:0 auto; }
  .factories { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  .panel { background:#fff; border:1px solid var(--line); border-radius:8px; padding:10px 12px; }
  .panel h2 { margin:0 0 4px; font-size:14px; }
  .counters { display:flex; gap:14px; font-size:12.5px; color:var(--muted); margin-top:2px; }
  .counters b { color:var(--ink); }
  canvas { display:block; width:100%; }
  #setup { margin-top:14px; }
  #setup table { border-collapse:collapse; font-size:12.5px; }
  #setup td, #setup th { padding:3px 8px; text-align:left; }
  #setup th { color:var(--muted); font-weight:600; }
  #twin { margin-top:14px; }
  #why { margin-top:14px; }
  #whylog { font-size:12.5px; line-height:1.5; max-height:120px; overflow-y:auto; background:#f7fafc; border:1px solid var(--line); border-radius:6px; padding:6px 10px; }
  #whylog div { border-bottom:1px dashed var(--line); padding:2px 0; }
  #whylog div:last-child { border-bottom:none; }
  .hint { color:var(--muted); font-size:12px; }
  #alerts { margin-bottom:14px; }
  #alertlog { font-size:12.5px; line-height:1.5; max-height:110px; overflow-y:auto; }
  #alertlog div { border-bottom:1px dashed var(--line); padding:2px 0; }
  #alertlog div:last-child { border-bottom:none; }
  #alertlog .amber { border-left:4px solid #d69e2e; padding-left:6px; }
  #alertlog .red { border-left:4px solid #c53030; padding-left:6px; }
  #alertbadge { font-size:12px; font-weight:600; color:#c53030; }
  #inspect { margin-top:14px; }
  #inspectbody { font-size:13px; line-height:1.6; }
  #inspectbody .qv { font-family:Consolas,monospace; font-size:12.5px; }
  #inspectbody button { margin-right:8px; margin-top:6px; font-size:12.5px; padding:4px 12px; }
  .factories canvas { cursor:pointer; }
  #chat { margin-top:14px; }
  #aimodes { font-size:12px; color:var(--muted); margin-bottom:2px; }
  #aimodes select { font-size:12px; }
  #aikeyset { font-size:12px; padding:3px 8px; }
  #chips { display:flex; gap:6px; flex-wrap:wrap; margin:4px 0 8px; }
  #chips button { font-size:12px; padding:3px 10px; border-radius:12px; }
  #chatlog { font-size:13px; line-height:1.5; max-height:180px; overflow-y:auto; background:#f7fafc; border:1px solid var(--line); border-radius:6px; padding:6px 10px; }
  #chatlog .msg { border-bottom:1px dashed var(--line); padding:3px 0; }
  #chatlog .msg:last-child { border-bottom:none; }
  #chatlog .msg.user { color:var(--accent); }
  #chatlog .msg.bot b { color:var(--ink); }
  #chatrow { display:flex; gap:8px; margin-top:8px; }
  #chatin { flex:1; font:inherit; font-size:13px; padding:6px 10px; border:1px solid var(--line); border-radius:6px; }
</style>
</head>
<body>
<header>
  <h1>Agentic Digital Twin - Live Factory Dashboard</h1>
  <span class="sub">Real FEMTO/PRONOSTIA bearing failures &middot; twin predictions with uncertainty &middot; 1 shared maintenance crew</span>
  <span class="sub" id="stepctr">step 0 / 250</span>
</header>
<div id="verdict"></div>
<div class="bar">
  <button id="play" class="primary" title="Start the simulation">Play</button>
  <button id="pause" title="Freeze both factories">Pause</button>
  <button id="reset" title="Rebuild both factories from the Machine setup table">Reset</button>
  <span class="ctl">Speed <input id="speed" type="range" min="0.25" max="4" step="0.25" value="1" style="width:90px"> <b id="speedv">1x</b></span>
  <span class="ctl">Failure cost <input id="cfail" type="range" min="500" max="3000" step="100" value="1000" style="width:90px"> <b id="cfailv">1000</b></span>
  <span class="ctl">Crews <input id="crews" type="range" min="1" max="3" step="1" value="1" style="width:50px"> <b id="crewsv">1</b></span>
  <span class="ctl">Scenario <select id="preset" title="Ready-made factories to demo; applies immediately">
    <option value="std">standard mix</option>
    <option value="aging">aging fleet (everything wears 1.6x)</option>
    <option value="bad">one bad machine (M3 wears 2x, fails at step 120)</option>
    <option value="pricey">expensive failures (3000 each)</option>
  </select></span>
  <span class="hint">sliders apply live</span>
</div>
<main>
  <div class="panel" id="alerts">
    <h2>Early warnings <span class="hint">- the twin flags trouble before failure: accelerating wear, spiking uncertainty, rising risk. Amber = watch, red = act.</span> <span id="alertbadge"></span></h2>
    <div id="alertlog"><div class="hint">No warnings yet. The twin watches all 10 machines (both panels) every tick.</div></div>
  </div>

  <div class="panel" id="live">
    <h2>Live machine - your phone is the sensor <span class="hint">- open this page on a phone, tap connect, hold it against a running fan or mixer (or just shake it): real vibration wears down a virtual machine</span></h2>
    <button id="liveconnect" class="primary">connect phone sensor</button>
    <span id="livestatus" class="hint">off - reads the phone's motion sensor in this tab only; nothing is uploaded</span>
    <div id="livedash" style="display:none; margin-top:8px">
      <div style="display:flex; gap:16px; align-items:center; flex-wrap:wrap">
        <div style="flex:1; min-width:230px">
          <div style="background:#e8e8e8; border-radius:6px; height:18px; overflow:hidden">
            <div id="livebar" style="height:100%; width:100%; background:#2ca02c; transition:width .5s, background .5s"></div>
          </div>
          <div class="hint">machine health (from live vibration energy) - <b id="livesay">healthy</b></div>
        </div>
        <div>vibration <b id="livevib">0.00</b> m/s&sup2;</div>
        <div>RUL estimate <b id="liverul">100%</b></div>
        <button id="livefix">send crew (repair)</button>
      </div>
      <div class="hint" style="margin-top:5px">Live demo mode: real sensor &rarr; vibration energy &rarr; health estimate, the same signal chain the twin uses. The trained GRU model itself runs offline in Python; this card demonstrates the idea live in the browser. When it turns red, tap "send crew" - planned maintenance resets health, exactly like the simulator.</div>
    </div>
  </div>

  <div class="factories">
    <div class="panel">
      <h2>Left: <select id="polA"></select></h2>
      <canvas id="facA" width="470" height="240"></canvas>
      <div class="counters" id="ctrA"></div>
    </div>
    <div class="panel">
      <h2>Right: <select id="polB"></select></h2>
      <canvas id="facB" width="470" height="240"></canvas>
      <div class="counters" id="ctrB"></div>
    </div>
  </div>

  <div class="panel" id="inspect" style="display:none">
    <h2>Machine inspector <span class="hint">- click any machine circle on either panel</span></h2>
    <div id="inspectbody"></div>
  </div>

  <div class="panel" id="twin">
    <h2>Live twin view
      <span class="hint">follows
        <select id="watch"></select> on the right panel
      </span>
    </h2>
    <canvas id="twincv" width="1100" height="250"></canvas>
  </div>

  <div class="panel" id="setup">
    <h2>Machine setup <span class="hint">- pick what each machine replays, how fast it wears, and when to force a failure; applies on Reset</span></h2>
    <table><tr><th></th><th>bearing (real failure data)</th><th>wear speed</th><th>force failure at step (blank = never)</th></tr>
    <tbody id="setuprows"></tbody></table>
  </div>

  <div class="panel" id="why">
    <h2>Why? <span class="hint">- the coordinator explains each crew dispatch</span></h2>
    <div id="whylog"><div>No dispatches yet. Press Play.</div></div>
  </div>

  <div class="panel" id="chat">
    <h2>Ask the control room <span class="hint">- ask questions, or tell it what to do: "break machine 3", "send crew to M2", "switch to RL agent"</span></h2>
    <div id="aimodes"> brain:
      <select id="aimode" title="rule bot works offline with no key. AI modes need an API key you paste yourself; it lives only in this tab's memory and is never saved or sent anywhere except the provider.">
        <option value="rule">rule bot (offline, no key)</option>
        <option value="gemini">Gemini AI (paste key)</option>
        <option value="grok">Grok AI (paste key)</option>
      </select>
      <span id="aikeyrow" style="display:none">
        <input id="aikey" type="password" placeholder="paste API key - kept in this tab only" style="font-size:12px; padding:3px 8px; width:230px">
        <button id="aikeyset" type="button">set</button>
        <span id="aistatus" class="hint"></span>
      </span>
      <span class="hint" style="float:right">build 04-Dec 18:50</span>
    </div>
    <div id="chips"></div>
    <div id="chatlog"><div class="msg bot">Hi! I run this dashboard. Ask me anything about the twin, the policies or the RL agent - or give me an order, like "break machine 3". By default I'm an offline rule bot; pick Gemini or Grok in the brain selector and paste your own key for real AI answers.</div></div>
    <div id="chatrow">
      <input id="chatin" type="text" placeholder="type a question or a command..." autocomplete="off">
      <button id="chatsend" class="primary">Send</button>
    </div>
  </div>
</main>

<script>
var PAYLOAD = /*__PAYLOAD__*/null;
</script>
<script>
/*__SIMCORE_START__*/
function Mulberry32(seed){ var a = seed|0; return function(){
  a = a + 0x6D2B79F5 | 0;
  var t = Math.imul(a ^ a>>>15, 1|a);
  t = t + Math.imul(t ^ t>>>7, 61|t) ^ t;
  return ((t ^ t>>>14) >>> 0) / 4294967296;
}}

var COST_MAINT = 200.0, COST_DOWN_STEP = 50.0, PROD_PER_STEP = 10.0;
var MAINT_STEPS = 5, FAIL_STEPS = 10, N_MACHINES = 5, HORIZON = 250, BASE_LIFE = 100;

function Env(payload, seed, crews, costFail){
  this.curves = payload.curves; this.bearings = payload.bearings;
  this.gate = payload.gate; this.crews = crews; this.costFail = costFail;
  this.rng = Mulberry32(seed);
  this.machines = []; for (var i=0;i<N_MACHINES;i++) this.machines.push(this._newMachine());
  this.step_i = 0;
  this.stats = {fail_cost:0, maint_cost:0, downtime:0, failures:0,
                maintenances:0, unnecessary:0, production:0};
}
Env.prototype._newMachine = function(setup){
  var b, scale, failAt = null;
  if (setup){ b = setup.bearing; scale = setup.scale; failAt = setup.failAt || null; }
  else {
    b = this.bearings[Math.floor(this.rng() * this.bearings.length)];
    scale = 0.8 + this.rng() * 0.4;
  }
  return {bearing:b, p:0, dp:1/(BASE_LIFE*scale), busy:0, maint:false, since_maint:0, failAt:failAt};
};
Env.prototype._observe = function(mach){
  var c = this.curves[mach.bearing], n = c.x.length;
  var p = Math.min(mach.p, 1.0), pos = p*(n-1), i = Math.floor(pos), f = pos-i;
  var j = Math.min(i+1, n-1);
  return [c.m[i]+(c.m[j]-c.m[i])*f, c.s[i]+(c.s[j]-c.s[i])*f, c.t[i]+(c.t[j]-c.t[i])*f];
};
Env.prototype._obs = function(){
  return this.machines.map(function(m){
    var o = this._observe(m); return [o[0], o[1], m.since_maint, m.busy > 0];
  }, this);
};
Env.prototype.step = function(maintain){
  var crewsFree = this.crews - this.machines.filter(function(m){return m.busy>0 && m.maint;}).length;
  var self = this;
  Array.from(maintain).sort(function(a,b){return a-b;}).forEach(function(idx){
    var mach = self.machines[idx];
    if (mach.busy === 0 && crewsFree > 0){
      mach.busy = MAINT_STEPS; mach.maint = true; crewsFree--;
      self.stats.maintenances++; self.stats.maint_cost += COST_MAINT;
      if (self._observe(mach)[2] > 0.5) self.stats.unnecessary++;
    }
  });
  for (var idx=0; idx<this.machines.length; idx++){
    var mach = this.machines[idx];
    if (mach.busy > 0){
      mach.busy--; this.stats.downtime++;
      if (mach.busy === 0) this.machines[idx] = this._newMachine();
      continue;
    }
    if (mach.failAt !== null && this.step_i === mach.failAt) mach.p = 1.0;
    else mach.p += mach.dp;
    mach.since_maint++;
    if (mach.p >= 1.0){
      this.stats.failures++; this.stats.fail_cost += this.costFail;
      mach.busy = FAIL_STEPS; mach.maint = false; mach.p = 1.0;
    } else this.stats.production += PROD_PER_STEP;
  }
  this.step_i++;
  return [this._obs(), this.step_i >= HORIZON];
};
Env.prototype.totalCost = function(){
  var s = this.stats;
  return s.fail_cost + s.maint_cost + s.downtime*COST_DOWN_STEP;
};

function twinSchedulerAction(obs, gate){
  var best = -1, bestRisk = -1;
  for (var i=0;i<obs.length;i++){
    if (obs[i][3]) continue;
    var risk = (1-obs[i][0]) + obs[i][1];
    if (risk > gate && risk > bestRisk){ bestRisk = risk; best = i; }
  }
  return best < 0 ? [] : [best];
}

var RLW = /*__RL_WEIGHTS__*/null;
function rlForward(x){
  function dense(x, W, b, relu){
    var out = new Array(W.length);
    for (var i=0;i<W.length;i++){
      var s = b[i], row = W[i];
      for (var j=0;j<row.length;j++) s += row[j]*x[j];
      out[i] = (relu && s < 0) ? 0 : s;
    }
    return out;
  }
  var h1 = dense(x, RLW.W1, RLW.b1, true);
  var h2 = dense(h1, RLW.W2, RLW.b2, true);
  return dense(h2, RLW.W3, RLW.b3, false);
}
function rlState(env){
  var obs = env._obs(), x = [];
  for (var i=0;i<obs.length;i++){
    var o = obs[i];
    x.push(o[0], o[1], Math.min(o[2], 200)/200.0, o[3] ? 1.0 : 0.0);
  }
  var crewsFree = env.crews - env.machines.filter(function(m){return m.busy>0 && m.maint;}).length;
  x.push(env.crews/3.0, env.costFail/3000.0, crewsFree/3.0);
  return x;
}
function rlAction(env){
  var q = rlForward(rlState(env));
  var best = 0, bestQ = -1e18;
  for (var a=0;a<q.length;a++){
    if (a > 0 && env.machines[a-1].busy !== 0) continue;
    if (q[a] > bestQ){ bestQ = q[a]; best = a; }
  }
  return best === 0 ? [] : [best];
}
function policyAction(name, env){
  var obs = env._obs();
  if (name === "fixed"){
    var a = [];
    for (var i=0;i<obs.length;i++) if (!obs[i][3] && obs[i][2] >= 60) a.push(i);
    return a;
  }
  if (name === "threshold"){
    var a = [];
    for (var i=0;i<obs.length;i++) if (!obs[i][3] && obs[i][0] < 0.3) a.push(i);
    return a;
  }
  if (name === "sched") return twinSchedulerAction(obs, env.gate);
  if (name === "rl") return rlAction(env);
  return [];
}
/*__SIMCORE_END__*/
</script>
<script>
(function(){
  var envA, envB, timer = null, doneA = false, doneB = false;
  var SEED = 100, BASE_TICK = 180;
  var POLICY_NAMES = { rtf:"run to failure", fixed:"fixed interval (60 steps)", threshold:"threshold (RUL below 30%)", sched:"twin scheduler (agentic)", rl:"RL agent (learned)" };

  function $(id){ return document.getElementById(id); }
  function fmt(n){ return n.toLocaleString("en-US", {maximumFractionDigits:0}); }

  function healthColor(h){
    h = Math.max(0, Math.min(1, h));
    var r, g;
    if (h > 0.5){ r = Math.round(214 - (h-0.5)*2*(214-56));  g = Math.round(158 + (h-0.5)*2*(161-158)); return "rgb("+r+","+g+",50)"; }
    r = Math.round(197 + h*2*(214-197)); g = Math.round(48 + h*2*(158-48));
    return "rgb("+r+","+g+",46)";
  }

  function drawFactory(cid, env){
    var cv = $(cid), ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, cv.width, cv.height);
    for (var i=0;i<env.machines.length;i++){
      var m = env.machines[i];
      var x = 55 + i*90, y = 100;
      var health = Math.max(0, 1 - m.p);
      ctx.beginPath(); ctx.arc(x, y, 30, 0, 2*Math.PI);
      ctx.fillStyle = healthColor(health); ctx.fill();
      ctx.lineWidth = 1.5; ctx.strokeStyle = "#1a202c"; ctx.stroke();
      if (env.alertRing && env.alertRing[i]){
        ctx.beginPath(); ctx.arc(x, y, 36, 0, 2*Math.PI);
        ctx.lineWidth = 3; ctx.strokeStyle = env.alertRing[i] === "red" ? "#c53030" : "#d69e2e"; ctx.stroke();
        ctx.lineWidth = 1.5;
      }
      ctx.fillStyle = "#1a202c"; ctx.font = "bold 12px sans-serif";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(m.busy>0 ? "BUSY" : Math.round(health*100)+"%", x, y);
      ctx.font = "11px sans-serif"; ctx.fillStyle = "#4a5568";
      ctx.fillText("M"+(i+1)+" "+m.bearing.replace("Bearing","B"), x, y+46);
      if (m.busy>0 && m.maint){
        ctx.fillStyle = "#1a202c"; ctx.fillRect(x+18, y-46, 14, 14);
        ctx.font = "bold 10px sans-serif"; ctx.fillText("CREW", x+25, y-54);
      } else if (m.busy>0){
        ctx.font = "bold 11px sans-serif"; ctx.fillStyle = "#c53030";
        ctx.fillText("FAILED", x, y-44);
      }
    }
    ctx.fillStyle = "#e2e8f0"; ctx.fillRect(10, 218, 450, 8);
    ctx.fillStyle = "#2b6cb0"; ctx.fillRect(10, 218, 450*Math.min(1, env.step_i/HORIZON), 8);
  }

  function counters(cid, env){
    var s = env.stats;
    $(cid).innerHTML = "Cost <b>"+fmt(env.totalCost())+"</b> &middot; Failures <b>"+s.failures+"</b> &middot; Fixes <b>"+s.maintenances+"</b> &middot; Downtime <b>"+s.downtime+"</b> ticks";
  }

  function drawTwin(){
    var cv = $("twincv"), ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, cv.width, cv.height);
    var wi = parseInt($("watch").value, 10);
    var mach = envB.machines[wi];
    var c = envB.curves[mach.bearing], n = c.x.length;
    var L = 60, R = cv.width-20, T = 18, B = cv.height-36, W = R-L, H = B-T;
    ctx.strokeStyle = "#cbd5e0"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(L, T); ctx.lineTo(L, B); ctx.lineTo(R, B); ctx.stroke();
    ctx.fillStyle = "#718096"; ctx.font = "11px sans-serif"; ctx.textAlign = "center";
    for (var g=0; g<=4; g++){
      var gx = L + W*g/4; ctx.fillText((g/4).toFixed(2).replace(/0+$/,"").replace(/\.$/,"")||"0", gx, B+16);
      var gy = B - H*g/4; ctx.textAlign="right"; ctx.fillText((g/4).toFixed(2), L-8, gy+4); ctx.textAlign="center";
    }
    ctx.fillText("life progressed (fraction)", L+W/2, B+30);
    function X(i){ return L + W*c.x[i]; }
    function Y(v){ return B - H*Math.max(0, Math.min(1.05, v)); }
    ctx.beginPath();
    for (var i=0;i<n;i++){ var x=X(i); i?ctx.lineTo(x, Y(c.m[i]+2*c.s[i])):ctx.moveTo(x, Y(c.m[i]+2*c.s[i])); }
    for (i=n-1;i>=0;i--) ctx.lineTo(X(i), Y(c.m[i]-2*c.s[i]));
    ctx.closePath(); ctx.fillStyle = "rgba(43,108,176,0.15)"; ctx.fill();
    ctx.beginPath(); for (i=0;i<n;i++){ i?ctx.lineTo(X(i), Y(c.t[i])):ctx.moveTo(X(i), Y(c.t[i])); }
    ctx.setLineDash([5,4]); ctx.strokeStyle = "#718096"; ctx.lineWidth = 1.2; ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); for (i=0;i<n;i++){ i?ctx.lineTo(X(i), Y(c.m[i])):ctx.moveTo(X(i), Y(c.m[i])); }
    ctx.strokeStyle = "#2b6cb0"; ctx.lineWidth = 2; ctx.stroke();
    var p = Math.min(mach.p, 1), pos = p*(n-1), i0 = Math.floor(pos), f0 = pos-i0, j0 = Math.min(i0+1, n-1);
    var mo = c.m[i0]+(c.m[j0]-c.m[i0])*f0, so = c.s[i0]+(c.s[j0]-c.s[i0])*f0, to = c.t[i0]+(c.t[j0]-c.t[i0])*f0;
    var nx = L + W*p;
    ctx.strokeStyle = "#c53030"; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(nx, T); ctx.lineTo(nx, B); ctx.stroke();
    ctx.fillStyle = "#c53030"; ctx.font = "bold 12px sans-serif"; ctx.textAlign = "left";
    ctx.fillText("now: M"+(wi+1)+" "+mach.bearing+" - predicted RUL "+mo.toFixed(2)+" +- "+(2*so).toFixed(2)+" (true "+to.toFixed(2)+")", Math.min(nx+8, R-430), T+30);
    ctx.fillStyle = "#718096"; ctx.font = "11px sans-serif";
    ctx.fillText("blue: twin prediction    grey dashes: true RUL    shaded: uncertainty (2 std)", L+6, T+12);
  }

  function logWhy(html){
    var log = $("whylog");
    if (log.firstChild && log.firstChild.textContent.indexOf("No dispatches") === 0) log.innerHTML = "";
    var d = document.createElement("div"); d.innerHTML = html;
    log.insertBefore(d, log.firstChild);
    while (log.children.length > 8) log.removeChild(log.lastChild);
  }

  var lastWaitKey = "";
  function whyText(pol, env, obs, act){
    var i = act[0], m = env.machines[i];
    var crewsFree = env.crews - env.machines.filter(function(mm){return mm.busy>0 && mm.maint;}).length;
    var starts = crewsFree > 0 && m.busy === 0;
    var risk = (1-obs[i][0]) + obs[i][1];
    var rul = "predicted RUL "+Math.round(obs[i][0]*100)+"% +- "+Math.round(obs[i][1]*100)+"%";
    if (pol === "sched"){
      if (starts) return "<b>Step "+env.step_i+":</b> scheduler sends crew to <b>M"+(i+1)+" ("+m.bearing.replace("Bearing","B")+")</b> - "+rul+", risk "+Math.round(risk*100)+"% &gt; gate "+Math.round(env.gate*100)+"%.";
      if (m.busy === 0){
        var key = pol + "-" + i;
        if (key === lastWaitKey) return null;
        lastWaitKey = key;
        return "Step "+env.step_i+": M"+(i+1)+" needs the crew (risk "+Math.round(risk*100)+"%) but it is busy - waiting, wear continues.";
      }
    }
    if (pol === "rl"){
      if (starts) return "<b>Step "+env.step_i+":</b> RL agent sends crew to <b>M"+(i+1)+" ("+m.bearing.replace("Bearing","B")+")</b> - "+rul+". Its learned Q-values ranked this dispatch highest.";
      if (m.busy === 0) return "Step "+env.step_i+": RL agent wants M"+(i+1)+" but the crew is busy - waiting.";
    }
    if (pol === "threshold") return starts ? "<b>Step "+env.step_i+":</b> threshold rule: <b>M"+(i+1)+"</b> dropped below 30% predicted RUL ("+rul+")." : null;
    if (pol === "fixed") return starts ? "<b>Step "+env.step_i+":</b> fixed interval: <b>M"+(i+1)+"</b> is due ("+obs[i][2]+" steps since last fix)." : null;
    return null;
  }

  function stepSide(env, pol, side){
    var obs = env._obs();
    var act = policyAction(pol, env);
    var extra = manualOrders[side];
    if (extra.length){
      extra.forEach(function(i){
        if (act.indexOf(i) < 0 && !obs[i][3]){
          act.push(i);
          logWhy("<b>Step "+env.step_i+":</b> manual order - crew to <b>M"+(i+1)+"</b> (sent by you, not the policy).");
        }
      });
      manualOrders[side] = [];
    }
    if (act.length){
      var msg = whyText(pol, env, obs, act);
      if (msg) logWhy(msg);
    }
    return env.step(act);
  }

  /* ---- early fault / anomaly alerts (feature: early warnings) ---- */
  var alertCount = 0;
  function logAlert(cls, html){
    var log = $("alertlog");
    if (log.firstChild && log.firstChild.textContent.indexOf("No warnings") === 0) log.innerHTML = "";
    var d = document.createElement("div"); d.className = cls; d.innerHTML = html;
    log.insertBefore(d, log.firstChild);
    while (log.children.length > 10) log.removeChild(log.lastChild);
    alertCount++;
    $("alertbadge").textContent = alertCount + " this run";
  }
  function checkAlerts(env, tag){
    if (!env.alertHist){ env.alertHist = [[],[],[],[],[]]; env.alertFired = {}; env.alertRing = [null,null,null,null,null]; env.prevSince = [0,0,0,0,0]; }
    var obs = env._obs();
    for (var i=0;i<obs.length;i++){
      var o = obs[i], h = env.alertHist[i];
      if (o[2] < env.prevSince[i]){ env.alertFired[i] = {}; h.length = 0; }  // machine was replaced: reset its alert memory
      env.prevSince[i] = o[2];
      h.push(o[0]); if (h.length > 21) h.shift();
      env.alertRing[i] = null;
      if (o[3]) continue;  // busy: mid fix/repair, no alert
      var fired = env.alertFired[i], risk = (1-o[0]) + o[1];
      if (risk > 0.55){
        env.alertRing[i] = "red";
        if (!fired.risk){
          fired.risk = true;
          logAlert("red", "<b>Step "+env.step_i+" ("+tag+"):</b> <b>M"+(i+1)+"</b> risk is high - predicted RUL "+Math.round(o[0]*100)+"% +- "+Math.round(o[1]*100)+"% (risk "+Math.round(risk*100)+"%). Failure is close; the crew should go now.");
        }
      } else {
        if (h.length === 21 && h[0] - o[0] > 0.12){
          env.alertRing[i] = "amber";
          if (!fired.drop){
            fired.drop = true;
            logAlert("amber", "<b>Step "+env.step_i+" ("+tag+"):</b> <b>M"+(i+1)+"</b>'s predicted RUL dropped "+Math.round((h[0]-o[0])*100)+"% in 20 ticks - its wear is accelerating faster than a normal curve. Watch it.");
          }
        }
        if (o[1] > 0.10){
          env.alertRing[i] = env.alertRing[i] || "amber";
          if (!fired.unc){
            fired.unc = true;
            logAlert("amber", "<b>Step "+env.step_i+" ("+tag+"):</b> the twin is unusually unsure about <b>M"+(i+1)+"</b> (+-"+Math.round(o[1]*200)+"%). Uncertainty this high often comes just before a fast drop.");
          }
        }
      }
    }
  }

  function tick(){
    if (!doneA){ var rA = stepSide(envA, $("polA").value, "A"); doneA = rA[1]; checkAlerts(envA, "left"); }
    if (!doneB){ var rB = stepSide(envB, $("polB").value, "B"); doneB = rB[1]; checkAlerts(envB, "right"); }
    drawFactory("facA", envA); drawFactory("facB", envB);
    counters("ctrA", envA); counters("ctrB", envB);
    drawTwin();
    if (inspectSel) drawInspector();
    $("stepctr").textContent = "step "+Math.max(envA.step_i, envB.step_i)+" / "+HORIZON;
    if (doneA && doneB){
      pause();
      var cA = envA.totalCost(), cB = envB.totalCost();
      var nA = POLICY_NAMES[$("polA").value], nB = POLICY_NAMES[$("polB").value];
      var v = $("verdict");
      v.style.display = "block";
      v.style.background = cB <= cA ? "#38a169" : "#c53030";
      var lead = cB < cA ? nB+" saves "+fmt(cA-cB)+" vs "+nA : (cB > cA ? nA+" saves "+fmt(cB-cA)+" vs "+nB : "exact tie");
      v.textContent = "FINAL over "+HORIZON+" steps:  "+nA+" "+fmt(cA)+" ("+envA.stats.failures+" failures)   vs   "+nB+" "+fmt(cB)+" ("+envB.stats.failures+" failures)   ->   "+lead;
    }
  }

  function play(){
    if (timer || (doneA && doneB)) return;
    timer = setInterval(tick, BASE_TICK / parseFloat($("speed").value));
    $("play").classList.remove("primary"); $("pause").classList.add("primary");
  }
  function pause(){
    if (timer){ clearInterval(timer); timer = null; }
    $("pause").classList.remove("primary"); $("play").classList.add("primary");
  }
  function reset(){
    pause();
    var setups = [];
    for (var i=0;i<N_MACHINES;i++){
      var fa = $("fa"+i).value.trim();
      setups.push({ bearing: $("br"+i).value,
                    scale: parseFloat($("ws"+i).value),
                    failAt: fa === "" ? null : Math.max(0, Math.min(HORIZON-1, parseInt(fa,10)||0)) });
    }
    envA = new Env(PAYLOAD, SEED, parseInt($("crews").value,10), parseFloat($("cfail").value));
    envB = new Env(PAYLOAD, SEED, parseInt($("crews").value,10), parseFloat($("cfail").value));
    envA.machines = setups.map(function(s){ return envA._newMachine(s); });
    envB.machines = setups.map(function(s){ return envB._newMachine(s); });
    doneA = doneB = false;
    $("verdict").style.display = "none";
    $("whylog").innerHTML = "<div>No dispatches yet. Press Play.</div>";
    alertCount = 0; $("alertbadge").textContent = "";
    $("alertlog").innerHTML = "<div class=\"hint\">No warnings yet. The twin watches all 10 machines (both panels) every tick.</div>";
    drawFactory("facA", envA); drawFactory("facB", envB);
    counters("ctrA", envA); counters("ctrB", envB);
    drawTwin();
    $("stepctr").textContent = "step 0 / "+HORIZON;
  }

  function buildSetup(){
    var r = Mulberry32(SEED), defaults = [];
    for (var i=0;i<N_MACHINES;i++) defaults.push(PAYLOAD.bearings[Math.floor(r()*PAYLOAD.bearings.length)]);
    var rows = "";
    for (i=0;i<N_MACHINES;i++){
      var opts = PAYLOAD.bearings.map(function(b){
        return "<option value=\""+b+"\""+(b===defaults[i]?" selected":"")+">"+b+"</option>";
      }).join("");
      rows += "<tr><td><b>M"+(i+1)+"</b></td><td><select id=\"br"+i+"\">"+opts+"</select></td>"+
              "<td><input id=\"ws"+i+"\" type=\"range\" min=\"0.5\" max=\"2\" step=\"0.1\" value=\"1\" style=\"width:110px\" oninput=\"document.getElementById('wsv"+i+"').textContent=this.value+'x'\"><span id=\"wsv"+i+"\">1x</span></td>"+
              "<td><input id=\"fa"+i+"\" type=\"number\" min=\"0\" max=\"249\" placeholder=\"never\" style=\"width:70px\"></td></tr>";
    }
    $("setuprows").innerHTML = rows;
    var wopts = "";
    for (i=0;i<N_MACHINES;i++) wopts += "<option value=\""+i+"\">M"+(i+1)+"</option>";
    $("watch").innerHTML = wopts;
    var popts = "";
    Object.keys(POLICY_NAMES).forEach(function(k){
      popts += "<option value=\""+k+"\""+(k==="rl" && !RLW ? " disabled" : "")+">"+POLICY_NAMES[k]+"</option>";
    });
    $("polA").innerHTML = popts; $("polB").innerHTML = popts;
    $("polA").value = "rtf"; $("polB").value = "sched";
  }

  /* ---- machine inspector: click a machine, see what the twin and the RL agent think ---- */
  var inspectSel = null;  // {side:'A'|'B', i:0..4}

  function drawInspector(){
    var box = $("inspect");
    if (!inspectSel){ box.style.display = "none"; return; }
    var env = inspectSel.side === "A" ? envA : envB;
    var pol = POLICY_NAMES[$(inspectSel.side === "A" ? "polA" : "polB").value];
    var i = inspectSel.i, m = env.machines[i], o = env._obs()[i];
    var risk = (1-o[0]) + o[1];
    var gate = env.gate;
    var html = "<b>M"+(i+1)+"</b> on the <b>"+(inspectSel.side==="A"?"left":"right")+"</b> panel (policy: "+pol+")<br>" +
      "Replays real bearing <b>"+m.bearing+"</b> &middot; true health <b>"+Math.round((1-Math.min(m.p,1))*100)+"%</b> (we know this only because it is a replay)<br>" +
      "Twin says: predicted RUL <b>"+Math.round(o[0]*100)+"% +- "+Math.round(o[1]*100)+"%</b>, last fixed "+o[2]+" ticks ago, status "+(m.busy>0 ? (m.maint?"being fixed":"failed, under repair") : "running")+"<br>" +
      "Risk score = (100% - RUL) + uncertainty = <b>"+Math.round(risk*100)+"%</b>; the scheduler acts above its gate of "+Math.round(gate*100)+"% -> <b>"+(risk>gate?"OVER the gate: it wants the crew now.":"under the gate: it waits.")+"</b>";
    if (RLW){
      var q = rlForward(rlState(env));
      var order = q.map(function(v,a){return {a:a,v:v};}).sort(function(x,y){return y.v-x.v;});
      var names = ["idle","crew M1","crew M2","crew M3","crew M4","crew M5"];
      html += "<br>RL agent's current ranking here: <span class=\"qv\">" + order.slice(0,3).map(function(e,k){
        var illegal = e.a>0 && env.machines[e.a-1].busy!==0;
        return (k+1)+". "+names[e.a]+" (Q="+e.v.toFixed(2)+")"+(illegal?" [not legal now]":"");
      }).join(" &nbsp; ") + "</span>";
    }
    html += "<br><button id=\"ins_crew\">Send crew here</button><button id=\"ins_break\">Force failure now</button><span class=\"hint\"> the twin view now follows this machine</span>";
    $("inspectbody").innerHTML = html;
    box.style.display = "block";
    $("ins_crew").onclick = function(){
      manualOrders[inspectSel.side].push(i);
      chatSay("bot", "<b>control room:</b> Order queued: crew to <b>M"+(i+1)+"</b> on the "+(inspectSel.side==="A"?"left":"right")+" panel next tick.");
    };
    $("ins_break").onclick = function(){
      var mm = env.machines[i];
      if (mm.busy === 0){ mm.p = 1.0; chatSay("bot", "<b>control room:</b> <b>M"+(i+1)+"</b> on the "+(inspectSel.side==="A"?"left":"right")+" panel just failed (forced)."); }
      else chatSay("bot", "<b>control room:</b> M"+(i+1)+" is already down.");
    };
  }

  function canvasClick(ev, side){
    var cv = ev.target, rect = cv.getBoundingClientRect();
    var x = (ev.clientX - rect.left) * (cv.width / rect.width);
    var y = (ev.clientY - rect.top) * (cv.height / rect.height);
    for (var i=0;i<N_MACHINES;i++){
      var mx = 55 + i*90, my = 100;
      if ((x-mx)*(x-mx) + (y-my)*(y-my) <= 42*42){
        inspectSel = {side: side, i: i};
        if (side === "B"){ $("watch").value = String(i); }
        drawInspector(); drawTwin();
        return;
      }
    }
  }

  /* ---- live phone-sensor machine (demo): real vibration -> health estimate ---- */
  var live = { on:false, health:100, vib:0, samples:[], base:null, fixing:0, flagged:null };
  function liveState(){
    if (live.fixing > 0) return ["being repaired - crew on site", "#2878b8"];
    var h = live.health;
    return h > 60 ? ["healthy", "#2ca02c"] :
           h > 30 ? ["watch - wear accelerating", "#d69e2e"] :
           h > 0  ? ["ACT - the scheduler would dispatch the crew now", "#c53030"] :
                    ["FAILED - unplanned breakdown", "#c53030"];
  }
  $("liveconnect").onclick = function(){
    var start = function(){
      if (live.on) return;
      window.addEventListener("devicemotion", function(e){
        var a = e.accelerationIncludingGravity;
        if (!a || a.x == null) a = e.acceleration;
        if (!a || a.x == null) return;
        var m = Math.sqrt(a.x*a.x + a.y*a.y + a.z*a.z);
        live.base = (live.base == null) ? m : live.base + (m - live.base) * 0.02;
        live.samples.push(m - live.base);
      });
      live.on = true;
      $("liveconnect").style.display = "none";
      $("livedash").style.display = "block";
      $("livestatus").textContent = "listening - rest the phone on the machine (or hold it and shake to simulate a fault)";
    };
    if (typeof DeviceMotionEvent !== "undefined" && typeof DeviceMotionEvent.requestPermission === "function"){
      DeviceMotionEvent.requestPermission().then(function(p){
        if (p === "granted") start(); else $("livestatus").textContent = "sensor permission was denied - allow motion access in your browser settings and tap again";
      }).catch(function(){ $("livestatus").textContent = "sensor permission failed - Chrome on Android is the reliable path"; });
    } else if ("DeviceMotionEvent" in window){ start(); }
    else $("livestatus").textContent = "no motion sensor on this device - open this page on a phone (Chrome on Android works best)";
  };
  $("livefix").onclick = function(){
    if (!live.on || live.fixing > 0 || live.health > 60) return;
    live.fixing = 3; live.flagged = null;
  };
  setInterval(function(){
    if (!live.on) return;
    var s = live.samples; live.samples = [];
    if (s.length){
      var rms = Math.sqrt(s.reduce(function(t,x){ return t + x*x; }, 0) / s.length);
      live.vib = live.vib * 0.5 + rms * 0.5;
    } else if (live.vib === 0){
      $("livestatus").textContent = "connected, waiting for sensor data - if the number never moves, this device has no motion sensor";
    }
    if (live.fixing > 0){
      live.fixing -= 0.5;
      if (live.fixing <= 0){ live.health = 100; live.flagged = null; }
    } else {
      var wear = Math.max(0, live.vib - 0.35) * 1.8;
      live.health = Math.max(0, live.health - wear * 0.5);
    }
    var st = liveState();
    $("livebar").style.width = Math.round(live.health) + "%";
    $("livebar").style.background = st[1];
    $("livesay").textContent = st[0];
    $("livevib").textContent = live.vib.toFixed(2);
    $("liverul").textContent = Math.round(live.health) + "%";
    if (live.fixing <= 0 && live.health <= 30 && live.health > 0 && live.flagged !== "low"){
      live.flagged = "low";
      logAlert("red", "<b>LIVE phone machine:</b> health " + Math.round(live.health) + "%, vibration " + live.vib.toFixed(2) + " m/s&sup2; - risk bid would pass the gate, the crew should go now.");
    }
    if (live.fixing <= 0 && live.health <= 0 && live.flagged !== "fail"){
      live.flagged = "fail";
      logAlert("red", "<b>LIVE phone machine FAILED</b> after sustained high vibration - the expensive unplanned case.");
    }
  }, 500);

  /* ---- control-room chat: rule-based intents, fully offline ---- */
  var manualOrders = { A: [], B: [] };  // machine indices queued by chat/click, applied each tick

  function chatSay(cls, html){
    var log = $("chatlog");
    var d = document.createElement("div"); d.className = "msg " + cls; d.innerHTML = html;
    log.appendChild(d);
    log.scrollTop = log.scrollHeight;
    while (log.children.length > 40) log.removeChild(log.firstChild);
  }

  function machineNum(text){
    var m = text.match(/m(?:achine)?\s*#?\s*([1-5])\b/) || text.match(/\b([1-5])\b/);
    return m ? parseInt(m[1], 10) - 1 : -1;
  }

  function chatCommand(raw){
    var t = raw.toLowerCase().trim();
    var mi = machineNum(t);
    if (/\b(break|fail|kill|crash|inject)\b/.test(t) && /mach|m[1-5]\b|[1-5]/.test(t)){
      if (mi < 0) return "Which machine? Say for example <b>break machine 3</b>.";
      [envA, envB].forEach(function(env){
        var m = env.machines[mi];
        if (m.busy === 0){ m.p = 1.0; }
      });
      return "Done - <b>M"+(mi+1)+"</b> just failed on both panels (its wear jumped to 100%). Watch the policies react differently.";
    }
    if (/send|dispatch|fix|repair|maintain|crew/.test(t) && /mach|m[1-5]\b|crew/.test(t) && mi >= 0){
      manualOrders.A.push(mi); manualOrders.B.push(mi);
      return "Order queued: crew to <b>M"+(mi+1)+"</b> on both panels at the next tick (if a crew is free and the machine isn't already down).";
    }
    if (/switch|use|change|set/.test(t) && /policy|agent|sched|rl|threshold|fixed|run.?to.?fail/.test(t)){
      var target = /\brl\b|reinforce|learned|learn/.test(t) ? "rl"
        : /sched|agentic|twin/.test(t) ? "sched"
        : /threshold/.test(t) ? "threshold"
        : /fixed|interval/.test(t) ? "fixed"
        : /run.?to.?fail|rtf|nothing/.test(t) ? "rtf" : null;
      if (!target) return "Which policy? I know: <b>run to failure</b>, <b>fixed interval</b>, <b>threshold</b>, <b>twin scheduler</b>, <b>RL agent</b>.";
      var side = /left/.test(t) ? "polA" : "polB";
      $(side).value = target;
      return "Switched the <b>"+(side==="polA"?"left":"right")+"</b> panel to <b>"+POLICY_NAMES[target]+"</b>. Applies from the next tick - compare the costs when the run ends.";
    }
    if (/\b(play|start|run|go|resume)\b/.test(t) && !/policy|agent/.test(t)){ play(); return "Running. Say <b>pause</b> to freeze it."; }
    if (/\b(pause|stop|freeze|halt|wait)\b/.test(t)){ pause(); return "Paused. Say <b>play</b> to continue."; }
    if (/\b(reset|restart|again)\b/.test(t)){ reset(); return "Reset - same factory, fresh run. Press Play."; }
    if (/fast|speed/.test(t)){
      $("speed").value = 4; $("speed").oninput();
      return "Speed set to 4x.";
    }
    if (/slow/.test(t)){ $("speed").value = 0.5; $("speed").oninput(); return "Slowed to 0.5x."; }
    return null;
  }

  function chatAnswer(raw){
    var t = raw.toLowerCase().trim();
    var mi = machineNum(t);
    if (/who (is|are)|your name|made you/.test(t))
      return "I'm the control-room assistant built into this dashboard - a small rule-based bot, no cloud, no API key. I understand a fixed set of commands and questions about the project.";
    if (/what is (a |the )?(digital )?twin|digital twin/.test(t))
      return "A <b>digital twin</b> is a computer model that mirrors each real machine. Here, a neural network was trained on real vibration data from 17 FEMTO/PRONOSTIA bearings, so for each machine it predicts the remaining useful life (RUL) plus how uncertain it is. The factory simulator then replays those real failure curves while the twin watches - exactly like the demo on the left.";
    if (/rul|remaining useful life/.test(t))
      return "<b>RUL</b> = remaining useful life: how much life a machine has left, as a fraction (100% = new, 0% = failed). The blue line in the twin view is the twin's prediction, the grey dashes are the truth (we see it only because this is a replay), and the shaded band is the twin's uncertainty.";
    if (/which policy|best policy|who.*win|compare/.test(t))
      return "Honest answer from 60 fresh test runs per policy: <b>fixed interval</b> (fix every 60 steps) is cheapest at 6,750 with zero failures - with 5 machines and cheap fixes, being generous with maintenance wins. The <b>twin scheduler</b> is the best condition-based policy (11,300). The <b>RL agent</b> (14,100) beats doing nothing (15,000) but not the scheduler. That's a real research finding, not a bug.";
    if (/how.*(rl|agent).*(train|learn|work)|train.*(rl|agent)|reinforcement/.test(t))
      return "The <b>RL agent</b> is a small deep Q-network: 23 inputs (each machine's predicted RUL, uncertainty, age, busy flag, plus crew/cost context), 6 actions (idle, or send the crew to one machine). It played 1,200 simulated factories with random settings, getting rewarded for low cost, and its per-episode cost fell from ~38k to ~15k. It only ever saw the twin's predictions, never the truth.";
    if (/why.*(crew|dispatch|send)|last (decision|action|dispatch)/.test(t)){
      var last = $("whylog").firstChild;
      return last ? "Latest dispatch: " + last.textContent : "No dispatches yet this run.";
    }
    if (/what.*(data|dataset)|femto|pronostia|bearing/.test(t) && !mi)
      return "The twin was trained on the <b>FEMTO/PRONOSTIA</b> dataset: real vibration recordings of 17 bearings run to failure. Features are cached in data/features.csv, and every machine here replays one of those real failure curves.";
    if (/cost|expensive|slider/.test(t))
      return "Costs: a failure costs the <b>failure cost</b> slider value (default 1000), a planned fix costs 200, and every tick a machine is down costs 50. The verdict bar at the end totals each panel. Move the sliders mid-run to test what-ifs.";
    if (/crew/.test(t))
      return "Crews do the fixing. One crew handles one machine at a time; a fix takes 5 ticks, a failure repair takes 10. Use the <b>crews</b> slider (1-3) or say <b>send crew to M2</b>.";
    if (/uncertain|shaded|band|std/.test(t))
      return "The shaded band is the twin's uncertainty (2 standard deviations). The twin scheduler adds the uncertainty to its risk score, so it fixes early exactly when the twin is unsure - that's the 'agentic' part.";
    if (/alert|warning|anomal|trouble|problem|wrong/.test(t)){
      var lastA = $("alertlog").firstChild;
      var txt = lastA ? lastA.textContent : "";
      if (!txt || txt.indexOf("No warnings") === 0)
        return "No warnings right now. I flag three kinds of early trouble: accelerating wear (predicted RUL dropping fast), spiking uncertainty, and high failure risk - amber means watch, red means act.";
      return "Latest warning: " + txt;
    }
    if (/ai mode|gemini|grok|llm|api key|smart/.test(t))
      return "Pick <b>Gemini AI</b> or <b>Grok AI</b> in the brain selector above, paste your own API key, and my answers come from the real model with live dashboard state. The key stays in this tab's memory only - it is never saved or sent anywhere except the provider. If the AI call fails for any reason, the offline rule bot answers instead, so the demo never breaks.";
    if (/live machine|phone|sensor/.test(t))
      return live.on ? "The live phone-sensor machine is at <b>" + Math.round(live.health) + "% health</b>, vibration " + live.vib.toFixed(2) + " m/s&sup2;. " + (live.fixing > 0 ? "The crew is on it." : live.health <= 30 ? "The twin scheduler would send the crew now." : "No crew needed yet.") : "No live sensor connected yet. On a phone, tap <b>connect phone sensor</b> in the Live machine panel up top.";
    if (/help|what can you|commands/.test(t))
      return "I can <b>answer questions</b> (twin, RUL, policies, RL training, data, costs) and <b>take orders</b>: \"break machine 3\", \"send crew to M2\", \"switch to RL agent\", \"use threshold on the left\", \"pause\", \"play\", \"reset\", \"go faster\".";
    return "I'm a simple rule-based bot and didn't catch that. Try one of the suggestion chips, or say <b>help</b> to see what I understand.";
  }

  /* ---- optional LLM AI mode: key pasted at runtime, never stored ---- */
  var aiProvider = "rule", aiKey = null;
  var aiSession = 0;  /* bumped on provider/key change so in-flight AI calls cancel */

  function stateSnapshot(){
    function brief(env, side, sel){
      var obs = env._obs();
      return side + " panel (policy " + POLICY_NAMES[$(sel).value] + ", step " + env.step_i + "/" + HORIZON + ", cost " + Math.round(env.totalCost()) + "): " +
        env.machines.map(function(m,i){
          return "M"+(i+1)+" true-health "+Math.round((1-Math.min(m.p,1))*100)+"%, twin RUL "+Math.round(obs[i][0]*100)+"+-"+Math.round(obs[i][1]*100)+"%"+(m.busy>0 ? (m.maint?" [being fixed]":" [failed, being repaired]") : "");
        }).join("; ");
    }
    var s = brief(envA, "Left", "polA") + "\n" + brief(envB, "Right", "polB");
    if (live.on) s += "\nLive phone-sensor machine: health " + Math.round(live.health) + "%, vibration " + live.vib.toFixed(2) + " m/s^2" + (live.fixing > 0 ? " (being repaired)" : "");
    return s;
  }

  function askLLM(question){
    var provider = aiProvider, key = aiKey, session = aiSession;
    var stale = function(){ return session !== aiSession; };
    var sys = "You are the control-room assistant inside a student's digital-twin factory dashboard demo. " +
      "Five machines replay real FEMTO/PRONOSTIA bearing failures; a neural twin predicts each machine's remaining useful life (RUL) with uncertainty. " +
      "Maintenance policies available: run-to-failure, fixed 60-step interval, threshold (RUL<30%), twin scheduler (acts when (1-RUL)+uncertainty exceeds its gate), and a DQN reinforcement-learning agent trained on the simulator. " +
      "Honest measured results over 60 fresh test runs: fixed interval cheapest (6,750 cost, 0 failures), twin scheduler best condition-based (about 11,300), threshold about 12,700, RL agent about 14,100, run-to-failure worst (15,000). " +
      "Answer in 2-4 short, plain sentences a student could say aloud in class. If asked to do something to the dashboard, say the rule bot handles commands. Live state right now:\n" + stateSnapshot();
    /* Current model ids (checked against Google's live docs Dec 3, 2026:
       gemini-2.0-flash was shut down June 1, 2026 -> HTTP 404).
       On a 400/404 (bad request or retired model), fall through to the next id
       and show Google's own error.message so the cause is visible in the chat. */
    var GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"];
    var GROK_MODELS = ["grok-3-mini", "grok-3"];
    if (provider === "gemini"){
      var geminiTry = function(i, attempt){
        if (stale()) return Promise.reject(new Error("cancelled"));
        return fetch("https://generativelanguage.googleapis.com/v1beta/models/" + GEMINI_MODELS[i] + ":generateContent", {
          method: "POST",
          headers: {"Content-Type": "application/json", "x-goog-api-key": key},
          body: JSON.stringify({systemInstruction: {parts: [{text: sys}]}, contents: [{role: "user", parts: [{text: question}]}]})
        }).then(function(r){
          if (r.ok) return r.json();
          return r.json().catch(function(){ return null; }).then(function(b){
            var msg = (b && b.error && b.error.message) ? b.error.message : r.statusText;
            var busy = (r.status === 429 || r.status === 503);
            if (busy && attempt < 1)
              return new Promise(function(res){ setTimeout(res, 2500); }).then(function(){ if (stale()) throw new Error("cancelled"); return geminiTry(i, attempt + 1); });
            if ((busy || r.status === 400 || r.status === 404) && i + 1 < GEMINI_MODELS.length) return geminiTry(i + 1, 0);
            throw new Error("Gemini HTTP " + r.status + " (" + GEMINI_MODELS[i] + "): " + msg);
          });
        });
      };
      return geminiTry(0, 0)
        .then(function(d){
          var c = d && d.candidates && d.candidates[0];
          if (!c || !c.content || !c.content.parts){
            var why = (d && d.promptFeedback && d.promptFeedback.blockReason) || (c && c.finishReason) || "empty response";
            throw new Error("Gemini: no answer (" + why + ")");
          }
          return c.content.parts.map(function(p){return p.text;}).join("");
        });
    }
    var grokTry = function(i, attempt){
      if (stale()) return Promise.reject(new Error("cancelled"));
      return fetch("https://api.x.ai/v1/chat/completions", {
        method: "POST",
        headers: {"Content-Type": "application/json", "Authorization": "Bearer " + key},
        body: JSON.stringify({model: GROK_MODELS[i], messages: [{role: "system", content: sys}, {role: "user", content: question}]})
      }).then(function(r){
        if (r.ok) return r.json();
        return r.json().catch(function(){ return null; }).then(function(b){
          var msg = (b && b.error && b.error.message) ? b.error.message : r.statusText;
          var busy = (r.status === 429 || r.status === 503);
          if (busy && attempt < 1)
            return new Promise(function(res){ setTimeout(res, 2500); }).then(function(){ if (stale()) throw new Error("cancelled"); return grokTry(i, attempt + 1); });
          if ((busy || r.status === 400 || r.status === 404) && i + 1 < GROK_MODELS.length) return grokTry(i + 1, 0);
          throw new Error("Grok HTTP " + r.status + " (" + GROK_MODELS[i] + "): " + msg);
        });
      });
    };
    return grokTry(0, 0)
      .then(function(d){
        var ch = d && d.choices && d.choices[0];
        if (!ch || !ch.message || ch.message.content == null) throw new Error("Grok: no answer (empty response)");
        return ch.message.content;
      });
  }

  function chatSend(text){
    text = (text || $("chatin").value).trim();
    if (!text) return;
    chatSay("user", "<b>you:</b> " + text.replace(/</g,"&lt;"));
    $("chatin").value = "";
    var cmd = chatCommand(text);
    if (cmd){ chatSay("bot", "<b>control room:</b> " + cmd); return; }
    if (aiProvider !== "rule" && aiKey){
      var log = $("chatlog");
      var provider = aiProvider, session = aiSession;
      var thinking = document.createElement("div");
      thinking.className = "msg bot";
      thinking.innerHTML = "<b>control room (" + provider + "):</b> thinking...";
      log.appendChild(thinking); log.scrollTop = log.scrollHeight;
      askLLM(text).then(function(ans){
        if (session !== aiSession) return;
        thinking.innerHTML = "<b>control room (" + provider + "):</b> " + ans.replace(/</g,"&lt;").replace(/\*\*(.*?)\*\*/g, "<b>$1</b>").replace(/\n/g, "<br>");
        log.scrollTop = log.scrollHeight;
      }).catch(function(err){
        if (session !== aiSession) return;
        thinking.innerHTML = "<b>control room:</b> <span class=\"hint\"></span><br>" + chatAnswer(text);
        thinking.querySelector(".hint").textContent = "(AI unavailable: " + err.message + " - rule bot answered)";
        log.scrollTop = log.scrollHeight;
      });
      return;
    }
    chatSay("bot", "<b>control room:</b> " + chatAnswer(text));
  }

  $("aimode").onchange = function(){
    aiProvider = this.value;
    aiSession++;
    $("aikeyrow").style.display = aiProvider === "rule" ? "none" : "inline";
    $("aistatus").textContent = aiProvider === "rule" ? "" : (aiKey ? "key set (this tab only)" : "no key yet - rule bot keeps answering until you set one");
  };
  $("aikeyset").onclick = function(){
    var k = $("aikey").value.trim();
    if (k){ aiKey = k; aiSession++; $("aikey").value = ""; $("aistatus").textContent = "key set (this tab only, never saved)"; }
  };

  var CHIPS = ["which policy is best?", "what is a digital twin?", "how was the RL agent trained?", "break machine 3", "send crew to M2", "switch to RL agent", "help"];
  $("chips").innerHTML = CHIPS.map(function(c){ return "<button type=\"button\">"+c+"</button>"; }).join("");
  Array.from($("chips").children).forEach(function(b){ b.onclick = function(){ chatSend(b.textContent); }; });
  $("chatsend").onclick = function(){ chatSend(); };
  $("chatin").onkeydown = function(e){ if (e.key === "Enter") chatSend(); };

  $("play").onclick = play;
  $("pause").onclick = pause;
  $("reset").onclick = reset;
  $("speed").oninput = function(){
    $("speedv").textContent = this.value+"x";
    if (timer){ clearInterval(timer); timer = setInterval(tick, BASE_TICK / parseFloat(this.value)); }
  };
  $("cfail").oninput = function(){
    $("cfailv").textContent = this.value;
    if (envA){ envA.costFail = parseFloat(this.value); envB.costFail = parseFloat(this.value); }
  };
  $("crews").oninput = function(){
    $("crewsv").textContent = this.value;
    if (envA){ envA.crews = parseInt(this.value,10); envB.crews = parseInt(this.value,10); }
  };
  $("watch").onchange = drawTwin;
  $("facA").onclick = function(ev){ canvasClick(ev, "A"); };
  $("facB").onclick = function(ev){ canvasClick(ev, "B"); };

  $("preset").onchange = function(){
    var v = this.value;
    for (var i=0;i<N_MACHINES;i++){
      $("ws"+i).value = v === "aging" ? "1.6" : (v === "bad" && i === 2 ? "2" : "1");
      $("wsv"+i).textContent = $("ws"+i).value + "x";
      $("fa"+i).value = (v === "bad" && i === 2) ? "120" : "";
    }
    if (v === "pricey"){ $("cfail").value = 3000; $("cfailv").textContent = "3000"; }
    else { $("cfail").value = 1000; $("cfailv").textContent = "1000"; }
    reset();
  };

  buildSetup();
  reset();
})();
</script>
</body>
</html>
'''

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "twin"
    if what == "twin":
        demo_twin(sys.argv[2] if len(sys.argv) > 2 else "Bearing1_4")
    elif what == "dashboard":
        demo_dashboard()
    elif what == "movie":
        secs = next((float(a) for a in sys.argv[2:] if a.replace(".", "", 1).isdigit()), 50.0)
        demo_movie(preview="--preview" in sys.argv, target_seconds=secs)
    else:
        demo_factory()


