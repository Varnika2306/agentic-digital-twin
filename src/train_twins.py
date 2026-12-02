"""Steps 3-5: GRU twin - baseline / physics-informed / hybrid, 5-seed ensembles, uncertainty.
Outputs: results/twin_metrics.json, results/predictions.npz, results/models/*.pt,
         results/fig_rul_prediction.png, results/fig_twin_ablation.png
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, json, os, time
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root, one level up from this file
FEAT = [c for c in pd.read_csv(f"{ROOT}/data/features.csv", nrows=1).columns
        if c.startswith(("h_", "v_"))]
W, SEEDS, EPOCHS, BS = 30, [0,1,2,3,4], 80, 64
TEST_BEARINGS = ["Bearing1_4", "Bearing2_5", "Bearing3_2"]

df = pd.read_csv(f"{ROOT}/data/features.csv")
df["cond"] = df["bearing"].str.extract(r"Bearing(\d)_")[0]
df = df.sort_values(["bearing", "t"]).reset_index(drop=True)
cond_life = df.groupby("cond")["t"].max().to_dict()      # per-condition mean life (train only, below)
train_mask = ~df["bearing"].isin(TEST_BEARINGS)
cond_life = (df[train_mask].groupby("cond")["t"].max()).to_dict()

# per-condition normalization using training bearings only
scalers = {}
for c, g in df[train_mask].groupby("cond"):
    scalers[c] = (g[FEAT].mean().values, g[FEAT].std().values + 1e-9)

def bearing_arrays(b):
    g = df[df.bearing == b]
    mu, sd = scalers[g["cond"].iloc[0]]
    X = ((g[FEAT].values - mu) / sd).astype(np.float32)
    y = g["rul_pct"].values.astype(np.float32)
    tsec = g["t"].values.astype(np.float32)
    that = np.clip(tsec / (cond_life[g["cond"].iloc[0]] + 1e-9), 0, 1.2).astype(np.float32)
    return X, y, that, g["cond"].iloc[0]

def make_windows(X, y, that, stride):
    xs, ys, ys_all, ths = [], [], [], []
    for i in range(W, len(X)+1, stride):
        xs.append(X[i-W:i]); ys.append(y[i-1]); ys_all.append(y[i-W:i]); ths.append(that[i-W:i])
    if not xs:
        return (np.zeros((0, W, X.shape[1]), np.float32), np.zeros(0, np.float32),
                np.zeros((0, W), np.float32), np.zeros((0, W), np.float32))
    return (np.array(xs), np.array(ys), np.array(ys_all), np.array(ths))

train_bearings = [b for b in df.bearing.unique() if b not in TEST_BEARINGS]
trX, trY, trYall, trTH, trC = [], [], [], [], []
for b in train_bearings:
    X, y, that, c = bearing_arrays(b)
    xs, ys, ya, th = make_windows(X, y, that, stride=3)
    trX.append(xs); trY.append(ys); trYall.append(ya); trTH.append(th)
    trC += [int(c)-1] * len(xs)
trX = np.concatenate(trX); trY = np.concatenate(trY)
trYall = np.concatenate(trYall); trTH = np.concatenate(trTH); trC = np.array(trC)
print(f"train windows {trX.shape}, from {len(train_bearings)} bearings")

class Twin(nn.Module):
    def __init__(self, nfeat, ncond=3):
        super().__init__()
        self.gru = nn.GRU(nfeat, 32, 2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
        self.logk = nn.Parameter(torch.zeros(ncond))     # exp prior rate per condition
        self.mix = nn.Parameter(torch.tensor(0.0))       # hybrid mixing logit
    def forward(self, x, cond, that=None, mode="data"):
        out, _ = self.gru(x)
        g = torch.sigmoid(self.head(out).squeeze(-1))    # (B,T) HI per step
        return g, None
    def curve(self, cond, that):
        k = torch.nn.functional.softplus(self.logk)[cond]
        return torch.exp(-k.unsqueeze(1) * that), k

def train_variant(mode, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = Twin(len(FEAT))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    X = torch.tensor(trX); Y = torch.tensor(trY); YA = torch.tensor(trYall)
    TH = torch.tensor(trTH); C = torch.tensor(trC)
    n = len(X); m.train()
    for ep in range(EPOCHS):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, BS):
            idx = perm[i:i+BS]
            xb, yb, yab, thb, cb = X[idx], Y[idx], YA[idx], TH[idx], C[idx]
            g, _ = m(xb, cb)
            curve, k = m.curve(cb, thb)
            if mode == "hybrid":
                a = torch.sigmoid(m.mix)
                pred = a*g + (1-a)*curve
            else:
                pred = g
            loss = ((pred - yab)**2).mean()
            if mode in ("physics", "hybrid"):
                mono = torch.relu(pred[:, 1:] - pred[:, :-1]).mean()
                prior = ((pred - curve)**2).mean()
                loss = loss + 0.2*mono + 0.2*prior
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()*len(idx)
    return m

def predict(m, X, cond, that, mode):
    m.eval()
    with torch.no_grad():
        g, _ = m(torch.tensor(X), torch.tensor([int(cond)-1]*len(X)))
        curve, _ = m.curve(torch.tensor([int(cond)-1]*len(X)), torch.tensor(that))
        if mode == "hybrid":
            a = torch.sigmoid(m.mix)
            pred = a*g + (1-a)*curve
        else:
            pred = g
    return pred[:, -1].numpy()

def phm_score(err_frac):
    # PHM2012-style asymmetric score on RUL fraction error (pred-true); late (overestimate) punished harder
    Er = err_frac*100.0
    return np.where(Er <= 0, np.exp(-np.log(0.5)*(Er/5))-1, np.exp(np.log(0.5)*(Er/13))-1)

modes = ["data", "physics", "hybrid"]
metrics, ensembles = {}, {}
os.makedirs(f"{ROOT}/results/models", exist_ok=True)
for mode in modes:
    t0 = time.time(); ens = []
    for s in SEEDS:
        m = train_variant(mode, s)
        torch.save(m.state_dict(), f"{ROOT}/results/models/twin_{mode}_seed{s}.pt")
        ens.append(m)
    ensembles[mode] = ens
    per_b = {}
    for b in TEST_BEARINGS:
        X, y, that, c = bearing_arrays(b)
        xs, ys, ya, th = make_windows(X, y, that, stride=1)
        preds = np.stack([predict(m, xs, c, th, mode) for m in ens])
        mean = preds.mean(0)
        rmse = float(np.sqrt(np.mean((mean-ys)**2)))
        score = float(np.mean(phm_score(mean-ys)))
        per_b[b] = {"rmse": round(rmse, 4), "phm_score": round(score, 4)}
    metrics[mode] = {"per_bearing": per_b,
                     "rmse_mean": round(float(np.mean([v["rmse"] for v in per_b.values()])), 4),
                     "phm_mean": round(float(np.mean([v["phm_score"] for v in per_b.values()])), 4),
                     "train_sec": round(time.time()-t0, 1)}
    print(mode, metrics[mode], flush=True)

json.dump({"test_bearings": TEST_BEARINGS, "train_bearings": train_bearings,
           "window": W, "modes": metrics}, open(f"{ROOT}/results/twin_metrics.json", "w"), indent=2)

# Full-trajectory predictions for every bearing (sim lookup + figures)
preds_out = {}
for b in df.bearing.unique():
    X, y, that, c = bearing_arrays(b)
    xs, ys, ya, th = make_windows(X, y, that, stride=1)
    for mode in modes:
        P = np.stack([predict(m, xs, c, th, mode) for m in ensembles[mode]])
        preds_out[f"{b}__{mode}_mean"] = P.mean(0); preds_out[f"{b}__{mode}_std"] = P.std(0)
    preds_out[f"{b}__true"] = ys
np.savez_compressed(f"{ROOT}/results/predictions.npz", **preds_out)

# Fig 1: RUL prediction with uncertainty on a test bearing (physics ensemble)
b = "Bearing1_4"
true = preds_out[f"{b}__true"]; mean = preds_out[f"{b}__physics_mean"]; sd = preds_out[f"{b}__physics_std"]
x = np.arange(len(true))
plt.figure(figsize=(7,4))
plt.plot(x, true, "k-", lw=2, label="True RUL fraction")
plt.plot(x, mean, "b-", label="Twin prediction (ensemble mean)")
plt.fill_between(x, mean-2*sd, mean+2*sd, color="b", alpha=0.2, label="Uncertainty (±2σ)")
plt.xlabel("Time step (snapshot index)"); plt.ylabel("RUL fraction of life remaining")
plt.title(f"Physics-informed twin: RUL prediction on unseen {b}")
plt.legend(); plt.tight_layout(); plt.savefig(f"{ROOT}/results/fig_rul_prediction.png", dpi=130); plt.close()

# Fig 2: ablation
plt.figure(figsize=(5.5,4))
names = ["Data-driven", "Physics-informed", "Hybrid"]
vals = [metrics[m]["rmse_mean"] for m in modes]
bars = plt.bar(names, vals, color=["#888", "#2b6cb0", "#38a169"])
for brect, v in zip(bars, vals):
    plt.text(brect.get_x()+brect.get_width()/2, v, f"{v:.4f}", ha="center", va="bottom")
plt.ylabel("RUL RMSE (fraction of life)"); plt.title("Twin ablation: test RMSE (mean over held-out bearings)")
plt.tight_layout(); plt.savefig(f"{ROOT}/results/fig_twin_ablation.png", dpi=130); plt.close()
print("done. figures + predictions saved")
