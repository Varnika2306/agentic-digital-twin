"""Compute per-mode ensemble predictions for all bearings + test metrics. Usage: finalize_twins.py <mode>"""
import numpy as np, pandas as pd, torch, torch.nn as nn, os, sys, json

torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root, one level up from this file
mode = sys.argv[1]
W = 30; SEEDS = [0,1,2,3,4]
TEST = ["Bearing1_4","Bearing2_5","Bearing3_2"]

FEAT = [c for c in pd.read_csv(f"{ROOT}/data/features.csv", nrows=1).columns if c.startswith(("h_","v_"))]
df = pd.read_csv(f"{ROOT}/data/features.csv")
df["cond"] = df["bearing"].str.extract(r"Bearing(\d)_")[0]
df = df.sort_values(["bearing","t"]).reset_index(drop=True)
tr_mask = ~df["bearing"].isin(TEST)
cond_life = df[tr_mask].groupby("cond")["t"].max().to_dict()
scalers = {c:(g[FEAT].mean().values, g[FEAT].std().values+1e-9) for c,g in df[tr_mask].groupby("cond")}

class Twin(nn.Module):
    def __init__(self, nfeat, ncond=3):
        super().__init__()
        self.gru = nn.GRU(nfeat, 32, 2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(32,16), nn.ReLU(), nn.Linear(16,1))
        self.logk = nn.Parameter(torch.zeros(ncond))
        self.mix = nn.Parameter(torch.tensor(0.0))
    def gru_out(self, x):
        out,_ = self.gru(x); return torch.sigmoid(self.head(out).squeeze(-1))
    def curve(self, cond, that):
        k = torch.nn.functional.softplus(self.logk)[cond]
        return torch.exp(-k.unsqueeze(1)*that)

ens = []
for s in SEEDS:
    m = Twin(len(FEAT)); m.load_state_dict(torch.load(f"{ROOT}/results/models/twin_{mode}_seed{s}.pt")); m.eval()
    ens.append(m)

def predict_bearing(b):
    g = df[df.bearing==b]; mu,sd = scalers[g["cond"].iloc[0]]
    X = ((g[FEAT].values-mu)/sd).astype(np.float32)
    y = g["rul_pct"].values.astype(np.float32)
    that = np.clip(g["t"].values/(cond_life[g["cond"].iloc[0]]+1e-9),0,1.2).astype(np.float32)
    c = int(g["cond"].iloc[0])-1
    if len(X) < W: return None
    xs = np.stack([X[i-W:i] for i in range(W, len(X)+1)])
    ths = np.stack([that[i-W:i] for i in range(W, len(X)+1)])
    ys = y[W-1:]
    P = []
    with torch.no_grad():
        for m in ens:
            out = []
            for i in range(0, len(xs), 512):
                xb = torch.tensor(xs[i:i+512]); thb = torch.tensor(ths[i:i+512])
                cb = torch.tensor([c]*len(xb))
                gr = m.gru_out(xb)
                if mode=="hybrid":
                    a = torch.sigmoid(m.mix); gr = a*gr+(1-a)*m.curve(cb,thb)
                out.append(gr[:, -1].numpy())
            P.append(np.concatenate(out))
    P = np.stack(P)
    return ys, P.mean(0), P.std(0)

def phm_score(err):
    Er = err*100.0
    return np.where(Er<=0, np.exp(-np.log(0.5)*(Er/5))-1, np.exp(np.log(0.5)*(Er/13))-1)

store, metrics = {}, {}
for b in df.bearing.unique():
    r = predict_bearing(b)
    if r is None: continue
    ys, mean, sd = r
    store[f"{b}__true"] = ys; store[f"{b}__mean"] = mean; store[f"{b}__std"] = sd
    if b in TEST:
        metrics[b] = {"rmse": round(float(np.sqrt(np.mean((mean-ys)**2))),4),
                      "phm_score": round(float(np.mean(phm_score(mean-ys))),4)}
    print(mode, b, "ok", flush=True)
np.savez_compressed(f"{ROOT}/results/predictions_{mode}.npz", **store)
mfile = f"{ROOT}/results/metrics_{mode}.json"
json.dump({"per_bearing": metrics,
           "rmse_mean": round(float(np.mean([v["rmse"] for v in metrics.values()])),4),
           "phm_mean": round(float(np.mean([v["phm_score"] for v in metrics.values()])),4)},
          open(mfile,"w"), indent=2)
print(json.dumps(json.load(open(mfile)), indent=1))
