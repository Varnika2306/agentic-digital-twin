"""Train all 3 variants x 3 seeds for one LOBO fold. Usage: lobo_fold.py <test_bearing>"""
import numpy as np, pandas as pd, torch, torch.nn as nn, os, sys, json, time

torch.set_num_threads(1)
ROOT = os.path.expanduser("~/aiml-project-v2")
test_b = sys.argv[1]
W, SEEDS, EPOCHS, BS, TR_STRIDE = 20, [0,1,2], 30, 128, 6

D = dict(np.load(f"{ROOT}/data/windows_w20.npz"))
cond = json.load(open(f"{ROOT}/data/bearing_cond.json"))
rows = np.load(f"{ROOT}/data/feat_rows.npy")
ridx = pd.read_csv(f"{ROOT}/data/feat_rows_index.csv")

if test_b + "__X" not in D:
    print("no data for", test_b); sys.exit(0)

# per-condition scalers from TRAIN bearings' raw feature rows (excludes test bearing)
tr_mask = ridx.bearing != test_b
scalers = {}
for c, g in ridx[tr_mask].groupby("cond"):
    m = rows[g.index.values]
    scalers[str(c)] = (m.mean(0), m.std(0)+1e-9)

def norm(b, X):
    mu, sd = scalers[cond[b]]
    return (X - mu) / sd

# train windows (subsampled by stride)
trX, trTH, trY, trC = [], [], [], []
for b in cond:
    if b == test_b: continue
    xs = norm(b, D[b+"__X"])[::TR_STRIDE]
    trX.append(xs); trTH.append(D[b+"__th"][::TR_STRIDE])
    trY.append(D[b+"__y"][::TR_STRIDE]); trC += [int(cond[b])-1]*len(xs)
trX = np.concatenate(trX); trTH = np.concatenate(trTH); trY = np.concatenate(trY); trC = np.array(trC)
# window-end supervision targets: y at each step = build from per-step y? we only stored window-end y.
# For sequence losses use that-based targets: reconstruct per-step y from y array directly:
# simpler: store per-step y in prep - instead use end-of-window y for loss and mono penalty on preds only.

teX = norm(test_b, D[test_b+"__X"]); teTH = D[test_b+"__th"]; teY = D[test_b+"__y"]
teC = int(cond[test_b])-1

class Twin(nn.Module):
    def __init__(s, nf):
        super().__init__()
        s.gru = nn.GRU(nf, 24, 1, batch_first=True)
        s.head = nn.Sequential(nn.Linear(24,16), nn.ReLU(), nn.Linear(16,1))
        s.logk = nn.Parameter(torch.zeros(3)); s.mix = nn.Parameter(torch.tensor(0.0))
    def gru_out(s, x):
        o,_ = s.gru(x); return torch.sigmoid(s.head(o).squeeze(-1))
    def curve(s, c, th):
        k = torch.nn.functional.softplus(s.logk)[c]
        return torch.exp(-k.unsqueeze(1)*th)

def train_one(mode, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = Twin(trX.shape[2])
    opt = torch.optim.Adam(m.parameters(), lr=1.5e-3)
    X = torch.tensor(trX); Y = torch.tensor(trY); TH = torch.tensor(trTH); C = torch.tensor(trC)
    n = len(X); m.train()
    for ep in range(EPOCHS):
        perm = torch.randperm(n)
        for i in range(0, n, BS):
            idx = perm[i:i+BS]
            g = m.gru_out(X[idx]); curve = m.curve(C[idx], TH[idx])
            if mode == "hybrid":
                a = torch.sigmoid(m.mix); pred_seq = a*g + (1-a)*curve
            else:
                pred_seq = g
            pred = pred_seq[:, -1]
            loss = ((pred - Y[idx])**2).mean()
            if mode in ("physics","hybrid"):
                loss = loss + 0.2*torch.relu(pred_seq[:,1:]-pred_seq[:,:-1]).mean() + 0.2*((pred_seq-curve)**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m

res_file = f"{ROOT}/results/lobo/{test_b}.json"
os.makedirs(f"{ROOT}/results/lobo", exist_ok=True)
res = json.load(open(res_file)) if os.path.exists(res_file) else {}
pred_store = {}
for mode in ["data","physics","hybrid"]:
    if mode in res: continue
    t0 = time.time()
    preds = []
    for s in SEEDS:
        m = train_one(mode, s)
        torch.save(m.state_dict(), f"{ROOT}/results/lobo/twin_{test_b}_{mode}_s{s}.pt")
        m.eval()
        with torch.no_grad():
            out = []
            for i in range(0, len(teX), 512):
                xb = torch.tensor(teX[i:i+512]); thb = torch.tensor(teTH[i:i+512])
                cb = torch.tensor([teC]*len(xb))
                g = m.gru_out(xb)
                if mode == "hybrid":
                    a = torch.sigmoid(m.mix); g = a*g + (1-a)*m.curve(cb, thb)
                out.append(g[:, -1].numpy())
            preds.append(np.concatenate(out))
    P = np.stack(preds)
    mean, sd = P.mean(0), P.std(0)
    rmse = float(np.sqrt(np.mean((mean-teY)**2)))
    per_seed = [float(np.sqrt(np.mean((p-teY)**2))) for p in P]
    res[mode] = {"rmse": round(rmse,4), "seed_rmse": [round(x,4) for x in per_seed], "sec": round(time.time()-t0,1)}
    pred_store[mode+"__mean"] = mean; pred_store[mode+"__std"] = sd
    print(test_b, mode, res[mode], flush=True)
pred_store["true"] = teY
np.savez_compressed(f"{ROOT}/results/lobo/pred_{test_b}.npz", **pred_store)
json.dump(res, open(res_file,"w"), indent=1)
print("fold done", test_b)
