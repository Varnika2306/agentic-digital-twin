"""Train a single twin model: python3 train_one.py <mode> <seed>  (resumable, skips existing)"""
import numpy as np, pandas as pd, torch, torch.nn as nn, os, sys, pickle

torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root, one level up from this file
mode, seed = sys.argv[1], int(sys.argv[2])
OUT = f"{ROOT}/results/models/twin_{mode}_seed{seed}.pt"
if os.path.exists(OUT):
    print("exists, skip"); sys.exit(0)
W, EPOCHS, BS = 30, 80, 64

cache = f"{ROOT}/data/train_cache.pkl"
if os.path.exists(cache):
    trX, trYall, trTH, trC, FEAT = pickle.load(open(cache, "rb"))
else:
    FEAT = [c for c in pd.read_csv(f"{ROOT}/data/features.csv", nrows=1).columns if c.startswith(("h_","v_"))]
    df = pd.read_csv(f"{ROOT}/data/features.csv")
    df["cond"] = df["bearing"].str.extract(r"Bearing(\d)_")[0]
    df = df.sort_values(["bearing","t"]).reset_index(drop=True)
    TEST = ["Bearing1_4","Bearing2_5","Bearing3_2"]
    tr_mask = ~df["bearing"].isin(TEST)
    cond_life = df[tr_mask].groupby("cond")["t"].max().to_dict()
    scalers = {c: (g[FEAT].mean().values, g[FEAT].std().values+1e-9) for c,g in df[tr_mask].groupby("cond")}
    def windows(b, stride):
        g = df[df.bearing==b]; mu,sd = scalers[g["cond"].iloc[0]]
        X = ((g[FEAT].values-mu)/sd).astype(np.float32)
        y = g["rul_pct"].values.astype(np.float32)
        that = np.clip(g["t"].values/(cond_life[g["cond"].iloc[0]]+1e-9),0,1.2).astype(np.float32)
        xs,ya,th = [],[],[]
        for i in range(W, len(X)+1, stride):
            xs.append(X[i-W:i]); ya.append(y[i-W:i]); th.append(that[i-W:i])
        return xs,ya,th,int(g["cond"].iloc[0])-1
    trX,trYall,trTH,trC = [],[],[],[]
    for b in df.bearing.unique():
        if b in TEST: continue
        xs,ya,th,c = windows(b,3)
        if not xs: continue
        trX += xs; trYall += ya; trTH += th; trC += [c]*len(xs)
    trX = np.array(trX); trYall = np.array(trYall); trTH = np.array(trTH); trC = np.array(trC)
    pickle.dump((trX,trYall,trTH,trC,FEAT), open(cache,"wb"))

class Twin(nn.Module):
    def __init__(self, nfeat, ncond=3):
        super().__init__()
        self.gru = nn.GRU(nfeat, 32, 2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(32,16), nn.ReLU(), nn.Linear(16,1))
        self.logk = nn.Parameter(torch.zeros(ncond))
        self.mix = nn.Parameter(torch.tensor(0.0))
    def gru_out(self, x):
        out,_ = self.gru(x)
        return torch.sigmoid(self.head(out).squeeze(-1))
    def curve(self, cond, that):
        k = torch.nn.functional.softplus(self.logk)[cond]
        return torch.exp(-k.unsqueeze(1)*that)

torch.manual_seed(seed); np.random.seed(seed)
m = Twin(len(FEAT))
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
X = torch.tensor(trX); YA = torch.tensor(trYall); TH = torch.tensor(trTH); C = torch.tensor(trC)
n = len(X); m.train()
for ep in range(EPOCHS):
    perm = torch.randperm(n)
    for i in range(0, n, BS):
        idx = perm[i:i+BS]
        xb,yab,thb,cb = X[idx],YA[idx],TH[idx],C[idx]
        g = m.gru_out(xb); curve = m.curve(cb,thb)
        if mode=="hybrid":
            a = torch.sigmoid(m.mix); pred = a*g+(1-a)*curve
        else:
            pred = g
        loss = ((pred-yab)**2).mean()
        if mode in ("physics","hybrid"):
            loss = loss + 0.2*torch.relu(pred[:,1:]-pred[:,:-1]).mean() + 0.2*((pred-curve)**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
os.makedirs(f"{ROOT}/results/models", exist_ok=True)
torch.save(m.state_dict(), OUT)
print("saved", OUT)
