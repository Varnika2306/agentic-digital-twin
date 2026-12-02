"""Build per-bearing windows once (unnormalized) for LOBO CV."""
import numpy as np, pandas as pd, os
ROOT = os.path.expanduser("~/aiml-project-v2")
W = 20
FEAT = [c for c in pd.read_csv(f"{ROOT}/data/features.csv", nrows=1).columns if c.startswith(("h_","v_"))]
df = pd.read_csv(f"{ROOT}/data/features.csv")
df["cond"] = df["bearing"].str.extract(r"Bearing(\d)_")[0]
df = df.sort_values(["bearing","t"]).reset_index(drop=True)
cond_life = df.groupby("cond")["t"].max().to_dict()
out = {}
meta = {}
for b, g in df.groupby("bearing"):
    X = g[FEAT].values.astype(np.float32)
    y = g["rul_pct"].values.astype(np.float32)
    that = np.clip(g["t"].values/(cond_life[g["cond"].iloc[0]]+1e-9),0,1.2).astype(np.float32)
    if len(X) < W+1:
        print("skip", b, len(X)); continue
    xs = np.stack([X[i-W:i] for i in range(W, len(X)+1)])
    ys = y[W-1:]; ths = np.stack([that[i-W:i] for i in range(W, len(X)+1)])
    out[b+"__X"] = xs; out[b+"__y"] = ys; out[b+"__th"] = ths
    meta[b] = g["cond"].iloc[0]
np.savez_compressed(f"{ROOT}/data/windows_w20.npz", **out)
import json; json.dump(meta, open(f"{ROOT}/data/bearing_cond.json","w"))
np.save(f"{ROOT}/data/feat_rows.npy", df[FEAT].values.astype(np.float32))
df[["bearing","cond"]].to_csv(f"{ROOT}/data/feat_rows_index.csv", index=False)
print("bearings:", len(meta), "windows per bearing:", {b: int(out[b+'__X'].shape[0]) for b in list(meta)[:5]}, "...")
