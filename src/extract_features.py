"""Step 2: stream FEMTO.csv, compute vibration features per snapshot from raw signals."""
import numpy as np, pandas as pd, ast, sys, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = f"{ROOT}/data/FEMTO.csv"
OUT = f"{ROOT}/data/features.csv"
FS = 25600.0  # PRONOSTIA sampling rate

def sig_stats(x):
    x = np.asarray(x, dtype=np.float64)
    rms = np.sqrt(np.mean(x**2))
    peak = np.max(np.abs(x))
    xc = x - x.mean()
    s = xc.std()
    kurt = np.mean(xc**4)/s**4 if s>0 else 0.0
    skew = np.mean(xc**3)/s**3 if s>0 else 0.0
    crest = peak/rms if rms>0 else 0.0
    # FFT features
    X = np.abs(np.fft.rfft(xc))
    freqs = np.fft.rfftfreq(len(x), 1/FS)
    tot = X.sum()
    centroid = (freqs*X).sum()/tot if tot>0 else 0.0
    bands = [(0,1000),(1000,3000),(3000,6000),(6000,9000),(9000,12800)]
    be = [X[(freqs>=lo)&(freqs<hi)].sum()/tot if tot>0 else 0.0 for lo,hi in bands]
    return [rms, peak, kurt, skew, crest, centroid] + be

def parse_raw(s):
    return np.fromstring(s.strip("[]"), sep=", ")

rows = []
reader = pd.read_csv(SRC, chunksize=2000,
    usecols=["condition","bearing_num","segment_idx","horizontal_raw","vertical_raw","rul_percentage","rpm","load"])
for i, ch in enumerate(reader):
    for _, r in ch.iterrows():
        h = parse_raw(r["horizontal_raw"]); v = parse_raw(r["vertical_raw"])
        fh = sig_stats(h); fv = sig_stats(v)
        rows.append([r["bearing_num"], int(r["segment_idx"]), r["condition"], r["rpm"], r["load"],
                     r["rul_percentage"]] + fh + fv)
    if i % 20 == 0: print(f"chunk {i}, rows {len(rows)}", flush=True)

cols = (["bearing","t","condition","rpm","load","rul_pct"]
        + [f"h_{n}" for n in ["rms","peak","kurt","skew","crest","centroid","b0","b1","b2","b3","b4"]]
        + [f"v_{n}" for n in ["rms","peak","kurt","skew","crest","centroid","b0","b1","b2","b3","b4"]])
df = pd.DataFrame(rows, columns=cols)
df.to_csv(OUT, index=False)
print("saved", OUT, df.shape)
print(df.groupby("bearing").size())
