"""
EXPERIMENT 13b - Paired block-bootstrap interval for the fusion advantage.
Same hold-out, models and block scheme as exp13_block_bootstrap.py. Each resample draws one set
of test blocks and scores both views on it, so the interval is for the paired difference.
Output: results/paired_difference.txt
"""
import os, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
OUT="results"; RNG=42; B=2000
df=pd.read_parquet(os.path.join(OUT,"features_ds1.parquet"))
meta=["label","cls","bin_idx","t_start"]; allc=[c for c in df.columns if c not in meta]
V={"physical-only":[c for c in allc if c.startswith("phys_")],"cyber-only":[c for c in allc if c.startswith("cyb_")],"fusion":allc}
y=df["label"].values
frac=np.empty(len(df))
for c in df["cls"].unique():
    idx=df.index[df["cls"]==c].values; o=idx[np.argsort(df.loc[idx,"bin_idx"].values)]; frac[o]=np.arange(len(o))/len(o)
te=frac>=0.75
tbc=[]
for c in sorted(df["cls"].unique()):
    idx=df.index[(df["cls"]==c)&te].values; tbc.append(idx[np.argsort(df.loc[idx,"bin_idx"].values)])
P={}
for v,cols in V.items():
    m=RandomForestClassifier(n_estimators=300,random_state=RNG,n_jobs=-1,class_weight="balanced"); m.fit(df[cols].values[~te],y[~te]); P[v]=m.predict(df[cols].values)
def samp(rng,L):
    out=[]
    for idx in tbc:
        n=len(idx); k=int(np.ceil(n/L)); st=rng.integers(0,max(n-L,0)+1,size=k)
        out.append(np.concatenate([idx[s:s+L] for s in st])[:n])
    return np.concatenate(out)
lines=["PAIRED BLOCK BOOTSTRAP, difference in macro-F1 on the 75/25 chronological hold-out (dataset 1)",f"{B} resamples; both views scored on the same resampled windows",""]
for a,b in [("fusion","cyber-only"),("fusion","physical-only")]:
    pt=f1_score(y[te],P[a][te],average="macro")-f1_score(y[te],P[b][te],average="macro")
    parts=[f"{a} minus {b}: point={pt:+.3f}"]
    for L in [1,10,20]:
        rng=np.random.default_rng(11); d=[]
        for _ in range(B):
            i=samp(rng,L); d.append(f1_score(y[i],P[a][i],average="macro")-f1_score(y[i],P[b][i],average="macro"))
        d=np.array(d); lo,hi=np.percentile(d,[2.5,97.5])
        parts.append(f"L={L:2d}: [{lo:+.3f}, {hi:+.3f}] share>0={np.mean(d>0):.3f}")
    lines.append("  ".join(parts))
t="\n".join(lines); open(os.path.join(OUT,"paired_difference.txt"),"w").write(t+"\n"); print(t)
