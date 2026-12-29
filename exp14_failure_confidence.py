"""
EXPERIMENT 14 - Failure cases and confidence of missed attacks.

Confidence kappa = max class probability, as in Appendix A.2. The abstention
threshold is the confidence below which 20% of windows fall (the paper's
operating point). For each testbed we report where errors sit relative to it.

(a) Dataset 1, fusion RF: errors under shuffled 5-fold (Appendix A.2 protocol)
    and under the 75/25 chronological hold-out; high-confidence errors listed.
(b) IEEE 14-bus taxonomy (exp4b_taxonomy_ci.py data, seed 0): confidence of
    stealthy false data injection windows for each view.
(c) Real IEC-104 traffic (iec104_hmi_crossval.py features): confidence of
    missed attack windows per attack type.
Output: results/failure_confidence.txt, results/failure_cases_ds1.csv
"""
import os, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
L=[]
def rf(n=300): return RandomForestClassifier(n_estimators=n,random_state=42,n_jobs=-1,class_weight="balanced")
def summarize(tag,kappa,err,thr):
    ab=kappa<thr
    L.append(f"{tag}: windows={len(kappa)} errors={int(err.sum())} | mean kappa correct={kappa[~err].mean():.3f} errors={kappa[err].mean():.3f}"
             f" | errors in abstained 20%: {int((err&ab).sum())}/{int(err.sum())} ({(err&ab).sum()/max(err.sum(),1)*100:.0f}%)"
             f" | errors with kappa>=0.9: {int((err&(kappa>=0.9)).sum())}")

# ---------- (a) dataset 1 ----------
df=pd.read_parquet("results/features_ds1.parquet")
meta=["label","cls","bin_idx","t_start"]; cols=[c for c in df.columns if c not in meta]
X=df[cols].values; y=df["label"].values
L.append("(a) DATASET 1, fusion Random Forest")
P=cross_val_predict(rf(),X,y,cv=StratifiedKFold(5,shuffle=True,random_state=42),method="predict_proba")
classes=np.unique(y); pred=classes[P.argmax(1)]; kap=P.max(1); err=pred!=y
thr=np.quantile(kap,0.20); summarize("  shuffled 5-fold",kap,err,thr)
frac=np.empty(len(df))
for c in df["cls"].unique():
    idx=df.index[df["cls"]==c].values; o=idx[np.argsort(df.loc[idx,"bin_idx"].values)]; frac[o]=np.arange(len(o))/len(o)
te=frac>=0.75; m=rf().fit(X[~te],y[~te]); Pt=m.predict_proba(X[te]); pt=m.classes_[Pt.argmax(1)]; kt=Pt.max(1); et=pt!=y[te]
summarize("  75/25 hold-out ",kt,et,np.quantile(kt,0.20))
conf=pd.crosstab(pd.Series(y[te][et],name="true"),pd.Series(pt[et],name="predicted"))
L.append("  hold-out error pairs (true -> predicted):")
for (a,b),v in conf.stack().items():
    if v>0: L.append(f"    {a:12s} -> {b:12s} {v:3d}   mean kappa {kt[et][(y[te][et]==a)&(pt[et]==b)].mean():.2f}")
fc=df.loc[te].loc[et,["cls","bin_idx"]].assign(predicted=pt[et],kappa=kt[et]).sort_values("kappa",ascending=False)
fc.to_csv("results/failure_cases_ds1.csv",index=False)
hi=fc[fc.kappa>=0.9]
L.append(f"  hold-out errors with kappa>=0.9: {len(hi)}" + ("" if hi.empty else "  e.g. " + "; ".join(f"{r.cls} bin {r.bin_idx} -> {r.predicted} ({r.kappa:.2f})" for r in hi.head(5).itertuples())))

# ---------- (b) IEEE-14 taxonomy ----------
src=open("exp4b_taxonomy_ci.py").read().split("# load ckpt")[0]; ns={}; exec(src,ns)
rng=np.random.default_rng(1000); K=1500
Zb=ns["make_states"](K,rng); Zs=ns["make_states"](K,rng)
Zn=np.array([ns["naive_value"](z,rng) for z in ns["make_states"](K,rng)])
Zf=np.array([ns["stealthy_fdi"](z,rng) for z in ns["make_states"](K,rng)])
CY=np.vstack([ns["cyber_feats"](K,rng,False),ns["cyber_feats"](K,rng,True),ns["cyber_feats"](K,rng,False),ns["cyber_feats"](K,rng,False)])
PH=np.vstack([np.array([ns["residual_vec"](z) for z in Z]) for Z in (Zb,Zs,Zn,Zf)])
yy=np.r_[np.zeros(K),np.ones(3*K)].astype(int); cl=np.r_[np.full(K,"benign"),np.full(K,"structural"),np.full(K,"naive"),np.full(K,"stealthy")]
ix=rng.permutation(len(yy)); CY,PH,yy,cl=CY[ix],PH[ix],yy[ix],cl[ix]
ntr=int(0.55*len(yy)); ncal=int(0.70*len(yy))
L.append("\n(b) IEEE 14-BUS TAXONOMY, seed 0; threshold at 5% benign false-positive rate on calibration split")
for name,Xv in {"Cyber":CY,"Physics":PH,"Fusion":np.hstack([CY,PH])}.items():
    c=RandomForestClassifier(n_estimators=200,random_state=0,n_jobs=-1,class_weight="balanced").fit(Xv[:ntr],yy[:ntr])
    sc=c.predict_proba(Xv[ntr:ncal])[:,1]; s=c.predict_proba(Xv[ncal:])[:,1]; ct=cl[ncal:]
    tau=np.quantile(sc[yy[ntr:ncal]==0],0.95); kap_all=np.maximum(s,1-s); thr=np.quantile(kap_all,0.20)
    st=ct=="stealthy"; missed=st&(s<tau)
    L.append(f"  {name:8s}: stealthy recall {np.mean(s[st]>=tau):.2f}; missed stealthy windows mean P(attack)={s[missed].mean():.2f}, mean kappa={kap_all[missed].mean():.2f}, "
             f"in abstained 20%: {np.mean(kap_all[missed]<thr)*100:.0f}% | benign mean P(attack)={s[ct=='benign'].mean():.2f}")

# ---------- (c) IEC-104 ----------
src=open("iec104_hmi_crossval.py").read().split("pred=cross_val_predict")[0]; ns2={}; exec(src,ns2)
Xi,yi,AT=ns2["X"],ns2["y"],ns2["AT"]
p=cross_val_predict(rf(),Xi,yi,cv=StratifiedKFold(5,shuffle=True,random_state=42),method="predict_proba")[:,1]
k=np.maximum(p,1-p); thr=np.quantile(k,0.20); miss=(yi==1)&(p<=0.5)
L.append("\n(c) REAL IEC-104 TRAFFIC, 5-fold out-of-fold, decision 0.5")
L.append(f"  abstention threshold (20% lowest confidence): kappa<{thr:.2f}")
for at in ['report_block','replay','mitm','masquerade','value_change']:
    mm=miss&(AT==at)
    if mm.sum(): L.append(f"  {at:13s}: missed {int(mm.sum())}, mean P(attack)={p[mm].mean():.2f}, in abstained 20%: {int((k[mm]<thr).sum())}/{int(mm.sum())} ({np.mean(k[mm]<thr)*100:.0f}%), confidently benign (P<=0.1): {int((p[mm]<=0.1).sum())}")
t="\n".join(L); open("results/failure_confidence.txt","w").write(t+"\n"); print(t)
