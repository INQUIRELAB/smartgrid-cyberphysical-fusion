from exp21_dc_perunit_check import patched
import numpy as np
from sklearn.metrics import f1_score
s0=patched("exp3_run.py").split("rec_before=evasion_recall(base)")[0].replace("size=8","size=m"); C=[];E=[]
for off in range(5):
    s=s0.replace("np.random.default_rng(7)",f"np.random.default_rng({7+off})").replace("np.random.seed(7)",f"np.random.seed({7+off})"); n={"__name__":"x"}; exec(s,n)
    r=np.random.default_rng(500+off); Z=n["make_states"](200,r); ev=np.array([n["es_evade"](n["base"],z,seed=1000+i) for i,z in enumerate(Z[:100])]); X=n["obs"](np.vstack([Z[100:],ev])); y=np.r_[np.zeros(100),np.ones(100)].astype(int)
    p=n["base"].predict(X); C.append(n["clean_f1"]); E.append(f1_score(y,p,average="macro")); print(off,"clean %.3f macro-F1 under ES %.3f recall %.2f FPR %.2f"%(C[-1],E[-1],p[100:].mean(),p[:100].mean()),flush=True)
h=lambda v:2.776*np.std(v,ddof=1)/5**.5
print("clean %.3f+-%.3f ES %.3f+-%.3f"%(np.mean(C),h(C),np.mean(E),h(E)))
