"""Evaluate locked decision rules before computing retrospective matched-rate diagnostics."""
import numpy as np,pandas as pd,json,re
from pathlib import Path
from sklearn.metrics import roc_auc_score
cfg=json.loads(Path('config.json').read_text())
out=[];diff=[];replay=[];check=[]
def read(name):
    with np.load(name+'.npz') as s:return {k:s[k] for k in s.files}
def ci(x):
    return tuple(np.quantile(x,[.025,.975]))
def boot(n,p,base):
    # 0th row is the observed sample. Use identical draws across detectors.
    rng=np.random.default_rng(83763);B=5000
    def counts(size):
        return np.vstack((np.ones(size,int),rng.multinomial(size,[1/size]*size,B)))
    if base=='grid14':
        w=counts(8)
        return w[:,np.arange(n)%8],w[:,np.arange(p)%8]
    return counts(n),counts(p)
def matched(neg,pos,wn,wp):
    # At each empirical FPR knot admit scores strictly above the next negative.
    # Resample whole clusters via multiplicities; interpolate across any duplicate negative scores.
    ix=np.argsort(-neg)
    start=np.r_[0,1+np.flatnonzero(np.diff(neg[ix]))]
    w=np.add.reduceat(wn[:,ix],start,axis=1);ix=ix[start]
    cum=np.cumsum(w,axis=1);target=wn.sum(1)*.05
    row=np.arange(len(w));j=(cum<=target[:,None]).sum(1)
    cut=neg[ix[j]];frac=1-(cum[row,j]-target)/w[row,j]
    assert np.all((frac>=-1e-12)&(frac<=1+1e-12))
    # For each rank use the next *observed* negative below it as the second cutoff.
    j2=(cum<=cum[row,j,None]).sum(1)
    assert np.all(j2<len(ix))
    cut2=neg[ix[j2]]
    def rate(c):
        return (((pos>c[:,None])*wp).sum(1)/wp.sum(1))
    return rate(cut)*(1-frac)+rate(cut2)*frac
def one(base,suffix,rates,cal):
    tag=base+suffix
    T=cfg[base]['thresholds'];n=read(tag+'_0')
    keys=[k for k in n if k!='LegacyRP']
    for r in rates:
        p=read(tag+'_'+str(r));results={}
        for k in keys:
            a=n[k].max(1);b=p[k].max(1);h=T[k]
            assert np.isclose(h,np.quantile(cal[k].max(1),.95))
            fp=a>h;det=b>h;delay=(p[k][det]>h).argmax(1)
            auc=roc_auc_score(np.r_[np.zeros(len(a)),np.ones(len(b))],np.r_[a,b])
            if suffix=='':
                if k==keys[0]:wn,wp=boot(len(a),len(b),base)
                fa=(wn@fp)/wn.sum(1);pr=(wp@det)/wp.sum(1)
                match=matched(a,b,wn,wp)
                results[k]=np.array([fa,pr,match])
                interval=[*ci(fa[1:]),*ci(pr[1:]),match[0],*ci(match[1:])]
            else:interval=[np.nan]*7
            out.append([tag,k,r,len(cal[k]),h,len(a),fp.sum(),fp.mean(),len(b),det.sum(),det.mean(),np.median(delay) if len(delay) else None,auc,*interval])
        if suffix=='': 
            for x,y in [('PCA',k) for k in keys if k!='PCA']+[('Neighbors','AllOther'),('Neighbors','Spectral')]:
                for measure,d in zip(['false_alarm','recall','matched_5'],results[x]-results[y]):
                    diff.append([base,r,x,y,measure,d[0],*ci(d[1:])])
for base in cfg:
    rr=[.5,.25,.1,.05,.02] if base=='grid14' else [.5,.1,.05,.02]
    cal=read(base+'_cal');one(base,'',rr,cal)
    if base=='grid14':
        for s in ['_0.8','_1.0','_1.2']:one(base,s,[.1,.05,.02],cal)
        mapping=dict(holt='Holt',kalman='Kalman',fase='Change',pca='PCA',hotelling='Hotelling',rpca='LegacyRP',graph='Spectral')
        ref=Path('../results/exp18_baselines.txt').read_text().splitlines()
        for alias,k in mapping.items():
            h=np.quantile(cal[k][120:].max(1),.95);neg=read('grid14_0')[k].max(1)
            lines=[a.split() for a in ref if a.split() and a.split()[0]==alias]
            assert len(lines)==2
            hits=[];aucs=[]
            for rate in rr:
                b=read('grid14_'+str(rate))[k].max(1)
                hits.append((b>h).mean())
                aucs.append(np.mean((b[:,None]>neg)+.5*(b[:,None]==neg)))
            fa=(neg>h).mean()
            assert [f'{fa:.3f}']+[f'{v:.2f}' for v in hits]==lines[0][1:2]+lines[0][-5:],(k,fa,hits)
            assert [f'{v:.2f}' for v in aucs]==lines[1][1:],(k,aucs)
            replay.append([k,fa,*hits,*aucs])
frame=pd.DataFrame(out,columns='dataset model rate calibration_n cutoff benign_n false_alarms FAR event_n detected recall median_delay_steps AUC FAR_low FAR_high recall_low recall_high matched5 match_low match_high'.split())
frame.to_csv('performance.csv',index=False,float_format='%.12g')
pd.DataFrame(replay,columns=['model','FAR']+[a+str(r) for a in ('recall_','auc_') for r in [.5,.25,.1,.05,.02]]).to_csv('replication480.csv',index=False)
pd.DataFrame(diff,columns='dataset rate left right metric difference low high'.split()).to_csv('paired.csv',index=False,float_format='%.12g')
print('Exp18 reproduced at printed precision')
for tag in cfg:
    s=frame[(frame.rate==.02)&(frame.dataset==tag)]
    print(tag);print(s[['model','false_alarms','detected','median_delay_steps','AUC','matched5','match_low','match_high']].round(3).to_string(index=False))

