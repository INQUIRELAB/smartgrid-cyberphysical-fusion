"""Comparison of ten monitors on the same estimated states of the IEEE 14-bus and 118-bus systems (Table 10).
Reads cached streams in results/: run exp16_manifold_independent.py, exp17_mixed_load.py and exp7c_ieee118_full.py first.
Usage: cd baseline_comparison, python3 baseline.py, then python3 compare.py. Outputs are written to this folder."""
from pathlib import Path
import hashlib,platform,json,sys
import numpy as np,pandas as pd,scipy,sklearn,pandapower as pp
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1)
V=dict(python=platform.python_version(),sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,pandapower=pp.__version__)
print(V)
TESTED=['3.14.3','1.7.2','2.3.3','2.4.6','1.18.1','3.5.6']
if list(V.values())!=TESTED:print('Note: the published values were computed with',dict(zip(V,TESTED)))
here=Path(__file__).resolve().parent
root=here.parent
registry={}
def fingerprint(p):
    registry[p.relative_to(root).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
for s in ['exp16_manifold_independent.py','exp17_mixed_load.py','exp18_baselines.py','exp7c_ieee118_full.py','results/exp18_baselines.txt','results/exp16_results.txt','results/ieee118_full.txt']:
    fingerprint(root/s)
def load(key):
    p=root/'results'/(key+'.npy');fingerprint(p)
    a=np.load(p,allow_pickle=False)
    assert a.ndim==3 and np.isfinite(a).all()
    return a
def nocopies(*arr):
    hashes=[hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for A in arr for x in A]
    assert len(set(hashes))==len(hashes)
def mad(x):return max(1.4826*np.median(np.abs(x-np.median(x))),1e-6)
def cs(z,t):
    a=z[:,t:];out=np.zeros_like(a)
    for sign in [1.,-1.]:
        s=np.cumsum(sign*a-.5,axis=1)
        out=np.maximum(out,s-np.minimum(0,np.minimum.accumulate(s,axis=1)))
    return out
def holt(x):
    a=x[:,0];b=0.;out=np.zeros_like(x)
    for j in range(1,x.shape[1]):
        out[:,j]=x[:,j]-a-b
        new=.4*x[:,j]+.6*(a+b);b=.15*(new-a)+.85*b;a=new
    return out
def kfilter(x,q,r,w,fit=False):
    a=x[:,0];b=0.;P=np.eye(2);F=np.array([[1.,1],[0.,1]]);Q=q*np.array([[.25,.5],[.5,1.]])
    y=np.zeros_like(x);ll=0
    for j in range(1,x.shape[1]):
        P=F@P@F.T+Q;S=P[0,0]+r;g=P[:,0]/S
        v=x[:,j]-(a+b);y[:,j]=v/np.sqrt(S)
        if j>w:ll-=.5*(len(x)*np.log(S)+v@v/S)
        a=a+b+g[0]*v;b=b+g[1]*v;P=P-np.outer(g,P[0])
    return ll if fit else y
def rpca(z):
    lam=1/np.sqrt(max(z.shape));n=np.linalg.norm(z,2);Y=z/max(n,np.abs(z).max()/lam)
    mu=1.25/n;S=np.zeros_like(z);f=np.linalg.norm(z)
    for i in range(200):
        u,s,v=np.linalg.svd(z-S+Y/mu,full_matrices=False)
        L=(u*np.maximum(s-1/mu,0))@v
        R=z-L+Y/mu;S=np.sign(R)*np.maximum(np.abs(R)-lam/mu,0)
        E=z-L-S;err=np.linalg.norm(E)/f
        if err<1e-7:break
        Y+=mu*E;mu=min(mu*1.5,1e7)
    assert err<1e-7
    _,s,v=np.linalg.svd(L,full_matrices=False)
    return v,dict(iterations=i+1,error=err,numerical_rank=int((s>s[0]*1e-10).sum()))
def basis(A,floor):
    x=np.vstack(A);mu=x.mean(0);sd=np.maximum(x.std(0),floor);z=(x-mu)/sd;zm=z.mean(0)
    z-=zm;v=np.linalg.svd(z,full_matrices=False)[2]
    return mu,sd,zm,z,v
def proj(z,V):
    return np.linalg.norm(z-z@V.T@V,axis=-1)
rows=[]
def choose14(A,B,V,name,legacy=False):
    scores=[]
    for k in [2,3,4,6,8,10,12,16,21]:
        a=proj(A,V[:k]);b=proj(B,V[:k]);m=np.median(a);s=mad(a)
        if legacy:m,s=legacy
        H=np.quantile(cs((a-m)/s,24).max(1),.95)
        n=int((cs((b-m)/s,24).max(1)>H).sum())
        scores.append((abs(n-3),k));rows.append((name,k,n,60,abs(n/60-.05)))
    return min(scores)[1]
def choose118(A,name):
    grid=[3,4,6,8,10,12,16,20,25,30];loss=np.zeros(len(grid))
    for i,(a,b) in enumerate([np.split(A,2),np.split(A,2)[::-1]]):
        mu,sd,zm,z,v=basis(a,1e-6)
        for j,k in enumerate(grid):
            u=proj((a-mu)/sd-zm,v[:k]);r=u[:,5:]
            m=np.median(r);s=mad(r);h=np.quantile(cs((u-m)/s,20).max(1),.95)
            n=int((cs((proj((b-mu)/sd-zm,v[:k])-m)/s,20).max(1)>h).sum())
            loss[j]+=abs(n/len(b)-.05)
            rows.append((name+str(i),k,n,len(b),abs(n/len(b)-.05)))
    return grid[np.argmin(loss)]
def graph(n,z):
    net=pp.networks.case14() if n==14 else pp.networks.case118()
    ref=int(net.ext_grid.bus.iloc[0]);idx=[b for b in range(n) if b!=ref]
    assert ref==(0 if n==14 else 68)
    A=np.zeros((n,n))
    for df,a,b in [(net.line,'from_bus','to_bus'),(net.trafo,'hv_bus','lv_bus')]:
        for i,j in df.loc[df.in_service,[a,b]].values:
            A[int(i),int(j)]+=1;A[int(j),int(i)]+=1
    assert np.linalg.matrix_rank(np.diag(A.sum(1))-A)==n-1
    L=(np.diag(A.sum(1))-A)[np.ix_(idx,idx)]
    w,U=np.linalg.eigh(L);U=U[:,(n-1)//2:]
    G=z.T@z
    def ridge(adj):
        C=np.eye(2*n-1,n-1)
        for j,b in enumerate(idx):
            p=[h for h,u in enumerate(idx+list(range(n))) if adj[b,u]>0]
            C[p,j]=-np.linalg.solve(G[np.ix_(p,p)]+np.eye(len(p)),G[p,j])
        scales=np.maximum((z@C).std(0),1.e-6)
        return C/scales
    return idx,U,ridge(A),ridge(1-np.eye(n)),int(A.sum()/2)
def run(tag,n,fit,ref,cal,cv,tests):
    print('Fitting',tag,len(fit),len(cal),flush=True)
    m=n-1;w,t=(10,24) if n==14 else (5,20)
    mu,sd,zm,z,V=basis(fit,.005 if n==14 else 1e-6)
    assert len(mu)==2*n-1
    norm=lambda X:(X-mu)/sd-zm
    idx,U,local,dense,edges=graph(n,z)
    tgt=idx.index(3 if n==14 else 20)
    ang=lambda X:np.rad2deg(X[:,:,tgt])
    X=ang(fit);scale=np.var(np.diff(X),axis=1).mean()
    g=scale*10.**np.arange(-5,1.01,.5)
    _,q,r=max((kfilter(X,a,b,w,True),a,b) for a in g for b in g)
    R,report=rpca(z)
    if n==14:
        a,b=map(norm,cv)
        k=choose14(a,b,V,'14_PCA');kr=choose14(a,b,R,'14_robust')
        # Repeat the 120-stream rank selection used in exp18_baselines.py.
        sel=[]
        for h in (2,3,4,6,8,10,12,16,21):
            rr=proj(norm(ref),R[:h])[:,w:];u=proj(norm(cal[:120]),R[:h])
            peaks=cs((u-np.median(rr))/mad(rr),t).max(1)
            hits=int((peaks[60:]>np.quantile(peaks[:60],.95)).sum())
            sel.append((abs(hits-3),h));rows.append(('18_replay',h,hits,60,abs(hits/60-.05)))
        ke=min(sel)[1]
        assert k==12 and ke==8,(k,ke)
    else:
        k=choose118(fit,tag+'_PCA');kr=k;ke=k
        if tag=='grid118': assert k==8,k
    report.update(dict(K=k,rank=kr,edges=edges,q=q,r=r,fit=len(fit),cal=len(cal),legacy_rank=ke))
    print(tag,report,flush=True)
    assert report['numerical_rank']>=max(kr,ke,k)
    D=np.diff(fit,axis=1).reshape(-1,2*n-1)
    C=np.linalg.pinv(np.cov(D.T)+1e-9*np.eye(2*n-1))
    eig=np.var(z@V[:k].T,axis=0)+1e-9
    def raw(X):
        d=np.diff(X,axis=1,prepend=X[:,:1]);Y=norm(X)
        out={'Holt':holt(ang(X)),'Kalman':kfilter(ang(X),q,r,w),
             'Change':np.sqrt(np.maximum(0,((d@C)*d).sum(-1))),
             'Spectral':np.linalg.norm(np.rad2deg(X[:,:,:m]-mu[:m])@U,axis=2),
             'Neighbors':np.sqrt(np.mean((Y@local)**2,axis=-1)),
             'AllOther':np.sqrt(np.mean((Y@dense)**2,axis=-1)),
             'Hotelling':np.sqrt(((Y@V[:k].T)**2/eig).sum(-1)),
             'Robust':proj(Y,R[:kr]),'PCA':proj(Y,V[:k])}
        if n==14:
            out.update(PCA6=proj(Y,V[:6]),RobustK=proj(Y,R[:k]),LegacyRP=proj(Y,R[:ke]))
        return out
    scales={}
    for key,v in raw(ref).items():
        a=v[:,w:];scales[key]=(0. if key in ('Holt','Kalman') else np.median(a),mad(a))
    def score(X):
        return {key:cs((v-scales[key][0])/scales[key][1],t) for key,v in raw(X).items()}
    c=score(cal)
    th={key:np.quantile(v.max(1),.95) for key,v in c.items()}
    def fuse(a):a['Fusion']=np.maximum(a['Holt']/th['Holt'],a['PCA']/th['PCA'])
    fuse(c);th['Fusion']=np.quantile(c['Fusion'].max(1),.95)
    report.update(dict(thresholds=th,scaling=scales))
    configs[tag]=report
    def save(name,mat):
        assert all(np.isfinite(v).all() for v in mat.values())
        np.savez_compressed(name+'.npz',**mat)
    save(tag+'_cal',c)
    for suffix,sets in tests.items():
        nocopies(fit,*([cal] if tag!='grid118' else []),*sets.values())
        for rate,a in sets.items():
            v=score(a);fuse(v);save(tag+suffix+'_'+str(rate),v)
configs={}
def main():
    a=lambda x:load('exp16/'+x)
    def trial(folder,pre,rates):
        return {0:load(folder+'/far'+pre),**{r:load(folder+'/atk'+pre+'_'+str(r)) for r in rates}}
    data={'':trial('exp16','',[.5,.25,.1,.05,.02])}
    for f in ['0.8','1.0','1.2']:data['_'+f]=trial('exp17','_'+f,[.1,.05,.02])
    nocopies(*(a(n) for n in ('fit','cvA','cvB','ref','cal')),*data[''].values())
    run('grid14',14,a('fit'),a('ref'),a('cal'),[a('cvA'),a('cvB')],data)
    A=load('exp7c_cal');B={0:load('exp7c_far'),**{r:load('exp7c_atk_'+str(r).replace('.','p')) for r in [.5,.1,.05,.02]}}
    run('grid118',118,A,A,A,None,{'':B})
    run('split118',118,A[:70],A[:70],A[70:],None,{'':B})
    pd.DataFrame(rows,columns=['validation','rank','alerts','streams','absolute_error']).to_csv('ranks.csv',index=False)
    Path('config.json').write_text(json.dumps(configs,indent=2))
    Path('inputs.json').write_text(json.dumps(dict(versions=V,files=registry),indent=2))
if __name__=='__main__':main()
