"""Independent executable reference for the submitted PAMAP2 colloquium.
Usage: python run_reference.py /path/to/Protocol [--output results]
"""
import argparse, csv, json, os, platform, sys, time
from pathlib import Path
from itertools import combinations
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor

SUB = np.arange(101,110); CLS = np.array([1,2,3,4,5,6,7,12,13,16,17,24])
K = np.array([1,3,5,7,9,15,25]); LAM = np.array([.0001,.001,.01,.1])
SEEDS = [42,101,202]; NAMES=['S1 Softmax','S2 kNN','S3 weighted kNN']
COLS = [2]+[b+i for b in (3,20,37) for i in range(13)]
MAXITER=200

def audit_features(folder, size=256, stride=128):
    xx=[]; yy=[]; ss=[]; starts=[]; audits=[]; rawcounts=[]; blocks=[]
    for sub in SUB:
        f=folder/f'subject{sub}.dat'
        a=pd.read_csv(f,sep=r'\s+',header=None,dtype=np.float64).to_numpy()
        assert a.shape[1]==54 and np.isfinite(a[:,:2]).all()
        t=a[:,0]; y=a[:,1].astype(int); x=a[:,COLS]; del a
        assert np.isin(y,np.r_[0,CLS]).all()
        label=np.isin(y,CLS); rawcounts.append([int(np.sum(y==c)) for c in CLS])
        missing=100*np.mean(~np.isfinite(x)); hrmiss=100*np.mean(~np.isfinite(x[:,0]))
        inner=100*np.mean(~np.isfinite(x[label]))
        edges=np.r_[0,np.flatnonzero((np.diff(y)!=0)|(np.diff(t)<=0)|(np.diff(t)>.020001))+1,len(y)]
        before=len(xx); bad=0; reject=0; candidate=0; clean=0
        for b,e in zip(edges[:-1],edges[1:]):
            c=y[b]; n=e-b
            if c==0: continue
            clean+=n
            nwin=max(0,1+(n-size)//stride); candidate+=nwin
            if nwin==0: continue
            z=x[b:e].copy(); ii=np.arange(n)
            if np.any(~np.isfinite(z).any(axis=0)):
                reject+=nwin; bad+=1; continue
            for j in range(z.shape[1]):
                ok=np.isfinite(z[:,j]); z[:,j]=np.interp(ii,ii[ok],z[ok,j])
            for i in range(0,n-size+1,stride):
                w=z[i:i+size]; assert np.all(y[b+i:b+i+size]==c)
                q=np.quantile(w,[.25,.75],axis=0,method='hazen')
                v=np.r_[w.mean(0),w.std(0,ddof=1),np.sqrt(np.mean(w*w,0)),q[1]-q[0],w.min(0),w.max(0)]
                assert np.isfinite(v).all() and len(v)==240
                xx.append(v); yy.append(np.searchsorted(CLS,c)); ss.append(sub); starts.append(b+i); blocks.append(b)
        audits.append(dict(subject=int(sub),raw_rows=len(y),labelled_rows=int(label.sum()),zero_rows=int((y==0).sum()),missing_pct=missing,labelled_missing_pct=inner,hr_missing_pct=hrmiss,windows=len(xx)-before,candidates=candidate,rejected=reject,all_missing_blocks=bad,number_classes=int(np.unique(y[label]).size)))
        print(f'{size}: subject{sub}: {len(xx)-before} windows',flush=True)
    X=np.asarray(xx); Y=np.asarray(yy); S=np.asarray(ss); A=np.asarray(starts); B=np.asarray(blocks)
    assert np.unique(np.column_stack([S,A]),axis=0).shape[0]==len(S)
    return X,Y,S,A,B,audits,np.array(rawcounts)

def metric(y,p):
    c=np.bincount(y*12+p,minlength=144).reshape(12,12)
    tp=np.diag(c); row=c.sum(1); col=c.sum(0)
    f=np.divide(2*tp,row+col,out=np.zeros(12),where=(row+col)>0)
    pr=np.divide(tp,col,out=np.zeros(12),where=col>0)
    re=np.divide(tp,row,out=np.zeros(12),where=row>0)
    return dict(acc=float(tp.sum()/len(y)),f1=float(f[row>0].mean()),c=c.tolist(),classf=f.tolist(),precision=pr.tolist(),recall=re.tolist(),support=row.tolist())

def scaled(X,tr,te):
    m=X[tr].mean(0); sd=X[tr].std(0,ddof=1); sd[sd<1e-12]=1
    a=(X[tr]-m)/sd; b=(X[te]-m)/sd
    assert np.max(np.abs(a.mean(0)))<1e-9
    assert np.max(np.abs(a.std(0,ddof=1)[sd!=1]-1),initial=0)<1e-8
    return a,b,m,sd

def neighbours(a,b,k=25):
    out=[]; ds=[]; norm=np.einsum('ij,ij->i',a,a)
    for i in range(0,len(b),256):
        z=b[i:i+256]; d=np.maximum(np.einsum('ij,ij->i',z,z)[:,None]+norm-2*z@a.T,0)
        idx=np.argpartition(d,k-1,axis=1)[:,:k]
        v=np.take_along_axis(d,idx,axis=1); order=np.lexsort((idx,v),axis=1)
        out.append(np.take_along_axis(idx,order,axis=1)); ds.append(np.sqrt(np.take_along_axis(v,order,axis=1)))
    return np.vstack(out),np.vstack(ds)

def knn(y,idx,d,k,weighted=False):
    lab=y[idx[:,:k]]; n=np.bincount(y,minlength=12)
    weight=np.divide(len(y),12*n,out=np.zeros(12),where=n>0)
    v=weight[lab]/(d[:,:k]+1e-6) if weighted else np.ones(lab.shape)
    score=np.zeros((len(lab),12))
    np.add.at(score,(np.arange(len(lab))[:,None],lab),v)
    return score.argmax(1)

def softmax(a,y,b,lam,seed):
    # Full-batch L-BFGS; unpenalized bias. Stable log-sum-exp.
    a=np.column_stack([a,np.ones(len(a))]); b=np.column_stack([b,np.ones(len(b))]); n,p=a.shape
    init=np.random.default_rng(seed).normal(0,.001,(p,12)); target=np.eye(12)[y]
    def fg(theta):
        w=theta.reshape(p,12); logits=a@w; logp=logits-logsumexp(logits,axis=1,keepdims=True)
        ce=-np.mean(logp[np.arange(n),y]); reg=.5*lam*np.sum(w[:-1]**2)
        err=(np.exp(logp)-target)/n; g=a.T@err; g[:-1]+=lam*w[:-1]
        return ce+reg,g.ravel()
    initial=fg(init.ravel())[0]; opt=minimize(fg,init.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':MAXITER,'ftol':1e-9,'gtol':1e-5,'maxcor':10})
    w=opt.x.reshape(p,12); logit=a@w; ce=float(np.mean(logsumexp(logit,axis=1)-logit[np.arange(n),y]))
    assert np.isfinite(w).all() and opt.fun<=initial+1e-10
    return (b@w).argmax(1),dict(ce=ce,initial_objective=float(initial),objective=float(opt.fun),iterations=int(opt.nit),converged=bool(opt.success),message=str(opt.message))

GX=GY=GS=None

def init_worker(X,Y,S):
    global GX,GY,GS
    GX,GY,GS=X,Y,S
    threadpool_limits(limits=1)

def pair_job(pair):
    u,v=pair; tr=~np.isin(GS,pair); te=~tr
    assert not np.intersect1d(GS[tr],GS[te]).size
    a,b,_,_=scaled(GX,tr,te); y=GY[tr]; t=GY[te]; sub=GS[te]
    idx,d=neighbours(a,b); preds=[]; softlog=[]
    for lam in LAM:
        p,z=softmax(a,y,b,lam,42); preds.append(p); softlog.append(z)
    ps=[np.array(preds),np.array([knn(y,idx,d,k) for k in K]),np.array([knn(y,idx,d,k,True) for k in K])]
    # Each pair supplies two inner-validation cases; training is identical.
    scores={}
    for val in pair:
        m=sub==val; scores[int(val)]=[[metric(t[m],p[m])['f1'] for p in pm] for pm in ps]
    return int(u),int(v),scores,softlog

def outer_job(job):
    u,l,k2,k3=job; tr=GS!=u; te=~tr
    a,b,m,sd=scaled(GX,tr,te); y=GY[tr]; t=GY[te]; idx,d=neighbours(a,b)
    p2=knn(y,idx,d,k2); p3=knn(y,idx,d,k3,True); soft=[]; logs=[]; p1=[]
    for seed in SEEDS:
        p,z=softmax(a,y,b,l,seed); soft.append(metric(t,p)); logs.append(z); p1.append(p.tolist())
    dummy=np.full(len(t),np.bincount(y,minlength=12).argmax()); sh=[]
    for seed in SEEDS:
        ys=np.random.default_rng(seed).permutation(y); sh.append(metric(t,knn(ys,idx,d,k2))['f1'])
    fixed=metric(t,knn(y,idx,d,5)); p=[p1[0],p2.tolist(),p3.tolist()]
    # Mean standardized feature displacement for diagnostic only.
    shifts=np.abs(b.mean(0)); j=np.argsort(shifts)[-5:][::-1]
    return dict(subject=int(u),lam=float(l),k2=int(k2),k3=int(k3),metrics=[soft[0],metric(t,p2),metric(t,p3)],softmax_seeds=soft,softmax_logs=logs,shuffled=sh,dummy=metric(t,dummy)['f1'],fixed5=fixed,predictions=p,truth=t.tolist(),top_shift=[(int(i),float(shifts[i])) for i in j])

def random_diagnostic(X,Y,S):
    results=[]
    for seed in SEEDS:
        ix=np.random.default_rng(seed).permutation(len(Y)); te=ix[:len(Y)//5]; tr=ix[len(Y)//5:]
        a,b,_,_=scaled(X,tr,te); idx,d=neighbours(a,b,5); pred=knn(Y[tr],idx,d,5)
        vals=[metric(Y[te][S[te]==s],pred[S[te]==s])['f1'] for s in SUB[:-1]]
        results.append(dict(seed=seed,mean=float(np.mean(vals)),per_subject=vals,pooled=metric(Y[te],pred)['f1'],subjects_in_both=np.intersect1d(S[tr],S[te]).tolist()))
    return results

def sanity():
    m=metric(np.array([0,0,1,1]),np.array([0,1,1,1])); assert abs(m['acc']-.75)<1e-12 and abs(m['f1']-(2/3+.8)/2)<1e-12
    assert metric(np.array([0,0]),np.array([1,1]))['f1']==0
    a=np.array([[0.],[1.],[2.],[3.]]); b=np.array([[.2]])
    i,d=neighbours(a,b,3); assert np.array_equal(i,[[0,1,2]])
    y=np.array([0,1,1,1]); assert knn(y,i,d,3)[0]==1 and knn(y,i,d,3,True)[0]==0
    X=np.arange(24.).reshape(6,4); tr=np.array([0,1,2,3]); te=np.array([4,5]); a,_,m,s=scaled(X,tr,te); X[te]+=10000; aa,_,mm,ss=scaled(X,tr,te); assert np.array_equal(a,aa) and np.array_equal(m,mm) and np.array_equal(s,ss)
    print('Independent hand-metric, neighbour, weighting and scaler isolation checks passed',flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('protocol',type=Path); ap.add_argument('--output',type=Path,default=Path('results')); ap.add_argument('--workers',type=int,default=6); args=ap.parse_args(); out=args.output; out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic(); sanity(); X,Y,S,A,B,audit,counts=audit_features(args.protocol)
    np.savez_compressed(out/'features.npz',X=X,Y=Y,S=S,A=A,B=B); pd.DataFrame(audit).to_csv(out/'audit.csv',index=False); pd.DataFrame(counts,index=SUB,columns=CLS).to_csv(out/'raw_counts.csv'); pd.crosstab(S,CLS[Y]).to_csv(out/'window_counts.csv')
    print(f'Feature size {X.shape}; elapsed {time.monotonic()-start:.1f}s',flush=True)
    pairs=list(combinations(SUB,2)); tuning={int(u):[[],[],[]] for u in SUB}; tune_logs=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,initargs=(X,Y,S)) as pool:
        for u,v,scores,logs in pool.map(pair_job,pairs):
            for outer,val in [(u,v),(v,u)]:
                for j,score in enumerate(scores[val]): tuning[outer][j].append([val,score])
            tune_logs.append(dict(pair=[u,v],softmax=logs)); print('inner pair',u,v,flush=True)
        choices=[]
        for u in SUB:
            avg=[np.mean([s for v,s in tuning[int(u)][j] if v!=109],axis=0) for j in range(3)]
            # Subject109 only one label; exclude from aggregated validation macro-F1 as in outer comparison.
            choices.append((int(u),LAM[np.argmax(avg[0])],K[np.argmax(avg[1])],K[np.argmax(avg[2])]))
        folds=list(pool.map(outer_job,choices))
    print('Outer folds complete',time.monotonic()-start,flush=True)
    with open(out/'outer_checkpoint.json','w') as f: json.dump(dict(tuning=tuning,tuning_logs=tune_logs,folds=folds),f,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())
    for j in range(3):
        c=np.sum([f['metrics'][j]['c'] for f in folds],axis=0); assert c.sum()==len(Y); assert np.array_equal(c.sum(1),np.bincount(Y,minlength=12))
    delta=np.array([f['metrics'][2]['f1']-f['metrics'][1]['f1'] for f in folds[:8]])
    ci={str(s):np.quantile(np.random.default_rng(s).choice(delta,(10000,8),replace=True).mean(1),[.025,.975]).tolist() for s in SEEDS}
    random=random_diagnostic(X,Y,S)
    # Sensitivity: fixed chosen k from initial LOSO, without retuning, 5.12-s windows.
    X2,Y2,S2,*_=audit_features(args.protocol,512,256); sensitivity=[]
    for f in folds:
        u=f['subject']; t=S2==u; a,b,_,_=scaled(X2,~t,t); i,d=neighbours(a,b,max(f['k2'],f['k3'])); sensitivity.append(dict(subject=u,s2=metric(Y2[t],knn(Y2[~t],i,d,f['k2']))['f1'],s3=metric(Y2[t],knn(Y2[~t],i,d,f['k3'],True))['f1']))
    report=dict(audit=audit,raw_counts=counts.tolist(),window_counts=pd.crosstab(S,CLS[Y]).reindex(index=SUB,columns=CLS,fill_value=0).to_numpy().tolist(),n_windows=len(Y),n_features=X.shape[1],tuning=tuning,tuning_logs=tune_logs,folds=folds,bootstrap_ci=ci,random=random,sensitivity=sensitivity,n_windows_512=len(Y2),elapsed=time.monotonic()-start,platform=platform.platform(),python=sys.version,versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),workers=args.workers)
    with open(out/'reference_results.json','w') as f: json.dump(report,f,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())
    print('DONE',report['elapsed'],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1): main()
