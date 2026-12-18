"""Independent checks of the executed results and original window boundaries."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from run_reference import CLS, metric, neighbours, scaled

def main():
    p=argparse.ArgumentParser();p.add_argument('protocol',type=Path);p.add_argument('--results',type=Path,default=Path('results'));a=p.parse_args()
    r=json.loads((a.results/'reference_results.json').read_text()); f=np.load(a.results/'features.npz'); X,Y,S,A=[f[k] for k in ('X','Y','S','A')]
    for sub in range(101,110):
        raw=pd.read_csv(a.protocol/f'subject{sub}.dat',sep=r'\s+',header=None,usecols=[0,1]).to_numpy();t,y=raw.T;ix=np.flatnonzero(S==sub)
        # Independent check: every window has exactly one raw label and no gap.
        for i in ix:
            st=A[i]; assert np.all(y[st:st+256]==CLS[Y[i]]) and np.all((np.diff(t[st:st+256])>0)&(np.diff(t[st:st+256])<=.020001))
    print(f'PASS: all {len(Y)} windows independently checked against raw labels/timestamps.')
    # True class support, not union of truth and predictions.
    yy=np.array([0,0,1,1]);pp=np.array([0,2,1,1]);m=metric(yy,pp); assert abs(m['f1']-(2/3+1)/2)<1e-12
    print('PASS: absent predicted-only class omitted from macro denominator; errors still penalize true class.')
    tr=S!=101;te=S==101; aa,bb,_,_=scaled(X,tr,te);i,d=neighbours(aa,bb[:4],25)
    brute=np.array([np.linalg.norm(aa-q,axis=1) for q in bb[:4]]); order=np.argsort(brute,axis=1)[:,:25]; assert np.array_equal(i,order) and np.allclose(d,np.take_along_axis(brute,order,axis=1),rtol=1e-9,atol=1e-9)
    print('PASS: batched exact top-25 agrees with independent direct Euclidean distances for four held-out queries.')
    data=pd.read_csv(a.results/'predictions.csv');assert len(data)==len(Y)
    for j in range(3):
        mat=pd.crosstab(data.true,data[f'S{j+1}']).reindex(index=CLS,columns=CLS,fill_value=0).to_numpy(); saved=np.sum([g['metrics'][j]['c'] for g in r['folds']],axis=0);assert np.array_equal(mat,saved) and mat.sum()==len(Y)
    print('PASS: three pooled confusion matrices independently reproduced from prediction CSV.')
    for j in range(3):
        vals=[g['metrics'][j]['f1'] for g in r['folds'][:8]];assert all(0<=v<=1 for v in vals)
    print('PASS: all primary outer macro-F1 values within [0,1].')
if __name__=='__main__':main()
