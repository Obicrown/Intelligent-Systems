"""Generate compact tables and figures from run_reference.py outputs."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(sys.argv[1] if len(sys.argv)>1 else 'results');r=json.loads((p/'reference_results.json').read_text()); folds=r['folds']; cl=[1,2,3,4,5,6,7,12,13,16,17,24]
rows=[]; preds=[]
for f in folds:
    row={'subject':f['subject'],'lambda':f['lam'],'k2':f['k2'],'k3':f['k3']}
    for j,m in enumerate(f['metrics'],1):
        row[f'acc_S{j}']=m['acc']; row[f'f1_S{j}']=m['f1'] if f['subject']!=109 else np.nan
    ss=[s['f1'] for s in f['softmax_seeds']]; row['softmax_seed_sd']=np.std(ss,ddof=1) if f['subject']!=109 else np.nan; row['cross_entropy']=f['softmax_logs'][0]['ce']; rows.append(row)
    for i,y in enumerate(f['truth']): preds.append([f['subject'],cl[y],*[cl[pp[i]] for pp in f['predictions']]])
df=pd.DataFrame(rows);df.to_csv(p/'per_subject.csv',index=False);pd.DataFrame(preds,columns=['subject','true','S1','S2','S3']).to_csv(p/'predictions.csv',index=False)
C=[]
for j in range(3):
    c=np.sum([f['metrics'][j]['c'] for f in folds],axis=0); C.append(c); tp=np.diag(c); rr=c.sum(1); cc=c.sum(0)
    pd.DataFrame(c,index=cl,columns=cl).to_csv(p/f'confusion_S{j+1}.csv')
    pd.DataFrame({'activity':cl,'support':rr,'precision':tp/np.maximum(cc,1),'recall':tp/np.maximum(rr,1),'F1':2*tp/np.maximum(rr+cc,1)}).to_csv(p/f'class_metrics_S{j+1}.csv',index=False)
T=[];grids=[[.0001,.001,.01,.1],[1,3,5,7,9,15,25],[1,3,5,7,9,15,25]]
for u,methods in r['tuning'].items():
    for j,vals in enumerate(methods):
        for v,scores in vals:
            for h,score in zip(grids[j],scores): T.append([int(u),v,j+1,h,score,v!=109])
pd.DataFrame(T,columns=['outer_subject','validation_subject','method','setting','macro_F1','used_in_mean']).to_csv(p/'tuning.csv',index=False)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':180})
colors=['#55778a','#3e6495','#137c72']; x=np.arange(8); w=.25
fig,ax=plt.subplots(figsize=(7.1,3.3));
for j in range(3): ax.bar(x+(j-1)*w,df[f'f1_S{j+1}'].iloc[:8],w,color=colors[j],label=['S1 Softmax','S2 kNN','S3 weighted kNN'][j])
ax.set(xticks=x,xticklabels=df.subject.iloc[:8],ylim=(0,1.05),xlabel='Held-out subject',ylabel='Macro-F1');ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.0),frameon=False);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(p/'per_subject.png',bbox_inches='tight');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7.2,3.7),layout='constrained');
for ax,j in zip(axs,[1,2]):
    z=C[j]/np.maximum(C[j].sum(1)[:,None],1);im=ax.imshow(z,vmin=0,vmax=1,cmap='Blues');ax.set_title(['','S2: plain kNN','S3: weighted kNN'][j]);ax.set_xticks(range(12),cl,fontsize=7);ax.set_yticks(range(12),cl,fontsize=7);ax.set_xlabel('Predicted activity ID');ax.set_ylabel('True activity ID')
fig.colorbar(im,ax=axs,shrink=.75,label='Row fraction');fig.savefig(p/'confusions.png',bbox_inches='tight');plt.close(fig)
