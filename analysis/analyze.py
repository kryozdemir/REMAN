import argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest,wilcoxon,rankdata
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(20261217); B=10000
summ=[]; tests=[]; cats=[]; metrics_summary=[]
def ci(d):
 d=np.asarray(d,float); return np.quantile(d[rng.integers(0,len(d),(B,len(d)))].mean(axis=1),[.025,.975])
def continuous(stage,metric,x,y,ref,subset):
 d=np.asarray(x-y,float); d=d[np.isfinite(d)]; n=len(d)
 if not n:return
 nz=d[d!=0]; ranks=rankdata(abs(nz)); effect=float(np.sum(ranks*np.sign(nz))/sum(ranks)) if len(nz) else 0
 pv=wilcoxon(d,method='auto').pvalue if len(nz) else 1.; lo,hi=ci(d)
 tests.append(dict(stage=stage,metric=metric,reference=ref,subset=subset,n=n,delta=float(d.mean()),ci_low=lo,ci_high=hi,effect=effect,p=pv))
for stage,file in [('E10.5','E10_5_paired.csv'),('E11.1','E11_1_paired.csv'),('E11.2','E11_2_paired.csv'),('E14c','E14c_trials.csv')]:
 d=pd.read_csv(a.source/file);d['success']=d.outcome.isin(['ReachGoal','GOAL']);keys=['group','scenario']; w=d.pivot(index=keys,columns='method',values='success'); assert not w.isna().any().any(); common=w.all(axis=1); rd='risk_goal'; assert rd in w
 for m,g in d.groupby('method'):
  n=len(g);k=int(g.success.sum());c=binomtest(k,n).proportion_ci();summ.append(dict(stage=stage,method=m,n=n,success=k,rate=k/n,ci_low=c.low,ci_high=c.high))
 for (g,m),s in d.groupby(['group','method']):cats.append(dict(stage=stage,group=g,method=m,n=len(s),success=int(s.success.sum()),rate=s.success.mean()))
 for ref in w.columns.drop(rd):
  x=w[rd].astype(int);y=w[ref].astype(int); b=int(((x==1)&(y==0)).sum());c=int(((x==0)&(y==1)).sum());bc=binomtest(b,len(w)).proportion_ci(confidence_level=.975);cc=binomtest(c,len(w)).proportion_ci(confidence_level=.975);lo,hi=bc.low-cc.high,bc.high-cc.low;tests.append(dict(stage=stage,metric='success',reference=ref,subset='all',n=len(w),delta=(b-c)/len(w),ci_low=lo,ci_high=hi,effect=np.nan,p=binomtest(b,b+c).pvalue if b+c else 1.,rd_only=b,ref_only=c))
  metrics=['duration','path_3d','vertical_distance','mean_compute_ms'] if stage!='E14c' else ['navigation_sim_seconds','sampled_path_m','minimum_sampled_clearance','mean_completed_step_tracking_error_m','mean_compute_ms']
  for metric in metrics:
   z=d.pivot(index=keys,columns='method',values=metric);mask=common if metric not in ['mean_compute_ms','minimum_sampled_clearance'] else pd.Series(True,index=w.index)
   continuous(stage,metric,z.loc[mask,rd],z.loc[mask,ref],ref,'all' if mask.all() else 'all-method shared success')
   for m in [rd,ref]:
    q=z.loc[mask,m].dropna();metrics_summary.append(dict(stage=stage,metric=metric,method=m,subset='all' if mask.all() else 'all-method shared success',n=len(q),mean=q.mean(),sd=q.std(),median=q.median(),q1=q.quantile(.25),q3=q.quantile(.75)))

v=pd.read_csv(a.source/'E08_1_windows.csv');v=v[v.moving_valid_cv==True];g=v.groupby('person')[['cv_ADE','ecmh_ADE','cv_FDE','ecmh_FDE']].mean()
for m in ['ADE','FDE']:continuous('E08.1',m,g['ecmh_'+m],g['cv_'+m],'CV','person means; calibration reused')

s=pd.read_csv(a.source/'E12_social_episodes.csv');
for stage,d in s.groupby('stage'):
 w=d.pivot(index='scenario',columns='method',values='outcome');mask=(w=='ReachGoal').all(axis=1)
 for metric in ['min_swept_clearance','min_horizontal_distance','vertical_distance']:
  z=d.pivot(index='scenario',columns='method',values=metric)
  for ref in z.columns.drop('risk_goal'):continuous(stage+'_social',metric,z.loc[mask,'risk_goal'],z.loc[mask,ref],ref,'all-method shared success')
t=pd.DataFrame(tests);t['holm_p']=np.nan
for _,g in t.groupby(['stage','metric','subset']):
 idx=g.sort_values('p').index; t.loc[idx,'holm_p']=np.minimum(1,np.maximum.accumulate(t.loc[idx,'p'].to_numpy()*np.arange(len(idx),0,-1)))
pd.DataFrame(summ).to_csv(a.out/'success_summary.csv',index=False);pd.DataFrame(cats).to_csv(a.out/'category_summary.csv',index=False);t.to_csv(a.out/'paired_tests.csv',index=False);pd.DataFrame(metrics_summary).drop_duplicates().to_csv(a.out/'continuous_summary.csv',index=False)
print(t[t.metric.isin(['success','ADE','FDE','minimum_sampled_clearance','min_swept_clearance'])].to_string(index=False))
