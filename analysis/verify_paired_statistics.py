import pandas as pd, numpy as np
from scipy.stats import wilcoxon,rankdata,binomtest
from pathlib import Path
from scipy.stats import beta
import argparse
parser=argparse.ArgumentParser()
parser.add_argument("audit_dir",type=Path,help="Extracted M01_Master_Audit directory")
args=parser.parse_args()
src=args.audit_dir
t=Path(__file__).resolve().parent/'results_sources'
cont=pd.read_csv(t/'T06_paired_continuous_tests.csv')
binary=pd.read_csv(t/'T03_paired_success_tests.csv')
data={s:pd.read_csv(src/f'{s.replace(".","_")}_paired.csv') for s in ['E10.5','E11.1','E11.2']}
data['E14c']=pd.read_csv(src/'E14c_trials.csv')
social=pd.read_csv(src/'E12_social_episodes.csv')
for s in ['E11_1','E11_2']: data[s+'_social']=social[social.stage==s]
names={'CV':'cv_goal','CA':'ca_goal','ECMH':'ecmh_goal','REMAN':'risk_goal'}
def values(stage,metric,subset):
 d=data[stage]
 idx=['group','scenario'] if 'group' in d else ['scenario']
 w=d.pivot(index=idx,columns='method',values=metric)
 if 'shared success' in subset:
  good=d.pivot(index=idx,columns='method',values='outcome').eq('GOAL' if stage=='E14c' else 'ReachGoal').all(axis=1)
  w=w.loc[good]
 return w
def holm(p):
 out=np.zeros(len(p)); ix=np.argsort(p)
 out[ix]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*np.array(p)[ix]))
 return out
checks=[]
for i,r in binary.iterrows():
 w=values(r.stage,'outcome','all').eq('GOAL' if r.stage=='E14c' else 'ReachGoal'); aa=w.risk_goal; bb=w[names[r.reference]]
 b=int((aa&~bb).sum()); c=int((bb&~aa).sum()); p=binomtest(b,b+c,.5).pvalue if b+c else 1.
 checks.append(dict(stage=r.stage,metric='success',reference=r.reference,n=len(w),delta=(b-c)/len(w),effect=np.nan,recomputed_p=p,stored_p=r.p,pass_n=len(w)==r.n,pass_delta=np.isclose((b-c)/len(w),r.delta,atol=1e-12),pass_p=np.isclose(p,r.p,atol=1e-14,rtol=1e-9),pass_effect=True,pass_discordants=b==r.rd_only and c==r.ref_only))
for i,r in cont.iterrows():
 if r.stage=='E08.1':
  d=pd.read_csv(src/'E08_1_windows.csv'); d=d[d.moving_valid_cv==True]; w=d.groupby('person')[[f'ecmh_{r.metric}',f'cv_{r.metric}']].mean()
  x=(w.iloc[:,0]-w.iloc[:,1]).to_numpy()
 else:
  w=values(r.stage,r.metric,r.subset); x=(w[names[r.proposed]]-w[names[r.reference]]).to_numpy()

 z=x[x!=0]
 if len(z)==0: p,e=1.,0.
 else:
  p=wilcoxon(x,method='auto',alternative='two-sided',zero_method='wilcox').pvalue
  ranks=rankdata(abs(z)); e=np.sum(ranks*np.sign(z))/sum(ranks)
 checks.append(dict(stage=r.stage,metric=r.metric,reference=r.reference,n=len(x),delta=x.mean(),effect=e,recomputed_p=p,stored_p=r.p,pass_n=len(x)==r.n,pass_delta=np.isclose(x.mean(),r.delta,atol=1e-12),pass_p=np.isclose(p,r.p,atol=1e-14,rtol=1e-9),pass_effect=np.isclose(e,r.effect,atol=1e-10),pass_discordants=True))
c=pd.DataFrame(checks); c.to_csv(t.parent/'statistical_recheck.csv',index=False)
print(c[['pass_n','pass_delta','pass_p','pass_effect','pass_discordants']].sum(),len(c))
print(c[~c[['pass_n','pass_delta','pass_p','pass_effect','pass_discordants']].all(axis=1)].to_string(index=False))
for df in (cont,binary):
 for _,a in df.groupby(['stage','metric','subset']):
  assert np.allclose(holm(a.p),a.holm_p,rtol=1e-8,atol=1e-14)
print('Holm correction checked for all groups')

def cp(k,n):
    a=.0125
    return (beta.ppf(a,k,n-k+1) if k else 0., beta.ppf(1-a,k+1,n-k) if k<n else 1.)
ci=[]
for r in binary.itertuples():
    l1,h1=cp(int(r.rd_only),int(r.n)); l2,h2=cp(int(r.ref_only),int(r.n))
    ci.append(np.allclose([l1-h2,h1-l2],[r.ci_low,r.ci_high],atol=1e-12))
assert all(ci)
print("Binary confidence intervals verified:",sum(ci),"/",len(ci))
assert c.filter(like="pass_").all().all()
print("ALL CHECKS PASS")
