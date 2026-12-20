import argparse, tarfile, json, csv, hashlib, collections, pathlib, statistics
p=argparse.ArgumentParser();p.add_argument('--source',default='/mnt/data');p.add_argument('--out',default=str(pathlib.Path(__file__).parent));a=p.parse_args();src=pathlib.Path(a.source);out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
patterns={'E08.1':'ECMH_E08_1_results*','E10.5':'ECMH_E10_5_results*','E11.1':'ECMH_E11_1_results*','E11.2':'ECMH_E11_2_results*','E12':'e12_social_*.tar.gz','E14c':'E14c_results_20261217_043317*','E14c_code':'E14c_main_code.tar.gz'}
archives={k:next(iter(sorted(src.glob(v)))) for k,v in patterns.items()}; ts={k:tarfile.open(v) for k,v in archives.items()}
def read(k,n):return json.load(ts[k].extractfile(n))
def save(n,r):
 r=list(r); keys=list(dict.fromkeys(k for x in r for k in x));
 with (out/n).open('w',newline='') as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows([{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in x.items()} for x in r])
def sha(b):return hashlib.sha256(b).hexdigest()
rows=[]; checks=[]
def check(name,ok,detail=''):checks.append(dict(check=name,status='PASS' if ok else 'FAIL',detail=detail))
for stage,n,methods in [('E10.5',293,['cv_goal','ecmh_goal','risk_goal']),('E11.1',58,['cv_goal','ecmh_goal','risk_goal']),('E11.2',250,['cv_goal','ca_goal','ecmh_goal','risk_goal'])]:
 r=read(stage,'paired_episodes.json');check(stage+' paired count and unique keys',len(r)==n==len({(x.get('group',''),x['scenario']) for x in r}),str(len(r)))
 for m in methods:
  for x in r:
   e=x[m];check_ok=e['scenario']==x['scenario'];assert check_ok
   rows.append(dict(stage=stage,group=x.get('group',str((x['scenario']-11000)//50) if stage=='E11.2' else 'historical'),method=m,**e))
  if stage!='E10.5':check(stage+' '+m+' paired vs raw', [x[m] for x in r]==read(stage,m+'/episodes.json'))

 plan=read(stage,'plan.json'); hashes=plan.get('runner_hashes',{});
 for m,files in hashes.items():
  if not isinstance(files,dict):continue
  for f,h in files.items():
   path=f'runners/{m}/{f}'
   if path in ts[stage].getnames():check(stage+' '+path,sha(ts[stage].extractfile(path).read())==h)
 save(stage.replace('.','_')+'_paired.csv',[x for x in rows if x['stage']==stage])
g=read('E14c','E14c_Main/results.json');attempts=read('E14c','E14c_Main/all_attempts.json');check('E14c unique trials',len(g)==75==len({(x['scenario'],x['method']) for x in g}));check('E14c complete pairs',all(len({x['method'] for x in g if x['scenario']==s})==3 for s in {x['scenario'] for x in g}));check('E14c attempts retained',len(attempts)==76,str(collections.Counter(x['outcome'] for x in attempts)));check('E14c no missing telemetry',all(x['missing_px4_substeps']==0 for x in g));check('E14c all landed',all(x['landed'] for x in g));cfg=read('E14c','E14c_Main/frozen_config.json');
for f,h in cfg['code_sha256'].items():
 if f in ts['E14c_code'].getnames():check('E14c code '+f,sha(ts['E14c_code'].extractfile(f).read())==h)
 for x in g:
  path='E14c_Main/'+x['attempt_path']+'/'+f
  if path in ts['E14c'].getnames():check('E14c trial '+x['scenario']+' '+x['method']+' '+f,sha(ts['E14c'].extractfile(path).read())==h)
check('E14c scenario archive hash',sha(ts['E14c'].extractfile('E14c_Main/scenarios.json').read())==cfg['scenario_sha256'])
save('E14c_trials.csv',g);save('E14c_attempts.csv',attempts)
for x in g:rows.append(dict(stage='E14c',**x))
summ=[]
for stage in ['E10.5','E11.1','E11.2','E14c']:
 for m in sorted({x['method'] for x in rows if x['stage']==stage}):
  rr=[x for x in rows if x['stage']==stage and x['method']==m]; c=collections.Counter(x['outcome'] for x in rr);s=c['GOAL']+c['ReachGoal'];summ.append(dict(stage=stage,method=m,n=len(rr),success=s,success_pct=100*s/len(rr),outcomes=dict(c)))
save('navigation_counts.csv',summ)
w=read('E08.1','window_records.json');moving=[x for x in w if x['moving_valid_cv']];check('E08.1 window counts',len(w)==2771 and len(moving)==2560 and len({x['person'] for x in moving})==145);save('E08_1_windows.csv',w)
social=[]
for group in ['E11_1','E11_2']:
 for m in ['cv_goal','ca_goal','ecmh_goal','risk_goal']:
  path=f'{group}/{m}/social_episodes.json'
  if path in ts['E12'].getnames():social.extend(dict(stage=group,method=m,**x) for x in read('E12',path))
save('E12_social_episodes.csv',social)
save('checks.csv',checks);save('source_manifest.csv',[dict(stage=k,archive=v.name,bytes=v.stat().st_size,sha256=sha(v.read_bytes())) for k,v in archives.items()]);
print(json.dumps({'navigation':summ,'prediction':{k:statistics.mean(x[k] for x in moving) for k in ['cv_ADE','ecmh_ADE','cv_FDE','ecmh_FDE']},'social_rows':len(social),'checks':dict(collections.Counter(x['status'] for x in checks)),'failures':[x for x in checks if x['status']=='FAIL'][:20]},indent=2))
