"""E11.2 frozen-controller synthetic challenge benchmark; no tuning."""
import os, sys, json, hashlib, shutil, subprocess, tarfile, pickle
from pathlib import Path
from datetime import datetime
from collections import Counter
import statistics
ROOT=Path.cwd(); BASE=ROOT/'hb_cf_ppo/ecmh_v2'
PRE=BASE/'e10_2_full_20261216_000819'; RD=BASE/'e10_5_full_20261216_005344'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def load(p): return json.loads(p.read_text())
def save(p,x):
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,indent=2,allow_nan=False)); t.replace(p)
def verify(p,h): assert p.is_file() and sha(p)==h, str(p)
def ids_of(p):
    with p.open('rb') as f: raw=pickle.load(f)
    ids=list(map(int,raw[13])); assert len(ids)==len(raw[0])==len(set(ids)); return sorted(ids)
def make_benchmark(path):
    import numpy as np
    rng=np.random.default_rng(20261216)
    dt=.5; n=76; t=(np.arange(n)-5)*dt
    raw=[[] for _ in range(14)]; manifest=[]
    groups=('turn','speed_change','crossing','multiple','dense')
    for gi,group in enumerate(groups):
        for j in range(50):
            sid=11000+gi*50+j
            count=1 if gi<3 else (3 if gi==3 else 8)
            ego=np.column_stack([np.zeros(n),np.clip(t*2.,-5.,40.),np.zeros(n),np.full(n,2.),np.zeros(n),np.arange(n)*dt])

            ego[1:,3:5]=np.diff(ego[:,1:3],axis=0)/dt
            tracks=[]; params=[]
            for h in range(count):
                x=float(rng.uniform(9,33)); tc=x/4.1666667+float(rng.uniform(-.85,.85)); sign=float(rng.choice([-1,1])); speed=float(rng.uniform(.9,1.7)); angle=float(rng.uniform(-.45,.45)); change=tc-float(rng.uniform(.25,1.5))
                if gi==0: turn=float(rng.choice([-1,1])*rng.uniform(.7,1.5)); rate=0.
                elif gi==1: turn=0.; rate=float(rng.choice([-1,1])*rng.uniform(.55,1.0))
                elif gi==2: turn=0.; rate=0.
                else: turn=float(rng.uniform(-1.3,1.3)); rate=float(rng.uniform(-.7,.7))

                blend=np.clip((t-change)/1.0,0,1); blend=blend*blend*(3-2*blend)
                heading=sign*np.pi/2+angle+turn*blend
                v=np.clip(speed+rate*blend,.3,2.2)
                velocity=np.column_stack([v*np.cos(heading),v*np.sin(heading)])
                p=np.zeros((n,2)); p[1:]=np.cumsum((velocity[1:]+velocity[:-1])*.5*dt,axis=0)
                center=np.array([np.interp(tc,t,p[:,k]) for k in range(2)])
                p+=np.array([x,float(rng.uniform(-.35,.35))])-center
                vel=velocity.copy(); vel[1:]=np.diff(p,axis=0)/dt
                tracks.append(np.column_stack([np.full(n,h+1),p,vel,np.arange(n)*dt]))
                params.append(dict(x=x,cross_time=tc,speed=speed,turn=turn,speed_delta=rate,change_time=change))
            ped=np.stack(tracks,axis=1)
            raw[0].append([row[None,:] for row in ego]); raw[1].append([[0] for _ in t]); raw[2].append(list(ped)); raw[3].append(list(range(n))); raw[4].append([count]*n); raw[5].append([list(range(1,count+1)) for _ in t]); raw[6].append(list(range(1,count+1))); raw[8].append([np.empty((0,6)) for _ in t]); raw[9].append([0]*n); raw[10].append([[] for _ in t]); raw[11].append([0]); raw[13].append(sid)
            manifest.append(dict(scenario=sid,group=group,people=count,parameters=params))

    with path.open('wb') as f: pickle.dump(tuple(raw),f,protocol=4)
    save(path.with_suffix('.json'),dict(seed=20261216,dt=dt,frames=n,observation_frames=6,synthetic=True,scenarios=manifest))
    return list(raw[13])

CA_PATCH='''\n\ndef e112_ca_predictions(people,history):\n    result=nominal_predictions(people,history)\n    for i,p in people.items():\n        h=history[i]\n        if len(h)>=3:\n            v=(h[-1][1]-h[-2][1])/DT\n            a=(h[-1][1]-2*h[-2][1]+h[-3][1])/(DT*DT)\n            ts=DT*np.arange(1,4)[:,None]\n            result[i]=p[None,:]+ts*v+.5*ts**2*a\n    return result\n'''

def main():
    a,b=load(PRE/'plan.json'),load(RD/'plan.json'); assert a['source_sha256']==b['source_sha256']
    sources=b['source_sha256']; checkpoint=sources['p09_results/3d/No_pred_3d.pt']
    for rel,h in sources.items(): verify(ROOT/rel,h)
    verify(Path(os.environ['P09_CHECKPOINT']),checkpoint)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    out=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else BASE/('e11_2_challenge_'+stamp)
    assert out.parent==BASE and out.name.startswith('e11_2_challenge_')
    out.mkdir(parents=True,exist_ok=True)
    test=out/'challenge.cpkl'
    if not test.exists(): make_benchmark(test)
    ids=ids_of(test); assert ids==list(range(11000,11250))
    data_hashes={str(test):sha(test),str(test.with_suffix('.json')):sha(test.with_suffix('.json'))}
    modes={'cv_goal':(PRE,a,'cv_goal'),'ca_goal':(PRE,a,'ca_goal'),'ecmh_goal':(PRE,a,'ecmh_goal'),'risk_goal':(RD,b,'ecmh_goal')}
    runner_hashes={}
    for m,(ref,p,mode) in modes.items():
        runner=out/'runners'/m; runner.mkdir(parents=True,exist_ok=True)
        runner_hashes[m]={}
        for name,h in p['runner_sha256'].items():
            verify(ref/'runner'/name,h)
            content=(ref/'runner'/name).read_text()
            if m=='ca_goal' and name=='goal_patch.py':
                anchor='cv=nominal_predictions(people,history)'
                assert content.count(anchor)==1
                content=content.replace(anchor,'cv=e112_ca_predictions(people,history)')+CA_PATCH
            dest=runner/name
            if dest.exists(): assert dest.read_text()==content
            else: dest.write_text(content)
            compile(content,str(dest),'exec'); runner_hashes[m][name]=sha(dest)
            if not (m=='ca_goal' and name=='goal_patch.py'): verify(dest,h)
    plan=dict(stage='E11.2',dataset=str(test),dataset_hashes=data_hashes,ids=ids,source_sha256=sources,runner_hashes=runner_hashes,synthetic=True,independent_real_human_test=False,seed=20261216,new_episodes=4*len(ids),ppo_training_steps=0)
    if (out/'plan.json').exists(): assert load(out/'plan.json')==plan
    else: save(out/'plan.json',plan)
    shutil.copy2(Path(__file__).resolve(),out/'driver.py')
    desktop=Path.home()/'Masaüstü'; desktop=desktop if desktop.is_dir() else Path.home()
    archive=desktop/('ECMH_E11_2_results_'+out.name.removeprefix('e11_2_challenge_')+'.tar.gz')
    print('PREFLIGHT PASS | 250 synthetic scenarios | 1000 episodes',flush=True)
    print('RESUME DIRECTORY:',out,flush=True)
    results={}; records={}
    try:
        for m,(_,p,mode) in modes.items():
            dest=out/m; marker=dest/'validated.json'
            if marker.exists():
                for n,h in load(marker).items(): verify(dest/n,h)
            else:
                if dest.exists(): dest.rename(dest.with_name(m+'_incomplete_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
                (dest/'eval').mkdir(parents=True)
                env=dict(os.environ,E10_MODE=mode,E05C_SPLIT='t4',E06F_IDS=','.join(map(str,ids)),HB08_DATASET=str(test),HB08_DATA_SHA=data_hashes[str(test)],HB04_OUT=str(dest),P107_MONITOR_DIR=str(dest/'eval'),P107_EVAL_LOG=str(dest/'evaluation.log'),P09_EPISODE_CSV=str(dest/'unused.csv'))
                with (dest/'console.log').open('w') as log:
                    proc=subprocess.Popen([sys.executable,'-u',str(out/'runners'/m/'worker.py')],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                    for line in proc.stdout: print(line,end='',flush=True); log.write(line); log.flush()
                    assert proc.wait()==0,m
            ep=load(dest/'episodes.json'); st=load(dest/'steps.json'); su=load(dest/'summary.json')
            assert len(ep)==len(ids) and {e['scenario'] for e in ep}==set(ids)
            assert Counter(r['scenario'] for r in st)==Counter({e['scenario']:e['steps'] for e in ep})
            assert su['policy_integrity']=='PASS' and su['ppo_training_steps']==0 and su['checkpoint_sha256']==checkpoint
            assert all(r['decision']['e10_mode']==mode and r['decision']['e10_future_access'] is False for r in st)


            if m=='risk_goal':
                for r in st:
                    audit=r['decision']['e104_focus_audit']
                    if audit: assert audit['risks'][str(audit['focus'])]==min(audit['risks'].values())
            save(marker,{n:sha(dest/n) for n in ('episodes.json','steps.json','summary.json')})
            times=sorted(r['compute_ms'] for r in st); q=.95*(len(times)-1); i=int(q)
            ok=[e for e in ep if e['outcome']=='ReachGoal']
            results[m]=dict(outcomes=dict(Counter(e['outcome'] for e in ep)),episodes=len(ep),success_rate=len(ok)/len(ep),mean_compute_ms=statistics.mean(times),p95_compute_ms=times[i]+(q-i)*(times[min(i+1,len(times)-1)]-times[i]),max_compute_ms=max(times),deadline_exceedances=sum(t>500 for t in times),mean_success_duration=statistics.mean(e['duration'] for e in ok) if ok else None,mean_success_path_3d=statistics.mean(e['path_3d'] for e in ok) if ok else None,vertical_steps=sum(e['vertical_steps'] for e in ep))
            records[m]={e['scenario']:e for e in ep}; save(out/'partial_summary.json',results); print(m,results[m],flush=True)
        for rel,h in sources.items(): verify(ROOT/rel,h)
        for p,h in data_hashes.items(): verify(Path(p),h)
        for m,(_,p,_) in modes.items():
            for n,h in runner_hashes[m].items(): verify(out/'runners'/m/n,h)
        save(out/'paired_episodes.json',[dict(scenario=i,**{m:records[m][i] for m in modes}) for i in ids])
        group_results={g:{m:dict(Counter(records[m][i]['outcome'] for i in ids if (i-11000)//50==g)) for m in modes} for g in range(5)}
        save(out/'group_results.json',group_results)
        save(out/'summary.json',dict(stage='E11.2',actual_dataset='synthetic_challenge',independent_real_human_test=False,source_integrity='PASS',ppo_training_steps=0,overall=results))
        print('E11.2: PASS',flush=True)
    finally:
        with tarfile.open(archive,'w:gz') as t:
            for p in sorted(out.rglob('*')):
                if p.is_file() and p.suffix in ('.json','.py','.log','.cpkl'): t.add(p,arcname=str(p.relative_to(out)))
        print('ARCHIVE:',archive,flush=True)
if __name__=='__main__': main()
