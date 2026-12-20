"""E10.1: frozen-policy Oracle and independent goal-directed candidate pilot.
Run from project root in crowdnav39. No existing file is modified.
"""
import os, sys, json, hashlib, shutil, subprocess, tarfile
from pathlib import Path
from datetime import datetime
from collections import Counter

ROOT=Path.cwd(); BASE=ROOT/'hb_cf_ppo/ecmh_v2'
PRE=BASE/'e09_1_proactive_20261215_230657'
FROZEN=ROOT/'hb_cf_ppo/hb07/freeze_v1/hb_cf_ppo_v1.py'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text())
def save(p,o): p.write_text(json.dumps(o,indent=2,allow_nan=False))


PATCH=r'''
def e10_truth(env,people,cv):
    # Oracle restricted to currently visible persons; hold last valid position
    # on disappearance. Extended dataset frames are simulator truth, not new observations.
    f=int(env.frame); pose=env.peds.true_pose; mask=env.peds.mask
    assert pose.shape[:2]==mask.shape[:2]
    result={}
    for i,p in people.items():
        assert np.allclose(np.asarray(pose[f,i,:2],dtype=float),p,atol=1e-5)
        last=p.copy(); path=[]
        for k in range(1,4):
            if f+k<len(pose) and bool(mask[f+k,i]):
                last=np.asarray(pose[f+k,i,:2],dtype=float).copy()
            path.append(last.copy())
        result[i]=np.asarray(path)
    return [('oracle_visible',1.,result)]

def e10_hypotheses(model,people,history,cv):
    eligible=[i for i in people if len(history[i])==3]
    if not eligible: return [('cv',1.,cv)]
    # Same focus rule and AU as E05c. Full examined union, not E05c's relaxed gate.
    focus=min(eligible,key=lambda i:np.linalg.norm(people[i]-xy(E10_ENV.robot)))
    past=np.asarray([p for _,p in history[focus]])
    yy,ww,center,spread,R,origin=model.prepare(past)
    paths,mass=model.adaptive(yy,ww,center)
    fs=[('cv',1.,cv)]
    for j,h in enumerate(paths):
        pred={i:p.copy() for i,p in cv.items()}
        pred[focus]=origin+h@R.T
        fs.append((str(j),1.,pred))
    return fs

def e10_goal(env,people,fs,initial):
    # Three-step receding-horizon library, independent of PPO forward speed.
    # Actual clip_action and robot.step are used, no alternate dynamics.
    assert env.robot.kinematics=='unicycle', env.robot.kinematics
    goal=np.array([float(env.robot.gx),float(env.robot.gy),GOAL_ALTITUDE])
    start=np.array([*xy(env.robot),float(env.robot.z)])
    rh,rr=float(env.peds.radius),float(env.robot.radius)
    candidates=[]
    offsets=(0.,-np.pi/4,np.pi/4,-np.pi/2,np.pi/2)
    speeds=(0.,0.5,1.)
    targets=sorted(set([GOAL_ALTITUDE,float(start[2]),min(3.5,start[2]+1.5),max(.5,start[2]-1.5)])) if people else [GOAL_ALTITUDE]
    # clip_action defines how raw commands map to physical speed and rotation.
    for target in targets:
      for offset in offsets:
       for fraction in speeds:
        robot=copy.copy(env.robot)
        robot.generated_traj_UptoNow=env.robot.generated_traj_UptoNow.clone()
        tr=[start.copy()]; actions=[]
        for k in range(3):
            delta=goal[:2]-xy(robot); dist=float(np.linalg.norm(delta))
            heading=float(np.arctan2(delta[1],delta[0])) if dist>1e-8 else float(robot.theta)
            turn=float((heading+offset-float(robot.theta)+np.pi)%(2*np.pi)-np.pi)
            speed=min(float(robot.v_pref)*fraction,dist/DT)
            vz=float(np.clip((target-float(robot.z))/DT,-1.,1.))
            a=np.array([speed,turn,vz],dtype=np.float32)
            clipped=robot.policy.clip_action(a[:2].copy(),robot.v_pref)
            assert hasattr(clipped,'v') and hasattr(clipped,'r')
            assert -1e-6<=float(clipped.v)<=float(robot.v_pref)+1e-6,clipped
            robot.z,robot.vz=advance_z(float(robot.z),vz,DT,locked=False)
            robot.step(clipped)
            tr.append(np.array([*xy(robot),float(robot.z)])); actions.append(a.tolist())
        clear=[]
        for _,_,pred in fs:
            for i,p in people.items():
                pp=np.vstack([p,pred[i]])
                for k in range(3):
                    clear.append(float(swept_clearance(tr[k],tr[k+1],pp[k],pp[k+1],rh,rr)))
        cmin=min(clear) if clear else None
        progress=float(np.linalg.norm(start-goal)-np.linalg.norm(tr[-1]-goal))
        candidates.append(dict(name='goal_directed',strategy='goal_directed',action=actions[0],schedule=[a[2] for a in actions],clearance=cmin,progress=progress,branches=len(fs),final_z=float(tr[-1][2]),offset=float(offset),fraction=fraction,target_z=float(target)))
    feasible=[c for c in candidates if (c['clearance'] is None or c['clearance']>=HB_MARGIN) and c['progress']>1e-8]
    if not feasible: return None,len(candidates)
    best=max(feasible,key=lambda c:(c['progress'],-abs(c['final_z']-GOAL_ALTITUDE),c['clearance'] if c['clearance'] is not None else 0.))
    return dict(best,category='e10_goal_directed',margin_satisfied=True if people else None,evaluated_candidates=len(candidates),evaluated_branches=len(candidates)*len(fs)),len(candidates)

def e10_select(policy,env,obs,people,history,initial,model,base):
    global E10_ENV
    E10_ENV=env
    mode=os.environ['E10_MODE']; cv=nominal_predictions(people,history)
    if mode.startswith('oracle'):
        fs=e10_truth(env,people,cv)
    elif mode=='ecmh_goal':
        fs=e10_hypotheses(model,people,history,cv)
    else:
        fs=[('cv',1.,cv)]
    if mode=='oracle_ppo':
        d=choose_closed_loop(policy,env,obs,people,fs,initial) if people else base
        d=dict(d,e10_mode=mode,e10_future_access=True)
    else:
        d,n=e10_goal(env,people,fs,initial)
        if d is None:
            d=choose_closed_loop(policy,env,obs,people,fs,initial) if people else base
            d=dict(d,e10_fallback=True,e10_goal_candidates=n)
        else:
            d=dict(d,e10_fallback=False,e10_goal_candidates=n)
        d.update(e10_mode=mode,e10_future_access=mode.startswith('oracle'),e10_hypotheses=len(fs))
    return d
'''

WORKER=r"""
import os,hashlib
from pathlib import Path
from frozen_runner import build
from hb_cf_ppo.ecmh_e05b import AU
from hb_cf_ppo.ecmh_e05c import progressive
from ped_pred.DataLoader import DataLoader
frozen=Path('hb_cf_ppo/hb07/freeze_v1/hb_cf_ppo_v1.py')
assert hashlib.sha256(frozen.read_bytes()).hexdigest()=='41b0424f4006e149135af0f90594eaaf2ca775375270f288a19e58be878ab909'
ids=set(map(int,os.environ['E06F_IDS'].split(',')))
split=os.environ['E05C_SPLIT']
if split=='t4':
    dataset=Path(os.environ['HB08_DATASET']).resolve()
    assert hashlib.sha256(dataset.read_bytes()).hexdigest()==os.environ['HB08_DATA_SHA']
    original=DataLoader.load_preprocessed
    def controlled(self,data_file):
        assert self.phase=='val'; self.data_file=str(dataset); original(self,str(dataset)); assert ids<=set(self.scenario_num_list)
    DataLoader.load_preprocessed=controlled
text=build(frozen.read_text())
patch=Path(__file__).with_name('goal_patch.py').read_text()
anchor='def hb07a_evaluate('
assert text.count(anchor)==1
text=text.replace(anchor,patch+'\n'+anchor)
# Replace the previous controller decision block, rather than evaluate it twice.
lo=text.index('                focus = None\n',text.index(anchor))
hi=text.index('                identical(obs,obs_before)',lo)
text=text[:lo]+'''                eligible=[i for i in people if len(history[i])==3]
                focus=min(eligible,key=lambda i:np.linalg.norm(people[i]-robot_before)) if eligible else None
                a=initial[1][0].cpu().numpy().copy()
                a[2]=toward_goal_z(z_before)
                base=dict(name='no_visible_people',strategy='nominal',action=a.tolist(),category='no_visible_people',clearance=None,margin_satisfied=None,evaluated_candidates=0,evaluated_branches=0)
                decision=e10_select(policy,env,obs,people,history,initial,model,base)

'''+text[hi:]
text=text.replace('E07a_causal_cv_gate_v1','E10_1_'+os.environ['E10_MODE'])
exec(compile(text,str(frozen),'exec'),{'__name__':'__main__','__file__':str(frozen.resolve()),'AU':AU,'progressive':progressive,'E05C_IDS':ids,'E05C_SPLIT':split})
"""

def main():
    plan=load(PRE/'experiment_plan.json'); paired=load(PRE/'paired_episodes.json')
    for rel,h in plan['source_sha256'].items(): assert sha(ROOT/rel)==h,rel
    for name,h in plan['runner_sha256'].items(): assert sha(PRE/'runner'/name)==h,name
    assert sha(FROZEN)=='41b0424f4006e149135af0f90594eaaf2ca775375270f288a19e58be878ab909'
    groups={}
    for g,c in plan['conditions'].items():
        rows=[r for r in paired if r['group']==g]
        bad=[r['scenario'] for r in rows if r['ecmh_proactive']['outcome']!='ReachGoal' and r['cv_proactive']['outcome']!='ReachGoal']
        good=sorted(r['scenario'] for r in rows if r['ecmh_proactive']['outcome']=='ReachGoal' and r['cv_proactive']['outcome']=='ReachGoal')
        groups[g]=dict(c,ids=sorted(bad+[good[len(good)//2]]))
        if c['split']=='t4': assert sha(Path(c['dataset']))==c['sha256']
    assert sum(len(c['ids']) for c in groups.values())==30
    modes=['oracle_ppo','oracle_goal','cv_goal','ecmh_goal']
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S'); out=BASE/('e10_1_goal_'+stamp); runner=out/'runner'; runner.mkdir(parents=True)
    shutil.copy2(PRE/'runner/frozen_runner.py',runner/'frozen_runner.py')
    shutil.copy2(Path(__file__).resolve(),runner/'pilot.py')
    (runner/'goal_patch.py').write_text(PATCH); (runner/'worker.py').write_text(WORKER)
    for p in runner.glob('*.py'): compile(p.read_text(),str(p),'exec')
    save(out/'plan.json',dict(groups=groups,modes=modes,episodes=120,development_only=True,source_sha256=plan['source_sha256'],runner_sha256={p.name:sha(p) for p in runner.glob('*.py')}))
    result={}
    desktop=Path.home()/'Masaüstü'; desktop=desktop if desktop.is_dir() else Path.home()
    archive=desktop/('ECMH_E10_1_results_'+stamp+'.tar.gz')
    try:
      for g,c in groups.items():
       result[g]={}
       for m in modes:
        dest=out/g/m; (dest/'eval').mkdir(parents=True)
        env=dict(os.environ,E10_MODE=m,E05C_SPLIT=c['split'],E06F_IDS=','.join(map(str,c['ids'])),HB04_OUT=str(dest),P107_MONITOR_DIR=str(dest/'eval'),P107_EVAL_LOG=str(dest/'evaluation.log'),P09_EPISODE_CSV=str(dest/'unused.csv'))
        if c['split']=='t4': env.update(HB08_DATASET=c['dataset'],HB08_DATA_SHA=c['sha256'])
        print('RUN',g,m,c['ids'],flush=True)
        with (dest/'console.log').open('w') as log:
            p=subprocess.Popen([sys.executable,'-u',str(runner/'worker.py')],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in p.stdout: print(line,end='',flush=True); log.write(line); log.flush()
            assert p.wait()==0,(g,m)
        ep=load(dest/'episodes.json'); st=load(dest/'steps.json'); su=load(dest/'summary.json')
        assert {e['scenario'] for e in ep}==set(c['ids']) and len(ep)==len(c['ids'])
        assert su['policy_integrity']=='PASS' and su['ppo_training_steps']==0
        assert len(st)==sum(e['steps'] for e in ep)
        assert all(r['decision']['e10_mode']==m and r['decision']['e10_future_access']==m.startswith('oracle') for r in st)
        result[g][m]=dict(episodes=ep,outcomes=dict(Counter(e['outcome'] for e in ep)),goal_steps=sum(r['decision']['category']=='e10_goal_directed' for r in st))
        save(out/'partial_summary.json',result)
      summary={m:dict(Counter(e['outcome'] for g in result for e in result[g][m]['episodes'])) for m in modes}
      pairs=[r for r in paired if r['scenario'] in groups[r['group']]['ids']]
      save(out/'baseline_pairs.json',pairs); save(out/'summary.json',dict(overall=summary,groups=result,independent_final_test=False))
      print('E10.1 COMPLETE',summary,flush=True)
    finally:
      with tarfile.open(archive,'w:gz') as t:
        for p in sorted(out.rglob('*')):
          if p.is_file() and p.suffix in ('.json','.py','.log'): t.add(p,arcname=str(p.relative_to(out)))
      print('ARCHIVE:',archive,flush=True)
if __name__=='__main__': main()
