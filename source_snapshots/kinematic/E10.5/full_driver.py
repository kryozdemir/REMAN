"""E10.5: frozen E10.4 risk-directed controller, full benchmark."""
import os, sys, json, hashlib, shutil, subprocess, tarfile, math, statistics
from pathlib import Path
from datetime import datetime
from collections import Counter

ROOT=Path.cwd(); BASE=ROOT/'hb_cf_ppo/ecmh_v2'
PILOT=BASE/'e10_4_risk_20261216_004858'
PRE=BASE/'e10_2_full_20261216_000819'
MODES=('cv_goal','ecmh_goal')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text())
def save(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); tmp.replace(p)
def verify(p,h):
    assert p.is_file() and sha(p)==h, f'Integrity failure: {p}'
def read_run(dest,ids,mode,checkpoint):
    ep=load(dest/'episodes.json'); st=load(dest/'steps.json'); su=load(dest/'summary.json')
    assert len(ep)==len(ids) and {e['scenario'] for e in ep}==set(ids),dest
    assert len(st)==sum(e['steps'] for e in ep),dest
    assert Counter(r['scenario'] for r in st)==Counter({e['scenario']:e['steps'] for e in ep}),dest
    assert su['policy_integrity']=='PASS' and su['ppo_training_steps']==0 and su['test_split_used'] is False,dest
    assert su['checkpoint_sha256']==checkpoint,dest
    assert all(r['decision']['e10_mode']==mode and r['decision']['e10_future_access'] is False for r in st),dest
    assert all(math.isfinite(r['compute_ms']) and r['compute_ms']>=0 for r in st),dest
    return ep,st

def describe(ep,st):
    success=[e for e in ep if e['outcome']=='ReachGoal']; times=sorted(r['compute_ms'] for r in st)
    def mean(k): return statistics.mean(e[k] for e in success) if success else None
    q=.95*(len(times)-1); i=int(q); p95=times[i]+(q-i)*(times[min(i+1,len(times)-1)]-times[i])
    return dict(episodes=len(ep),outcomes=dict(Counter(e['outcome'] for e in ep)),success_rate=len(success)/len(ep),steps=len(st),mean_compute_ms=statistics.mean(times),p95_compute_ms=p95,max_compute_ms=max(times),deadline_exceedance_count=sum(t>500 for t in times),mean_success_path_3d=mean('path_3d'),mean_success_duration=mean('duration'),vertical_steps=sum(e['vertical_steps'] for e in ep),goal_steps=sum(r['decision']['category']=='e10_goal_directed' for r in st))

EXPECTED={'worker.py': '471692b6ab398570b6726a9ad3e6e7936c0ecb0c2aa539fc4a2851bfeb87c6d2', 'goal_patch.py': 'b15f5937bb164a75be700536d307586ff637978e8facafbf678de5ffe46a32b6', 'pilot.py': 'd05ce9a17c814453152412aaa4f0207d67b67575cbd2deb2088e801e47d04828', 'frozen_runner.py': 'f83d780ddaaecb5aee06d12969ae95fb298fec28246f6bb485f22cc5ddc2f057'}
def audit(st):
    n=changed=0
    for r in st:
        a=r['decision']['e104_focus_audit']
        if a:
            assert a['risks'][str(a['focus'])]==min(a['risks'].values())
            n+=1; changed+=a['focus']!=a['nearest']
    return dict(focus_steps=n,changed_focus_steps=changed)

def main():
    pp=load(PILOT/'plan.json'); pre=load(PRE/'plan.json')
    assert pp['ids']==[24,31] and pp['new_runner_sha256']==EXPECTED
    assert pp['source_sha256']==pre['source_sha256'] and pp['original_runner_sha256']==pre['runner_sha256']
    for rel,h in pp['source_sha256'].items(): verify(ROOT/rel,h)
    for n,h in EXPECTED.items(): verify(PILOT/'runner'/n,h)
    for n,h in pre['runner_sha256'].items(): verify(PRE/'runner'/n,h)
    checkpoint=pp['source_sha256']['p09_results/3d/No_pred_3d.pt']
    verify(Path(os.environ['P09_CHECKPOINT']),checkpoint)
    pe,ps=read_run(PILOT/'ecmh_goal',[24,31],'ecmh_goal',checkpoint)
    assert all(e['outcome']=='ReachGoal' for e in pe); assert audit(ps)['changed_focus_steps']==13
    groups={}; refs={}
    for g,c in pre['groups'].items():
        ids=sorted(c['ids']); done=[24,31] if g=='hbs' else []
        assert set(done)<=set(ids)
        if c['split']=='t4': verify(Path(c['dataset']),c['sha256'])
        groups[g]=dict(c,ids=ids,pilot_ids=done,remaining_ids=sorted(set(ids)-set(done)))
        refs[g]={}
        for m in MODES:
            d=PRE/'combined'/g/m; ep=load(d/'episodes.json'); st=load(d/'steps.json')
            assert len(ep)==len(ids) and {e['scenario'] for e in ep}==set(ids)
            assert Counter(r['scenario'] for r in st)==Counter({e['scenario']:e['steps'] for e in ep})
            refs[g][m]=(ep,st)
    assert sum(len(c['ids']) for c in groups.values())==293
    assert sum(len(c['remaining_ids']) for c in groups.values())==291
    assert [sum(e['outcome']=='ReachGoal' for g in refs for e in refs[g][m][0]) for m in MODES]==[291,292]
    out=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else BASE/('e10_5_full_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    assert out.parent==BASE and out.name.startswith('e10_5_full_')
    runner=out/'runner'; runner.mkdir(parents=True,exist_ok=True)
    plan=dict(stage='E10.5',groups=groups,new_episodes=291,reused_episodes=2,source_sha256=pp['source_sha256'],runner_sha256=EXPECTED,independent_final_test=False)
    if (out/'plan.json').exists(): assert load(out/'plan.json')==plan
    else: save(out/'plan.json',plan)
    for n,h in EXPECTED.items():
        if not (runner/n).exists(): shutil.copy2(PILOT/'runner'/n,runner/n)
        verify(runner/n,h); compile((runner/n).read_text(),str(runner/n),'exec')
    shutil.copy2(Path(__file__).resolve(),out/'full_driver.py')
    desktop=Path.home()/'Masaüstü'; desktop=desktop if desktop.is_dir() else Path.home()
    archive=desktop/('ECMH_E10_5_results_'+out.name.removeprefix('e10_5_full_')+'.tar.gz')
    print('PREFLIGHT PASS | 291 new episodes | 2 pilot episodes reused',flush=True)
    print('RESUME DIRECTORY:',out,flush=True)
    results={}; pairs=[]; ae=[]; ast=[]
    try:
        for g,c in groups.items():
            dest=out/'new'/g/'ecmh_goal'; ids=c['remaining_ids']; marker=dest/'validated.json'
            if not marker.exists():
                if dest.exists(): dest.rename(dest.with_name(dest.name+'_incomplete_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
                (dest/'eval').mkdir(parents=True)
                env=dict(os.environ,E10_MODE='ecmh_goal',E05C_SPLIT=c['split'],E06F_IDS=','.join(map(str,ids)),HB04_OUT=str(dest),P107_MONITOR_DIR=str(dest/'eval'),P107_EVAL_LOG=str(dest/'evaluation.log'),P09_EPISODE_CSV=str(dest/'unused.csv'))
                if c['split']=='t4': env.update(HB08_DATASET=c['dataset'],HB08_DATA_SHA=c['sha256'])
                print('RUN',g,len(ids),flush=True)
                with (dest/'console.log').open('w') as log:
                    proc=subprocess.Popen([sys.executable,'-u',str(runner/'worker.py')],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                    for line in proc.stdout: print(line,end='',flush=True); log.write(line); log.flush()
                    assert proc.wait()==0,g
                ep,st=read_run(dest,ids,'ecmh_goal',checkpoint); audit(st)
                save(marker,{n:sha(dest/n) for n in ('episodes.json','steps.json','summary.json')})
            else:
                for n,h in load(marker).items(): verify(dest/n,h)
                ep,st=read_run(dest,ids,'ecmh_goal',checkpoint); audit(st)
            if g=='hbs': ep=pe+ep; st=ps+st
            ep=sorted(ep,key=lambda e:e['scenario']); st=sorted(st,key=lambda r:(r['scenario'],r['step']))
            assert len(ep)==len(c['ids']) and {e['scenario'] for e in ep}==set(c['ids'])
            combined=out/'combined'/g; combined.mkdir(parents=True,exist_ok=True)
            save(combined/'episodes.json',ep); save(combined/'steps.json',st)
            results[g]=dict(risk_goal=dict(describe(ep,st),**audit(st)),**{m:describe(*refs[g][m]) for m in MODES})
            maps={m:{e['scenario']:e for e in refs[g][m][0]} for m in MODES}
            for e in ep: pairs.append(dict(group=g,scenario=e['scenario'],risk_goal=e,**{m:maps[m][e['scenario']] for m in MODES}))
            ae.extend(ep); ast.extend(st); save(out/'partial_summary.json',results)
            print('DONE',g,results[g]['risk_goal']['outcomes'],flush=True)
        for rel,h in pp['source_sha256'].items(): verify(ROOT/rel,h)
        for n,h in EXPECTED.items(): verify(runner/n,h); verify(PILOT/'runner'/n,h)
        for n,h in pre['runner_sha256'].items(): verify(PRE/'runner'/n,h)
        for c in groups.values():
            if c['split']=='t4': verify(Path(c['dataset']),c['sha256'])
        assert len(pairs)==293 and len(ae)==293
        overall=dict(risk_goal=dict(describe(ae,ast),**audit(ast)))
        comparisons={}
        for m in MODES:
            overall[m]=describe([e for g in groups for e in refs[g][m][0]],[r for g in groups for r in refs[g][m][1]])
            counts=Counter((r[m]['outcome']=='ReachGoal',r['risk_goal']['outcome']=='ReachGoal') for r in pairs)
            comparisons[m]=dict(both=counts[True,True],reference_only=counts[True,False],risk_only=counts[False,True],neither=counts[False,False])
        save(out/'paired_episodes.json',pairs)
        save(out/'summary.json',dict(stage='E10.5',overall=overall,groups=results,paired_success=comparisons,source_integrity='PASS',new_episodes=291,reused_episodes=2,ppo_training_steps=0,independent_final_test=False))
        print('E10.5 COMPLETE',json.dumps(overall,indent=2),flush=True)
    finally:
        with tarfile.open(archive,'w:gz') as t:
            for p in sorted(out.rglob('*')):
                if p.is_file() and p.suffix in ('.json','.py','.log') and not any('_incomplete_' in part for part in p.relative_to(out).parts): t.add(p,arcname=str(p.relative_to(out)))
        print('ARCHIVE:',archive,flush=True); print('RESUME DIRECTORY:',out,flush=True)
if __name__=='__main__': main()
