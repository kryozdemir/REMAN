#!/usr/bin/env python3
"""E14 matched, resumable SITL trials. Never rerun scientific outcomes."""
import os,sys,json,time,subprocess,math,hashlib,tarfile,statistics,csv
from pathlib import Path
from scenarios import build
CODE=Path(__file__).resolve().parent
BASE=Path.home()/'RD_ECMH_Gazebo_E13'
OUT=BASE/'E14c_Main'
C='rd_ecmh_px4_gui'
DOCKER=['sudo','-n','docker']
VALID={'GOAL','CLEARANCE_VIOLATION','TIMEOUT'}

def call(args,timeout=30,check=True):
    return subprocess.run(args,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout,check=check).stdout

def docker(*args,**kw):return call(DOCKER+list(args),**kw)

def save(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(p)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def spawn(case,attempt):
    for h in case['tracks']:
        name=h['name']; x=h['x'];y=h['y']
        sdf=f'''<sdf version="1.9"><model name="{name}"><static>true</static><pose>{x} {y} 0 0 0 0</pose><link name="body"><pose>0 0 0.9 0 0 0</pose><collision name="collision"><geometry><capsule><radius>0.35</radius><length>1.10</length></capsule></geometry></collision><visual name="visual"><geometry><capsule><radius>0.35</radius><length>1.10</length></capsule></geometry><material><ambient>0.6 0.3 0.2 1</ambient><diffuse>0.6 0.3 0.2 1</diffuse></material></visual></link></model></sdf>'''
        path=f'/tmp/{name}.sdf'
        subprocess.run(DOCKER+['exec','-i',C,'sh','-c',f'cat > {path}'],input=sdf,text=True,check=True,timeout=20)
        ret=docker('exec',C,'gz','service','-s','/world/default/create/blocking','--reqtype','gz.msgs.EntityFactory','--reptype','gz.msgs.Boolean','--timeout','10000','--req',f'sdf_filename: "{path}"',timeout=20)
        if 'data: true' not in ret:raise RuntimeError('Spawn '+name+': '+ret)
        (attempt/f'{name}.sdf').write_text(sdf)

def readiness():
    end=time.monotonic()+120
    while time.monotonic()<end:
        try:
            s=docker('exec',C,'gz','service','-l',timeout=8)
            if all('/world/default/'+name in s for name in ['control','create/blocking','set_pose_vector']):
                return s
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):pass
        time.sleep(2)
    raise TimeoutError('Gazebo world services')

def summarize(d,rc):
    p=d/'pilot_summary.json'; r=json.loads(p.read_text()) if p.exists() else {'outcome':'TECHNICAL_ERROR','landed':False,'error':'no pilot summary'}
    if rc!=0 or r.get('outcome') not in VALID or not r.get('landed'):
        r['reported_outcome']=r.get('outcome');r['outcome']='TECHNICAL_ERROR'
    ctrl=d/'live_decision_results.json'; trace=d/'flight_trace.jsonl'
    if ctrl.exists():
        a=json.loads(ctrl.read_text());times=[x['compute_ms'] for x in a['steps']]
        if times:r.update(decisions=len(times),mean_compute_ms=statistics.mean(times),max_compute_ms=max(times),deadline_misses=sum(t>500 for t in times))
        if a.get('policy_integrity')!='PASS' or a.get('ppo_training_steps')!=0:r['outcome']='TECHNICAL_ERROR'
    elif r['outcome'] in VALID:r['outcome']='TECHNICAL_ERROR'
    if trace.exists():
        rows=[json.loads(l) for l in trace.read_text().splitlines() if l.strip()]
        if rows:
            pts=[x['gazebo']['x500_0']['position'] for x in rows]
            first=json.loads((d/'obs_000.json').read_text())
            end=rows[-1]['sim_time']
            errs=[math.dist(x['gazebo']['x500_0']['position'],x['target_enu']) for x in rows if x['substep']==9]
            path_pts=[r['initial_gazebo_position']]+pts if 'initial_gazebo_position' in r else pts
            r.update(navigation_sim_seconds=end-first['sim_time'],sampled_path_m=sum(math.dist(a,b) for a,b in zip(path_pts,path_pts[1:])),final_goal_distance_m=math.dist(pts[-1],first['goal']),mean_completed_step_tracking_error_m=statistics.mean(errs) if errs else None,physics_samples=len(rows))
    if r['outcome'] in VALID and (not trace.exists() or not r.get('physics_samples') or not r.get('decisions')):
        r['reported_outcome']=r['outcome'];r['outcome']='TECHNICAL_ERROR';r['error']='Missing required trace or decision records'
    r['return_code']=rc
    return r

def report():
    rows=[];attempt_rows=[]
    for p in sorted((OUT/'trials').glob('*/*/attempt_*/result.json')):
        r=json.loads(p.read_text());r['attempt_path']=str(p.parent.relative_to(OUT));attempt_rows.append(r)
    for case in manifest['cases']:
        for method in case['method_order']:
            a=[r for r in attempt_rows if r.get('scenario')==case['id'] and r.get('method')==method]
            valid=[r for r in a if r['outcome'] in VALID]
            assert len(valid)<=1
            rows.append(valid[0] if valid else (a[-1] if a else dict(scenario=case['id'],group=case['group'],method=method,outcome='PENDING')))
    save(OUT/'results.json',rows);save(OUT/'all_attempts.json',attempt_rows)
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with (OUT/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    counts={m:{k:sum(r['method']==m and r['outcome']==k for r in rows) for k in sorted(VALID|{'TECHNICAL_ERROR','PENDING'})} for m in ['cv_goal','ca_goal','risk_goal']}
    save(OUT/'counts.json',counts);print(json.dumps(counts,indent=2),flush=True)
    return rows

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'trials').mkdir(exist_ok=True)
    manifest=build();mfile=OUT/'scenarios.json'
    if mfile.exists():assert json.loads(mfile.read_text())==manifest,'Scenario manifest changed'
    else:save(mfile,manifest)
    config={'code_sha256':{p.name:sha(p) for p in CODE.iterdir() if p.is_file()},'image':(BASE/'image_digest.txt').read_text().strip(),'scenario_sha256':sha(mfile),'capsule_radius':.35,'capsule_length':1.10,'robot_radius_proxy':.4,'physics_step':.004,'planning_interval':.5,'max_navigation_steps':60,'goal_tolerance':.35,'max_attempts':2,'preferred_speed_mps':1.0,'recovery_crowd_relocation':True}
    cf=OUT/'frozen_config.json'
    if cf.exists():assert json.loads(cf.read_text())==config,'Code/configuration changed; do not mix results'
    else:save(cf,config)
    assert not docker('ps','-a','--format','{{.Names}}').splitlines().count(C),'Existing PX4 container: shut down while disarmed first'
    docker('image','inspect',config['image'])
    max_new=int(os.environ.get('E14_MAX_NEW','75'));nnew=0
    try:
        for case in manifest['cases']:
            for method in case['method_order']:
                root=OUT/'trials'/case['id']/method;root.mkdir(parents=True,exist_ok=True)
                past=sorted(root.glob('attempt_*'))
                if any((p/'result.json').exists() and json.loads((p/'result.json').read_text())['outcome'] in VALID for p in past):continue
                if any(not (p/'result.json').exists() for p in past):raise RuntimeError(f'Unfinished attempt requires review: {root}')
                if len(past)>=2:raise RuntimeError(f'Two technical failures; review {root}')
                if nnew>=max_new:raise SystemExit(0)
                for a in range(len(past)+1,3):
                    attempt=root/f'attempt_{a:02d}';attempt.mkdir();save(attempt/'case.json',case)
                    print(f'=== E14 {case["id"]} {method} attempt {a} ===',flush=True)
                    owned=False; safe_to_retry=False; rc=1
                    try:
                        cid=docker('run','--rm','-dit','--name',C,'--network','host','-e','HEADLESS=1','-e','ROS_DOMAIN_ID=83','-e','PX4_SIM_MODEL=gz_x500','-e','PX4_SIM_SPEED_FACTOR=1',config['image'],timeout=60).strip();owned=True
                        (attempt/'container_id.txt').write_text(cid+'\n')
                        (attempt/'services.txt').write_text(readiness());spawn(case,attempt)
                        env=dict(os.environ,E14_METHOD=method,E14_TRIAL_DIR=str(attempt),E14_SCENARIO=str(attempt/'case.json'))
                        with (attempt/'run_console.log').open('w') as f:
                            with subprocess.Popen(['bash',str(CODE/'run.sh')],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
                                for line in proc.stdout:
                                    f.write(line);f.flush()
                                    if line.startswith(('STEP ','PX4 STATUS','NAVIGATION START','PILOT ABORT','CLEARANCE VIOLATION','CONTROLLER READY','Flight exit=')):
                                        print(line.rstrip(),flush=True)
                                rc=proc.wait()
                        r=summarize(attempt,rc);safe_to_retry=bool(r.get('landed')) or not (attempt/'flight.log').exists()
                    except Exception as e:
                        r={'outcome':'TECHNICAL_ERROR','error':repr(e),'landed':False};safe_to_retry=not (attempt/'flight.log').exists()
                    finally:
                        if owned:
                            try:(attempt/'docker.log').write_text(docker('logs',C,timeout=20,check=False))
                            finally:docker('stop','-t','20',C,timeout=35,check=False)
                    r.update(scenario=case['id'],group=case['group'],method=method,attempt=a);save(attempt/'result.json',r);print(json.dumps(r,indent=2),flush=True);report()
                    if r['outcome'] in VALID:nnew+=1;break
                    if not safe_to_retry or a==2:raise RuntimeError(f'Technical error: {attempt}; no scientific result assigned')
                    print('Retrying technical failure only',flush=True)
                    time.sleep(3)
    finally:
        report()
        dest=Path.home()/'Masaüstü'/f'E14c_results_{time.strftime("%Y%m%d_%H%M%S")}.tar.gz';dest.parent.mkdir(exist_ok=True)
        with tarfile.open(dest,'w:gz') as t:t.add(OUT,arcname='E14c_Main')
        print('RESULT ARCHIVE:',dest,flush=True)
