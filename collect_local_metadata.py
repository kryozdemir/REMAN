"""Read-only local evidence collector; no simulations, installs, Docker changes or uploads."""
import argparse,datetime,hashlib,json,os,pathlib,platform,shutil,subprocess,sys,ast
a=argparse.ArgumentParser()
a.add_argument('--project',type=pathlib.Path,default=pathlib.Path.home()/'Aerial-Social-Navigation/P09_literature/UncertaintyAware_DRL_CrowdNav-main')
a.add_argument('--out',type=pathlib.Path,default=pathlib.Path.home()/'Masaüstü/REMAN_local_metadata.json')
a=a.parse_args()
root=a.project
if not root.is_dir():raise SystemExit(f'Project not found: {root}')
expected={
'p09_results/3d/No_pred_3d.pt':'6023b135c8723e13533ce065d08cde2b9c944ea6bd95424f2d7038e54f13fd56',
'hb_cf_ppo/hb03/hypothesis_bank.npz':'b69720434c7e9feb502699f71b7a42a270c457fbfdaf15c2dd713da670b93b86',
'hb_cf_ppo/hb03/internal_holdout.npz':'5477208ed42ea3581ffe1182b0e983f560dda5da8a6ca0a24cd6536ee35fff80',
'hb_cf_ppo/ecmh_v2/e07a_runner/run_e07a.py':'f83d780ddaaecb5aee06d12969ae95fb298fec28246f6bb485f22cc5ddc2f057',
'hb_cf_ppo/ecmh_v2/e07a_runner/adaptive_gate.py':'f94e320ea047e6eb0496d6da88a626ae3eb0cc48662f08375e4f892c40006002',
'hb_cf_ppo/hb04c_ecmh_audit.py':'c80fe8863d1b189ae6f84264228117780bb0cff10d2d32b5315a2e9f4588f030',
'hb_cf_ppo/hb05_geometry.py':'a3c950f4285c2455fe9223e8fdfaec6066c5dca4b3f17978a34180bf80bb62e2',
'ped_pred/Data/preprocessed/trajectories_test.cpkl':'09f4cfea88963f4ff9360f43cf3d03fa6381b9012c95b28cb4540acca98aa110',
'ped_pred/Data/preprocessed/trajectories_train.cpkl':'ce363a8d48106a20aa3f2a9a3bf7f363f91ba0a6fb4fc3df852f6da59577ab85',
'ped_pred/Data/preprocessed/trajectories_validation.cpkl':'f26445ff06d091903130584e2b65781e6574a1a95ecde307fc1b06c1fff91aab'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def run(argv):
 try:
  r=subprocess.run(argv,text=True,capture_output=True,timeout=30);return {'status':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
 except (OSError,subprocess.TimeoutExpired) as e:return {'error':str(e)}
metadata={'collected_at':datetime.datetime.now().astimezone().isoformat(),'note':'Current machine and current artifact state; not proof of historical experimental environment. No files modified except report.','platform':platform.platform(),'cpu':run(['lscpu']),'memory':run(['free','-h']),'gpu':run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader']),'docker_image':run(['docker','image','inspect','px4io/px4-sitl-gazebo:latest','--format','{{json .RepoDigests}}'])}
conda=pathlib.Path.home()/'miniconda3/envs/crowdnav39/bin/python'
py=str(conda) if conda.is_file() else sys.executable
metadata['python_environment']=run([py,'-c',"import sys,importlib.metadata as m,json; print(sys.version); print(json.dumps({d.metadata['Name']:d.version for d in m.distributions()},sort_keys=True))"])
metadata['artifact_hashes']={}
for name,want in expected.items():
 f=root/name; got=sha(f) if f.is_file() else None
 metadata['artifact_hashes'][name]={'expected':want,'actual':got,'match':got==want}

metadata['clip_action_definitions']=[]
for sub in ['rl','ped_sim','baselines']:
 for f in (root/sub).rglob('*.py'):
  try:
   s=f.read_text(errors='replace'); tree=ast.parse(s)
   for n in ast.walk(tree):
    if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='clip_action':
     metadata['clip_action_definitions'].append({'path':str(f.relative_to(root)),'line':n.lineno,'sha256':sha(f),'function':ast.get_source_segment(s,n)})
  except (OSError,SyntaxError):pass
a.out.parent.mkdir(parents=True,exist_ok=True)
a.out.write_text(json.dumps(metadata,indent=2,ensure_ascii=False))
print('Saved:',a.out)
print('Artifact hash matches:',sum(v['match'] for v in metadata['artifact_hashes'].values()),'/',len(expected))
