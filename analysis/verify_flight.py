"""Recompute final E14c results from archived JSONL and decision records."""
import argparse,csv,json,math,statistics,pathlib
p=argparse.ArgumentParser();p.add_argument('root',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args()
cfg=json.loads((a.root/'frozen_config.json').read_text())
rh=cfg['capsule_radius']; ru=cfg['robot_radius_proxy']; hi=rh+cfg['capsule_length']
recorded=list(csv.DictReader((a.root/'results.csv').open()))
results=[]
for r in recorded:
 d=a.root/r['attempt_path']
 rows=[json.loads(l) for l in (d/'flight_trace.jsonl').read_text().splitlines() if l.strip()]
 first=json.loads((d/'obs_000.json').read_text())
 dec=json.loads((d/'live_decision_results.json').read_text())['steps']
 pts=[x['gazebo']['x500_0']['position'] for x in rows]
 path_pts=[json.loads(r['initial_gazebo_position'])]+pts
 per_sample=[]
 for row in rows:
  x,y,z=row['gazebo']['x500_0']['position']
  h=[v['position'] for k,v in row['gazebo'].items() if k.startswith('physical_human_')]
  assert len(h)==5
  val=min(math.sqrt((x-q[0])**2+(y-q[1])**2+(z-min(max(z,q[2]+rh),q[2]+hi))**2)-rh-ru for q in h)
  assert math.isclose(val,row['clearance_proxy'],abs_tol=1e-9)
  per_sample.append(val)
 ts=[x['compute_ms'] for x in dec]; errs=[math.dist(x['gazebo']['x500_0']['position'],x['target_enu']) for x in rows if x['substep']==9]
 metrics={'minimum_sampled_clearance':min(per_sample),'sampled_path_m':sum(math.dist(u,v) for u,v in zip(path_pts,path_pts[1:])),
 'navigation_sim_seconds':rows[-1]['sim_time']-first['sim_time'],'final_goal_distance_m':math.dist(pts[-1],first['goal']),
 'mean_completed_step_tracking_error_m':statistics.mean(errs),'physics_samples':len(rows),'decisions':len(ts),
 'mean_compute_ms':statistics.mean(ts),'max_compute_ms':max(ts),'deadline_misses':sum(v>500 for v in ts)}
 for name,v in metrics.items():
  old=float(r[name]); results.append({'scenario':r['scenario'],'method':r['method'],'metric':name,'recomputed':v,'archived':old,'abs_error':abs(v-old),'pass':math.isclose(v,old,rel_tol=1e-9,abs_tol=1e-9)})
with a.out.open('w') as f:
 w=csv.DictWriter(f,fieldnames=results[0].keys());w.writeheader();w.writerows(results)
print('trials',len(recorded),'checks',len(results),'passed',sum(r['pass'] for r in results),'max absolute discrepancy',max(r['abs_error'] for r in results))
for r in results:
 if not r['pass']:print(r)
assert all(r['pass'] for r in results)
