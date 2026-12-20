"""E07a: causal low-acceleration CV fast path; otherwise unchanged E05c."""
import numpy as np
ACC_LIMIT=0.1

def adaptive(policy,env,obs,people,initial,model,past,focus,futures,evaluate,choose,margin,goal_z,atol,progressive):
    p=np.asarray(past,dtype=float)
    assert p.shape==(3,2) and np.isfinite(p).all()
    acc=float(np.linalg.norm(p[2]-2*p[1]+p[0])/.25)
    probe=None
    if acc<=ACC_LIMIT and abs(float(env.robot.z)-goal_z)<atol:
        probe=evaluate(policy,env,obs,people,futures,initial,'nominal',[0.0]*3,'nominal')
        if probe['clearance']>=margin:
            return dict(probe,category='nominal_sufficient',margin_satisfied=True,
                evaluated_candidates=1,evaluated_branches=probe['branches'],
                e07_gate='cv_fast',e07_acc=acc,e07_cv_clearance=float(probe['clearance']))
    result=progressive(policy,env,obs,people,initial,model,past,focus,futures,evaluate,choose,margin,goal_z,atol)
    result['e07_gate']='ecmh_after_cv_risk' if probe is not None else 'ecmh_direct'
    result['e07_acc']=acc
    if probe is not None:
        result['evaluated_candidates']+=1
        result['evaluated_branches']+=probe['branches']
        result['e07_cv_clearance']=float(probe['clearance'])
    return result
