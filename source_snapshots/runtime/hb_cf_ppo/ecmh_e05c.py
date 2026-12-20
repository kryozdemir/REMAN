"""Candidate-level progressive reasoning. No probability or safety guarantee."""
import numpy as np


def progressive(policy, env, obs, people, initial, model, past, focus,
                futures, evaluate, choose, margin, goal_z, atol):
    yy, ww, center, spread, R, origin = model.prepare(past)
    nominal = futures[0][2]
    central = {i: p.copy() for i, p in nominal.items()}
    central[focus] = origin + center @ R.T
    core = list(futures) + [('center', 1.0, central)]
    radius = float(model.factor * spread)
    assert np.isfinite(radius) and radius >= 0
    at_goal = abs(float(env.robot.z)-goal_z) < atol
    expanded = None
    k = 1
    mass = None
    logs = []
    total_branches = 0
    total_candidates = 0

    def alternatives():
        nonlocal expanded, k, mass
        if expanded is None:
            paths, mass = model.adaptive(yy, ww, center)
            k = len(paths)
            expanded = []
            for j, h in enumerate(paths[1:], 1):
                pred = {i: p.copy() for i,p in nominal.items()}
                pred[focus] = origin + h @ R.T
                expanded.append((str(j), 1.0, pred))
        return expanded

    def run(fs, strategy, schedule, name):
        nonlocal total_branches
        b = evaluate(policy,env,obs,people,fs,initial,strategy,schedule,name)
        total_branches += b['branches']
        return b

    def assess(_p,_e,_o,_people,_fs,_initial,strategy,schedule,name):
        nonlocal total_candidates
        total_candidates += 1
        cv = run(core[:1],strategy,schedule,name)
        cm = run(core[1:],strategy,schedule,name)
        assert np.allclose(cv['action'],cm['action'],atol=atol,rtol=0)
        c = dict(cv)
        c['branches'] = cv['branches']+cm['branches']
        c['progress'] = min(cv['progress'],cm['progress'])
        core_clear = min(cv['clearance'],cm['clearance'])
        first = min(cv['first_clearance'],cm['first_clearance'])
        worst = core_clear
        score = core_clear
        agree = (cv['clearance'] >= margin) == (cm['clearance'] >= margin)
        horizontal = at_goal and len(schedule)==3 and all(abs(v)<atol for v in schedule)
        if core_clear < margin:
            stage='core_rejected'
        elif horizontal and agree and core_clear >= margin+radius:
            stage='fast_agreement'
        else:
            stage='expanded_horizontal' if horizontal else 'expanded_strict'
            extra = alternatives()
            if extra:
                a = run(extra,strategy,schedule,name)
                assert np.allclose(cv['action'],a['action'],atol=atol,rtol=0)
                c['branches'] += a['branches']
                worst = min(worst,a['clearance'])
                first = min(first,a['first_clearance'])



                score = min(core_clear,first,a['clearance']+margin) if horizontal else worst
                if not horizontal:
                    c['progress'] = min(c['progress'],a['progress'])
        c.update(clearance=float(score),e05c_actual_predicted_min=float(worst),
                 e05c_first_clearance=float(first),e05c_core_clearance=float(core_clear),
                 e05c_cv_clearance=float(cv['clearance']),e05c_center_clearance=float(cm['clearance']),
                 e05c_stage=stage,e05c_agree=bool(agree))
        logs.append({key:c[key] for key in ('name','e05c_stage','e05c_agree','e05c_cv_clearance','e05c_center_clearance','e05c_first_clearance','e05c_actual_predicted_min','clearance','branches')})
        return c

    decision = choose(policy,env,obs,people,core,initial,candidate_fn=assess)
    if decision['category']=='no_safe_candidate':


        all_futures=core+alternatives()
        decision=choose(policy,env,obs,people,all_futures,initial)
        total_branches+=decision['evaluated_branches']
        total_candidates+=decision['evaluated_candidates']
        stage='robust_retry'
        decision['e05c_actual_predicted_min']=float(decision['clearance'])
        decision['e05c_first_clearance']=float(decision['first_clearance'])
    else:
        stage=decision['e05c_stage']
    decision['e05c_rule_satisfied']=bool(decision['margin_satisfied'])
    decision['e05c_selection_score']=float(decision['clearance'])
    decision['clearance']=decision['e05c_actual_predicted_min']
    decision['margin_satisfied']=bool(decision['clearance']>=margin)
    decision.update(e05c_gate=stage,e05c_radius=radius,e05c_K=k,
                    e05c_local_mass=mass,e05c_candidates=logs,
                    evaluated_branches=total_branches,evaluated_candidates=total_candidates)
    return decision
