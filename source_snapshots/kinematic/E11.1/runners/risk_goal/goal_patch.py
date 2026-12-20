E104_FOCUS={}

def e10_truth(env,people,cv):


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



    env=E10_ENV
    robot=copy.copy(env.robot)
    robot.generated_traj_UptoNow=env.robot.generated_traj_UptoNow.clone()
    goal=np.array([float(robot.gx),float(robot.gy),GOAL_ALTITUDE])
    tr=[np.array([*xy(robot),float(robot.z)])]
    for k in range(3):
        delta=goal[:2]-xy(robot); dist=float(np.linalg.norm(delta))
        heading=float(np.arctan2(delta[1],delta[0])) if dist>1e-8 else float(robot.theta)
        turn=float((heading-float(robot.theta)+np.pi)%(2*np.pi)-np.pi)
        speed=min(float(robot.v_pref),dist/DT)
        vz=float(np.clip((GOAL_ALTITUDE-float(robot.z))/DT,-1.,1.))
        a=np.array([speed,turn,vz],dtype=np.float32)
        clipped=robot.policy.clip_action(a[:2].copy(),robot.v_pref)
        robot.z,robot.vz=advance_z(float(robot.z),vz,DT,locked=False)
        robot.step(clipped)
        tr.append(np.array([*xy(robot),float(robot.z)]))
    rh,rr=float(env.peds.radius),float(env.robot.radius)
    risks={}
    for i in eligible:
        pp=np.vstack([people[i],cv[i]])
        risks[i]=min(float(swept_clearance(tr[k],tr[k+1],pp[k],pp[k+1],rh,rr)) for k in range(3))
    nearest=min(eligible,key=lambda i:np.linalg.norm(people[i]-xy(env.robot)))
    focus=min(eligible,key=lambda i:(risks[i],np.linalg.norm(people[i]-xy(env.robot)),int(i)))
    E104_FOCUS.update(focus=int(focus),nearest=int(nearest),risks={str(i):v for i,v in risks.items()})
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


    assert env.robot.kinematics=='unicycle', env.robot.kinematics
    goal=np.array([float(env.robot.gx),float(env.robot.gy),GOAL_ALTITUDE])
    start=np.array([*xy(env.robot),float(env.robot.z)])
    rh,rr=float(env.peds.radius),float(env.robot.radius)
    candidates=[]
    offsets=(0.,-np.pi/4,np.pi/4,-np.pi/2,np.pi/2)
    speeds=(0.,0.5,1.)
    targets=sorted(set([GOAL_ALTITUDE,float(start[2]),min(3.5,start[2]+1.5),max(.5,start[2]-1.5)])) if people else [GOAL_ALTITUDE]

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
    E104_FOCUS.clear()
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
    d["e104_focus_audit"]=dict(E104_FOCUS)
    return d
