"""Frozen E14 synthetic pedestrian trajectories; simulation time in seconds."""
import json, math, random
from pathlib import Path
SEED=20261217
GROUPS=('constant','turn','speed_change','crossing','dense_mixed')
DT=.004
DURATION=30.0

def build():
    rng=random.Random(SEED)
    cases=[]
    for g,group in enumerate(GROUPS):
        for j in range(5):
            tracks=[]
            for h in range(5):

                x=2.2+.85*h+rng.uniform(-.12,.12)
                sign=(1 if j%2==0 else -1) if g<3 else (1 if (j+h)%2==0 else -1)
                y=sign*(rng.uniform(2.0,2.8) if g==4 else 2.0+.55*h+rng.uniform(0,.4))
                speed=rng.uniform(.8,1.35)
                heading=-sign*math.pi/2+rng.uniform(-.14,.14)
                turn=rng.choice((-1,1))*rng.uniform(.65,1.25) if g in (1,4) else 0.
                dv=rng.choice((-1,1))*rng.uniform(.35,.65) if g in (2,4) else 0.
                change=max(.3,abs(y)/speed-rng.uniform(.4,1.1))
                tracks.append(dict(name=f'physical_human_{h+1:02d}',x=x,y=y,speed=speed,heading=heading,turn=turn,dv=dv,change=change))
            methods=['cv_goal','ca_goal','risk_goal']; rng.shuffle(methods)
            cases.append(dict(id=f'S{g+1}_{j+1:02d}',group=group,goal=[6.,0.,1.2],tracks=tracks,method_order=methods))
    return dict(seed=SEED,physics_dt=DT,duration=DURATION,cases=cases)

def positions(case):
    table={}
    for h in case['tracks']:
        x,y=h['x'],h['y']; seq=[(x,y,0.)]
        def velocity(t):
            b=min(1.,max(0.,t-h['change'])); b=b*b*(3-2*b)
            a=h['heading']+b*h['turn']; v=max(.3,min(2.2,h['speed']+b*h['dv']))
            return v*math.cos(a),v*math.sin(a)
        v0=velocity(0.)
        for k in range(1,round(DURATION/DT)+1):
            v1=velocity(k*DT); x+=.5*(v0[0]+v1[0])*DT; y+=.5*(v0[1]+v1[1])*DT
            seq.append((x,y,0.));v0=v1
        table[h['name']]=seq
    return table

if __name__=='__main__':
    import sys
    p=Path(sys.argv[1]); text=json.dumps(build(),indent=2)+'\n'
    if p.exists():
        assert p.read_text()==text,'Frozen scenario manifest mismatch'
    else: p.write_text(text)
