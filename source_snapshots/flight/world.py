import sys,json,time,threading,math
from gz.transport13 import Node
from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.world_control_pb2 import WorldControl
from gz.msgs10.boolean_pb2 import Boolean
node=Node(); lock=threading.Lock(); clock=None; poses=None
names=['x500_0']+[f'physical_human_{i:02d}' for i in range(1,6)]
def cb(m):
    global clock
    with lock: clock=m.sim.sec+m.sim.nsec*1e-9
def pcb(m):
    global poses
    d={p.name:{'id':p.id,'position':[p.position.x,p.position.y,p.position.z], 'q':[p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]} for p in m.pose if p.name in names}
    if len(d)==6:
        with lock: poses=(m.header.stamp.sec+m.header.stamp.nsec*1e-9,d)
assert node.subscribe(Clock,'/clock',cb)
assert node.subscribe(Pose_V,'/world/default/pose/info',pcb)
def snap():
    with lock:
        assert clock is not None and poses is not None
        return {'t':clock,'pose_t':poses[0],'poses':poses[1]}
def request(service,req,typ):
    ok,r=node.request('/world/default/'+service,req,typ,Boolean,5000)
    assert ok and r.data, service

def control(pause,steps=0):
    r=WorldControl();r.pause=pause;r.multi_step=steps
    request('control',r,WorldControl)
def step(n):
    t=snap()['t'];control(True,n); deadline=time.monotonic()+30
    while True:
        s=snap()
        if s['t']>=t+n*.004-.0005 and s['pose_t']>=t+n*.004-.0081: break
        if time.monotonic()>deadline: raise TimeoutError('step/pose')
        time.sleep(.002)
    time.sleep(.03);s=snap()
    assert abs(s['t']-t-n*.004)<.0005,(t,s['t'],n)
    return s
try:
    for line in sys.stdin:
        try:
            r=json.loads(line); op=r['op']
            if op=='snapshot':
                deadline=time.monotonic()+15
                while True:
                    try: s=snap();break
                    except AssertionError:
                        if time.monotonic()>deadline: raise
                        time.sleep(.02)
            elif op=='pause':
                control(True);time.sleep(.15);s=snap()
            elif op=='resume': control(False);s=snap()
            elif op=='step':
                if 'humans' in r:
                    req=Pose_V(); old=snap()['poses']
                    for name,xyz in r['humans'].items():
                        p=req.pose.add();p.id=old[name]['id'];p.name=name
                        p.position.x,p.position.y,p.position.z=xyz;p.orientation.w=1
                    request('set_pose_vector',req,Pose_V)
                s=step(r['n'])
                for name,xyz in r.get('humans',{}).items():
                    assert math.dist(s['poses'][name]['position'],xyz)<.02,('human position',name)
            else: raise ValueError(op)
            print(json.dumps({'ok':True,**s}),flush=True)
        except Exception as e: print(json.dumps({'ok':False,'error':repr(e)}),flush=True)
finally:
    try: control(False)
    except Exception: pass
