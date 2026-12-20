import os,sys,json,time,math,subprocess,select,threading
from pathlib import Path
import rclpy
from rclpy.executors import SingleThreadedExecutor
from px4_msgs.msg import VehicleCommand,TrajectorySetpoint,OffboardControlMode
from offboard_reference import OffboardTest
OUT=Path(os.environ['HB04_OUT']); C='rd_ecmh_px4_gui'
class Pilot(OffboardTest):
    def __init__(self):
        super().__init__();self.yaw=math.nan
    def loop(self):
        if self.target is not None and self.status is not None:
            self.publish_setpoint()
    def publish_setpoint(self):
        m=OffboardControlMode();m.timestamp=self.stamp();m.position=True;self.mode_pub.publish(m)
        s=TrajectorySetpoint();s.timestamp=self.stamp();s.position=list(self.target);s.velocity=[math.nan]*3;s.acceleration=[math.nan]*3;s.jerk=[math.nan]*3;s.yaw=self.yaw;s.yawspeed=math.nan;self.sp_pub.publish(s)
    def ack_cb(self,msg):
        super().ack_cb(msg)
    def status_cb(self,msg):
        previous=self.status
        super().status_cb(msg)
        keys=('nav_state','arming_state','failsafe','pre_flight_checks_pass')
        if previous is None or any(getattr(previous,k)!=getattr(msg,k) for k in keys):
            print('PX4 STATUS', {k:getattr(msg,k) for k in keys},flush=True)

def wait(fn,seconds,label):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        if fn(): return
        time.sleep(.02)
    raise TimeoutError(label)
def atomic(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,allow_nan=False));tmp.replace(path)
def wrap(x):return math.atan2(math.sin(x),math.cos(x))
def yaw(q):
    x,y,z,w=q;return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
proc=subprocess.Popen(['sudo','-n','docker','exec','-i',C,'/usr/bin/python3','-u','/tmp/e1326_world.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
def rpc(op,**kw):
    proc.stdin.write(json.dumps({'op':op,**kw})+'\n');proc.stdin.flush()
    if not select.select([proc.stdout],[],[],45)[0]: raise TimeoutError('Gazebo RPC '+op)
    s=json.loads(proc.stdout.readline());assert s['ok'],s;return s
rclpy.init();n=Pilot();ex=SingleThreadedExecutor();ex.add_node(n);thread=threading.Thread(target=ex.spin,daemon=True);thread.start()
def valid(heading=False):
    p=n.pos;s=n.status
    return p is not None and s is not None and p.xy_valid and p.z_valid and p.v_xy_valid and p.v_z_valid and not s.failsafe and (not heading or p.heading_good_for_control) and all(math.isfinite(v) for v in [p.x,p.y,p.z,p.vx,p.vy,p.vz,p.heading])
def reached():
    p=n.pos
    return valid() and math.dist([p.x,p.y,p.z],n.target)<.18 and math.sqrt(p.vx*p.vx+p.vy*p.vy+p.vz*p.vz)<.2
def settle(label):
    wait(reached,45,label);time.sleep(2);assert reached(),label

def counters(p):return [int(p.xy_reset_counter),int(p.z_reset_counter),int(p.heading_reset_counter)]
def ego(p,offset):return [p.y-offset[0],p.x-offset[1],-p.z-offset[2]]
def health():
    p=n.pos;st=n.status
    return {'xy_valid':bool(p.xy_valid),'z_valid':bool(p.z_valid),
            'v_xy_valid':bool(p.v_xy_valid),'v_z_valid':bool(p.v_z_valid),
            'px4_heading_good':bool(p.heading_good_for_control),
            'nav_state':int(st.nav_state),'arming_state':int(st.arming_state),
            'failsafe':bool(st.failsafe),'reset_counters':counters(p),
            'timestamp_sample':int(p.timestamp_sample)}
def require_flight(label):
    h=health()
    if not valid(False) or h['nav_state']!=14 or h['arming_state']!=2:
        raise RuntimeError(label+': '+json.dumps(h))
    return h



missing_streak=0
last_fresh_sim=None
def fresh_step(nsteps,humans,final=False):
    global missing_streak,last_fresh_sim
    before=n.last_pos
    before_stamp=n.pos.timestamp_sample
    s=rpc('step',n=nsteps,humans=humans)
    deadline=time.monotonic()+0.35
    while n.last_pos<=before and time.monotonic()<deadline:
        time.sleep(.005)
    fresh=n.last_pos>before
    require_flight('PX4 state after step')
    if fresh:
        missing_streak=0
        last_fresh_sim=s['t']
        if n.pos.timestamp_sample<=before_stamp:
            print('PX4 SAMPLE TIMESTAMP NONINCREASING',before_stamp,n.pos.timestamp_sample,flush=True)
    else:
        missing_streak+=1
        result['missing_px4_substeps']+=1
        print('PX4 SAMPLE NOT RECEIVED',s['t'],'streak',missing_streak,'final',final,flush=True)
        if final or missing_streak>1:
            raise TimeoutError('PX4 telemetry unavailable at required boundary')
    s['px4_fresh']=fresh
    return s
from scenarios import positions
case=json.loads((OUT/'scenario.json').read_text())
tracks=positions(case)
def humans(t):
    k=round(t/.004)
    assert 0<=k<=7500,k
    return {name:list(seq[k]) for name,seq in tracks.items()}

def clearance(s):
    x,y,z=s['poses']['x500_0']['position']
    return min(math.sqrt((x-p['position'][0])**2+(y-p['position'][1])**2+(z-min(max(z,.35),1.45))**2)-.75 for k,p in s['poses'].items() if k!='x500_0')
result={'outcome':'TECHNICAL_ERROR','scenario':case['id'],'group':case['group'],'method':os.environ['E14_METHOD'],'steps':0,'minimum_sampled_clearance':None,'landed':False};err=None
class ClearanceViolation(Exception): pass
try:
    wait(lambda:valid() and n.landed is True and n.status.arming_state==1 and n.status.pre_flight_checks_pass and not n.status.gcs_connection_lost,40,'preflight')
    s=rpc('pause')
    s=rpc('step',n=1,humans=humans(0))
    assert all(math.dist(s['poses'][k]['position'],v)<.02 for k,v in humans(0).items()),'Crowd reset'
    s=rpc('resume')
    print('CROWD RESET PASS',flush=True)
    p=n.pos;origin=[p.x,p.y,p.z];n.target=[p.x,p.y,p.z-1.2];time.sleep(2.5)
    n.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE,1,6);wait(lambda:n.status.nav_state==14,8,'offboard')
    n.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,1);wait(lambda:n.status.arming_state==2,8,'arm');settle('takeoff')
    n.target=[origin[0]+1.5,origin[1],origin[2]-1.2];settle('alignment move')
    s=rpc('snapshot');p=n.pos;gt=s['poses']['x500_0']['position']
    n.target=[p.x-gt[1],p.y-gt[0],p.z+gt[2]-1.2];settle('return to world origin')




    deadline=time.monotonic()+15
    while True:
        require_flight('Initial heading consistency')
        snap=rpc('snapshot');p=n.pos
        angle=math.degrees(wrap(math.pi/2-p.heading-yaw(snap['poses']['x500_0']['q'])))
        print('INITIAL HEADING CHECK', angle, bool(p.heading_good_for_control),flush=True)
        if abs(angle)<=10 and reached(): break
        if time.monotonic()>=deadline: raise TimeoutError('initial yaw consistency')
        time.sleep(.25)
    s=rpc('pause');p=n.pos
    require_flight('Paused initial state')
    angle=math.degrees(wrap(math.pi/2-p.heading-yaw(s['poses']['x500_0']['q'])))
    if abs(angle)>10 or not reached(): raise RuntimeError('Initial frame agreement lost')
    result['initial_px4_heading_good']=bool(p.heading_good_for_control)
    result['initial_heading_tolerance_deg']=10
    gt=s['poses']['x500_0']['position'];offset=[p.y-gt[0],p.x-gt[1],-p.z-gt[2]];reset=counters(p)
    goal=case['goal'];t0=s['t'];result.update(goal=goal,initial_gazebo_position=gt,initial_gazebo_yaw=yaw(s['poses']['x500_0']['q']),navigation_start_sim_time=t0,offset=offset,initial_yaw_error_deg=math.degrees(wrap(math.pi/2-p.heading-yaw(s['poses']['x500_0']['q']))),heading_source='Gazebo ground truth',px4_heading_invalid_substeps=0,missing_px4_substeps=0)
    assert math.dist(gt,[0.,0.,1.2]) <= .30, 'Initial world position outside tolerance'
    print('NAVIGATION START',result,flush=True)
    with (OUT/'flight_trace.jsonl').open('w') as f:
        for i in range(60):
            p=n.pos;require_flight('Before planning');assert counters(p)==reset,'EKF reset before planning'
            obs={'frame':i,'sim_time':s['t'],'ego_position_enu':ego(p,offset),'ego_velocity_enu':[p.vy,p.vx,-p.vz],'ego_heading_enu':yaw(s['poses']['x500_0']['q']),'heading_valid':True,'heading_source':'gazebo_ground_truth','px4_heading_valid':bool(p.heading_good_for_control),'px4_heading_enu':wrap(math.pi/2-p.heading),'reset_counters':reset,'humans':{k:v['position'] for k,v in s['poses'].items() if k!='x500_0'},'goal':goal}
            atomic(OUT/f'obs_{i:03d}.json',obs)
            path=OUT/f'decision_{i:03d}.json';wait(path.exists,120,'controller decision')
            d=json.loads(path.read_text());assert d['frame']==i
            assert abs(rpc('snapshot')['t']-s['t'])<.0005,'clock drift during planning'
            x,y,z,h=d['next_pose'];assert all(math.isfinite(v) for v in [x,y,z,h]) and .5<=z<=3.5
            assert abs(d['preferred_speed_mps']-1.0)<1e-6 and abs(d['clipped_speed'])<=1.000001
            assert math.hypot(x-obs['ego_position_enu'][0],y-obs['ego_position_enu'][1])<=.50001
            n.yaw=wrap(math.pi/2-h);n.target=[y+offset[1],x+offset[0],-z-offset[2]];time.sleep(.12)
            for j in range(10):
                ns=12 if j%2==0 else 13
                end=i*.5+((j//2)*25+(12 if j%2==0 else 25))*.004
                s=fresh_step(ns,humans(end),final=(j==9));assert counters(n.pos)==reset,'EKF reset during step'
                h=health()
                if not h['px4_heading_good']:
                    result['px4_heading_invalid_substeps']+=1
                    print('PX4 HEADING FLAG FALSE',i,j,h,flush=True)
                c=clearance(s);old=result['minimum_sampled_clearance'];result['minimum_sampled_clearance']=c if old is None else min(old,c)
                f.write(json.dumps({'frame':i,'substep':j,'sim_time':s['t'],'gazebo':s['poses'],'px4_enu':ego(n.pos,offset),'target_enu':[x,y,z],'clearance_proxy':c,'px4_health':h,'px4_fresh':s['px4_fresh'],'gazebo_pose_time':s['pose_t']})+'\n');f.flush()
                if c<=0: raise ClearanceViolation('Analytic clearance violation')
            actual=s['poses']['x500_0']['position'];result['steps']=i+1
            print('STEP',i,'actual',actual,'target',[x,y,z],'error',round(math.dist(actual,[x,y,z]),3),'goal distance',round(math.dist(actual,goal),3),flush=True)
            if math.dist(actual,goal)<=.35:
                result['outcome']='GOAL';break
        else: result['outcome']='TIMEOUT'
except ClearanceViolation as e:
    result['outcome']='CLEARANCE_VIOLATION';result['termination_reason']=str(e)
    print('CLEARANCE VIOLATION',str(e),flush=True)
except BaseException as e:
    err=repr(e);result['error']=err;print('PILOT ABORT',err,flush=True)
finally:
    (OUT/'stop').touch()
    try:
        if n.status is not None and n.status.arming_state==2:

            if n.pos is not None:n.target=[n.pos.x,n.pos.y,n.pos.z]
            n.yaw=math.nan



            if result['outcome'] in ('GOAL','TIMEOUT','CLEARANCE_VIOLATION'):
                try:
                    terminal=rpc('snapshot')
                    atomic(OUT/'navigation_terminal_snapshot.json',terminal)
                    parking={f'physical_human_{i:02d}':[100.+2*i,100.,0.] for i in range(1,6)}
                    recovered=rpc('step',n=1,humans=parking)
                    result['recovery_crowd_relocated']=True
                    atomic(OUT/'recovery_snapshot.json',recovered)
                except Exception as e:
                    result['recovery_crowd_error']=repr(e)
            rpc('resume')
            n.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)

            deadline=time.monotonic()+8
            while n.status.arming_state==2 and n.status.nav_state==14 and time.monotonic()<deadline:
                time.sleep(.5)
                if n.status.nav_state==14:
                    n.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
            if n.status.arming_state==2 and n.status.nav_state==14:
                raise TimeoutError('landing mode transition')
            n.target=None
            wait(lambda:n.landed is True and n.status.arming_state==1,60,'landing')
        else:rpc('resume')
        result['landed']=bool(n.landed and n.status and n.status.arming_state==1)
    except Exception as e: result['landing_error']=repr(e);print('CHECK PX4 LANDING',e,flush=True)
    atomic(OUT/'pilot_summary.json',result);print(json.dumps(result,indent=2),flush=True)
    proc.stdin.close();ex.shutdown();thread.join(timeout=2);n.file.close();n.destroy_node();rclpy.shutdown()
if err or not result['landed']:sys.exit(1)
