"""Extract the first archived scenario in each category, independently of outcomes."""
import csv, hashlib, json, pickle, sys, importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p,h): assert sha(p)==h,(p,sha(p))
class Safe(pickle.Unpickler):
    def find_class(self,m,n):
        if m in ('numpy.core.multiarray','numpy._core.multiarray') and n=='_reconstruct': return np.core.multiarray._reconstruct
        if m=='numpy' and n in ('ndarray','dtype'): return getattr(np,n)
        raise ValueError((m,n))
def write(name,rows):
    with open(ROOT/'data'/name,'w',newline='') as f:
        w=csv.writer(f);w.writerow(['category','case','pedestrian','time_s','x_m','y_m']);w.writerows(rows)
if __name__=='__main__':
    p,manifest,flight,code=map(Path,sys.argv[1:])
    check(p,'38fc55af48dcc15458a481b1e5a51b9e36cf063f9921d37ee35f7457fa719a12')
    check(manifest,'d1a089391ffdca842dcfe8eb715aaec683645224361bd19b48501e34626832c1')
    check(flight,'b0b30c003e049a835d1019eeffd3c56181fa06e457e44a2dae4a746bcb1922fb')
    check(code,'a0bbc7b77ca6f26e968ae0d7f8649b4be1bb8a55f807d1bdcdbd96933d7ed583')
    with p.open('rb') as f: a=Safe(f).load()
    m=json.loads(manifest.read_text()); rows=[]
    for i in range(0,250,50):
        sid=a[13][i]; meta=m['scenarios'][i]; assert sid==meta['scenario']
        e=np.array(a[0][i]); assert np.allclose(e[5,0,1:3],[0,0]) and np.allclose(e[-1,0,1:3],[40,0])
        x=np.array(a[2][i]); assert x.shape==(76,meta['people'],6)
        for k in range(5,26):
            for row in x[k]: rows.append((meta['group'],sid,int(row[0]),(k-5)*.5,row[1],row[2]))
    write('kinematic_tracks.csv',rows)
    spec=importlib.util.spec_from_file_location('frozen_scenarios',code); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    frozen=json.loads(flight.read_text());assert mod.build()==frozen
    rows=[]
    for case in frozen['cases'][::5]:
        for name,seq in mod.positions(case).items():
            for k in range(0,2001,125):
                x,y,z=seq[k];rows.append((case['group'],case['id'],int(name[-2:]),k*.004,x,y))
    write('flight_tracks.csv',rows)
