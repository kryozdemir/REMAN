"""E04 predictor and offline calibration; no simulator or PPO dependency."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

class AU:
    def __init__(self, bank):
        with np.load(bank, allow_pickle=False) as b:
            self.x=b['features'].astype(float); self.y=b['futures'].astype(float)
            self.ids=b['identities'][:,0].copy()
        self.scale=np.maximum(np.quantile(self.x[:,:3],.75,axis=0)-np.quantile(self.x[:,:3],.25,axis=0),.05)
        self.trees={}
        for flag in (0,1):
            ix=np.flatnonzero(self.x[:,3]==flag)
            assert len(ix)>=128
            self.trees[flag]=(ix,cKDTree(self.x[ix,:3]/self.scale))
    def retrieve(self,q):
        ix,tree=self.trees[int(q[3])]; d,n=tree.query(q[:3]/self.scale,k=128)
        y=self.y[ix[n]]; w=np.exp(-.5*(d/max(d[-1],1e-12))**2/.25**2); w/=w.sum()
        c=np.einsum('k,kij->ij',w,y); dist=np.linalg.norm(y-c,axis=-1).max(1)
        spread=max(.05,float(np.sqrt(w@(dist**2))))
        return y,w,c,spread
    def adaptive(self,y,w,c):
        pair=np.maximum.reduce([cdist(y[:,j],y[:,j]) for j in range(3)])
        covered=np.linalg.norm(y-c,axis=-1).max(1)<=.20; paths=[c]
        for _ in range(4):
            if w@covered>=.90: break
            gain=(pair<=.20)@(w*(~covered)); j=int(gain.argmax())
            if gain[j]<=1e-12: break
            paths.append(y[j]); covered|=pair[j]<=.20
        return np.asarray(paths),float(w@covered)
    def prepare(self,past):
        p=np.asarray(past,dtype=float); assert p.shape==(3,2) and np.isfinite(p).all()
        v=(p[2]-p[1])/.5; pv=(p[1]-p[0])/.5; speed=np.linalg.norm(v); a=(v-pv)/.5
        h=v if speed>.2 else pv; stationary=np.linalg.norm(h)<=.2
        d=np.array([1.,0.]) if stationary else h/np.linalg.norm(h)
        R=np.column_stack([d,[-d[1],d[0]]]); la=a@R
        y,w,c,spread=self.retrieve(np.array([speed,*la,int(stationary)]))
        return y,w,c,spread,R,p[2]
    def calibrate(self,holdout):
        with np.load(holdout,allow_pickle=False) as h:
            q=h['features'].astype(float); t=h['futures'].astype(float); ids=h['identities'][:,0]
        assert not set(ids)&set(self.ids)
        scores=[]; err=[]; counts=[]
        for qi,ti in zip(q,t):
            y,w,c,s=self.retrieve(qi); e=np.linalg.norm(c-ti,axis=-1); scores.append(e.max()/s); err.append(e)
            paths,_=self.adaptive(y,w,c); counts.append(len(paths))

        a=np.sort(scores); self.factor=float(a[int(np.ceil(.9*(len(a)-1)))])
        e=np.asarray(err)
        return {'windows':len(q),'people':len(set(ids)),'center_ADE':float(e.mean()),'center_FDE':float(e[:,-1].mean()),'mean_K':float(np.mean(counts)),'center_radius_factor':self.factor,'in_sample_coverage':float(np.mean(np.asarray(scores)<=self.factor))}
