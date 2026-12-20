
import os,hashlib
from pathlib import Path
from frozen_runner import build
from hb_cf_ppo.ecmh_e05b import AU
from hb_cf_ppo.ecmh_e05c import progressive
from ped_pred.DataLoader import DataLoader
frozen=Path('hb_cf_ppo/hb07/freeze_v1/hb_cf_ppo_v1.py')
assert hashlib.sha256(frozen.read_bytes()).hexdigest()=='41b0424f4006e149135af0f90594eaaf2ca775375270f288a19e58be878ab909'
ids=set(map(int,os.environ['E06F_IDS'].split(',')))
split=os.environ['E05C_SPLIT']
if split=='t4':
    dataset=Path(os.environ['HB08_DATASET']).resolve()
    assert hashlib.sha256(dataset.read_bytes()).hexdigest()==os.environ['HB08_DATA_SHA']
    original=DataLoader.load_preprocessed
    def controlled(self,data_file):
        assert self.phase=='val'; self.data_file=str(dataset); original(self,str(dataset)); assert ids<=set(self.scenario_num_list)
    DataLoader.load_preprocessed=controlled
text=build(frozen.read_text())
patch=Path(__file__).with_name('goal_patch.py').read_text()
anchor='def hb07a_evaluate('
assert text.count(anchor)==1
text=text.replace(anchor,patch+'\n'+anchor)

lo=text.index('                focus = None\n',text.index(anchor))
hi=text.index('                identical(obs,obs_before)',lo)
text=text[:lo]+'''                eligible=[i for i in people if len(history[i])==3]
                focus=min(eligible,key=lambda i:np.linalg.norm(people[i]-robot_before)) if eligible else None
                a=initial[1][0].cpu().numpy().copy()
                a[2]=toward_goal_z(z_before)
                base=dict(name='no_visible_people',strategy='nominal',action=a.tolist(),category='no_visible_people',clearance=None,margin_satisfied=None,evaluated_candidates=0,evaluated_branches=0)
                decision=e10_select(policy,env,obs,people,history,initial,model,base)

'''+text[hi:]
text=text.replace('E07a_causal_cv_gate_v1','E10_1_'+os.environ['E10_MODE'])
exec(compile(text,str(frozen),'exec'),{'__name__':'__main__','__file__':str(frozen.resolve()),'AU':AU,'progressive':progressive,'E05C_IDS':ids,'E05C_SPLIT':split})
