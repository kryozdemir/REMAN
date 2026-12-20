"""Patch frozen HB-CF-PPO in memory only. Compile-only mode requires no simulator."""
import os, hashlib
from pathlib import Path

EXPECTED='41b0424f4006e149135af0f90594eaaf2ca775375270f288a19e58be878ab909'
DATA_SHA=os.environ.get('HB08_DATA_SHA','70d9d87b3c8f17ef513df05b7cb70ba4870ffe4113ac25a53f17d0069e9aa098')

def build(s):
    start=s.index('def evaluate_candidate(')
    head,body=s[:start],s[start:]
    def replace(old,new):
        nonlocal body
        assert body.count(old)==1,repr(old)
        body=body.replace(old,new)
    replace('        "branches":len(branches),','        "branches":len(branches),\n        "first_clearance":float(min(b["step_clearances"][0] for b in branches)),')
    replace('''def choose_closed_loop(
    policy,env,obs,people,futures,
    initial
):''','''def choose_closed_loop(
    policy,env,obs,people,futures,
    initial,candidate_fn=None
):''')
    replace('        c = evaluate_candidate(\n','        c = (candidate_fn or evaluate_candidate)(\n')
    replace('    model = ECMH(ECMH_BANK)', '''    model = AU(ECMH_BANK)
    calibration = model.calibrate(ECMH_BANK.parent/'internal_holdout.npz')
    (ROOT/'calibration.json').write_text(json.dumps(calibration,indent=2))''')
    replace('            scenario = int(env.scenario_num)', '''            scenario = int(env.scenario_num)
            if scenario not in E05C_IDS:
                continue''')
    lo=body.index('                        hypotheses,weights = ('); hi=body.index('\n                else:\n\n                    # No currently visible people.',lo)
    body=body[:lo]+'''                        decision = progressive(policy,env,obs,people,initial,model,past,focus,futures,
                            evaluate_candidate,choose_closed_loop,HB_MARGIN,GOAL_ALTITUDE,ATOL)
                    else:
                        decision = choose_closed_loop(policy,env,obs,people,futures,initial)
                        decision["e05c_gate"] = "cv_no_history"
'''+body[hi:]
    replace('        assert len(episodes)==48','        assert len(episodes)==len(E05C_IDS)')
    replace('        })==48','        })==len(E05C_IDS)')
    replace('''        }==set(
            env.dataloader.scenario_num_list
        )''','        }==E05C_IDS')
    replace('            "episodes":len(episodes),','            "episodes":len(episodes),\n            "e05c_split":E05C_SPLIT,\n            "e05c_rule":"E07a_causal_cv_gate_v1",')
    replace('print("HB07b: PASS")','print("E07a PILOT: PASS")')
    return head+body

def main():
    frozen=Path('hb_cf_ppo/hb07/freeze_v1/hb_cf_ppo_v1.py')
    assert hashlib.sha256(frozen.read_bytes()).hexdigest()==EXPECTED
    text=build(frozen.read_text())
    code=compile(text,str(frozen),'exec')
    if os.environ.get('E05C_COMPILE_ONLY')=='1':
        print('PATCH COMPILE: PASS'); return
    from hb_cf_ppo.ecmh_e05b import AU
    from hb_cf_ppo.ecmh_e05c import progressive as original_progressive
    from adaptive_gate import adaptive
    def progressive(*args):
        return adaptive(*args,progressive=original_progressive)
    from ped_pred.DataLoader import DataLoader
    split=os.environ['E05C_SPLIT']; assert split in ('hbs','t4')
    ids=set(map(int,os.environ['E06F_IDS'].split(',')))
    if split=='t4':
        dataset=Path(os.environ['HB08_DATASET']).resolve()
        assert hashlib.sha256(dataset.read_bytes()).hexdigest()==DATA_SHA
        original_load=DataLoader.load_preprocessed
        def controlled_load(self,data_file):
            assert self.phase=='val'; self.data_file=str(dataset); original_load(self,str(dataset))
            assert ids <= set(self.scenario_num_list)
        DataLoader.load_preprocessed=controlled_load
    exec(code,{'__name__':'__main__','__file__':str(frozen.resolve()),'AU':AU,'progressive':progressive,'E05C_IDS':ids,'E05C_SPLIT':split})

if __name__=='__main__': main()
