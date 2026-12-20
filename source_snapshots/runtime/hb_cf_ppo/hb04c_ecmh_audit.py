import os
import sys
import json
import hashlib
from pathlib import Path

import torch
import numpy as np

import rl.evaluation_p09_validation as evaluator


ROOT = Path(os.environ["HB04_OUT"])

CHECKPOINT = Path(
    os.environ["P09_CHECKPOINT"]
)

EXPECTED_SHA = (
    "6023b135c8723e13533ce065d08cde2b9"
    "c944ea6bd95424f2d7038e54f13fd56"
)

ATOL = 1e-6
MAX_STEPS = 12


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def clone(x):

    if isinstance(x, torch.Tensor):
        return x.detach().clone()

    if isinstance(x, dict):
        return {
            k: clone(v)
            for k, v in x.items()
        }

    if isinstance(x, tuple):
        return tuple(clone(v) for v in x)

    if isinstance(x, list):
        return [clone(v) for v in x]

    return x


def identical(a, b):

    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)

    elif isinstance(a, dict):
        assert a.keys() == b.keys()

        for k in a:
            identical(a[k], b[k])

    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)

        for x, y in zip(a, b):
            identical(x, y)

    else:
        assert a == b


def equivalent(a, b):

    if isinstance(a, torch.Tensor):

        assert torch.isfinite(a).all()
        assert torch.isfinite(b).all()

        assert torch.allclose(
            a, b,
            atol=ATOL,
            rtol=0
        )

    elif isinstance(a, dict):

        assert a.keys() == b.keys()

        for k in a:
            equivalent(a[k], b[k])

    elif isinstance(a, (tuple, list)):

        assert len(a) == len(b)

        for x, y in zip(a, b):
            equivalent(x, y)


@torch.no_grad()
def query(policy, obs, hidden, mask):

    result = policy.act(
        clone(obs),
        clone(hidden),
        clone(mask),
        deterministic=True
    )

    result = clone(result)

    assert torch.isfinite(result[1]).all()

    return result


def perturb(obs, direction):




    out = clone(obs)

    edges = out["spatial_edges"]

    assert edges.ndim == 3
    assert edges.shape[-1] >= 2

    masks = out["visible_masks"][0]
    masks = masks.reshape(-1).bool()

    assert len(masks) == edges.shape[1]

    indices = torch.nonzero(
        masks,
        as_tuple=False
    ).flatten()

    if len(indices) == 0:
        return out, False

    i = int(indices[0])

    edges[0, i, 0] += direction * 0.25

    return out, True


def action_difference(a, b):

    delta = a[1][..., :2] - b[1][..., :2]

    return float(
        delta.abs().max().item()
    )


def audit_evaluate(
    actor_critic,
    eval_envs,
    num_processes,
    device,
    logging,
    config,
    args,
    visualize=False
):

    policy = actor_critic

    assert not policy.training

    assert not any(
        p.requires_grad
        for p in policy.parameters()
    )

    assert num_processes == 1

    initial_sha = sha256(CHECKPOINT)

    assert initial_sha == EXPECTED_SHA

    initial_weights = clone(
        policy.state_dict()
    )

    hidden = {
        "human_node_rnn": torch.zeros(
            1, 1,
            policy.base.human_node_rnn_size,
            device=device
        ),
        "human_human_edge_rnn": torch.zeros(
            1,
            policy.base.human_num + 1,
            policy.base.human_human_edge_rnn_size,
            device=device
        )
    }

    mask = torch.zeros(
        1, 1,
        device=device
    )

    rows = []

    try:

        obs = eval_envs.reset()

        print(
            "OBSERVATION SHAPES:",
            {
                k: list(v.shape)
                for k, v in obs.items()
            }
        )

        print(
            "HIDDEN SHAPES:",
            {
                k: list(v.shape)
                for k, v in hidden.items()
            }
        )

        for step in range(MAX_STEPS):

            obs_before = clone(obs)
            hidden_before = clone(hidden)
            mask_before = clone(mask)



            original = query(
                policy, obs, hidden, mask
            )

            repeat = query(
                policy, obs, hidden, mask
            )

            equivalent(original, repeat)

            assert original[1].shape[-1] == 3



            obs_a, visible_a = perturb(obs, +1)

            obs_b, visible_b = perturb(obs, -1)

            a1 = query(
                policy, obs_a, hidden, mask
            )

            b1 = query(
                policy, obs_b, hidden, mask
            )



            b2 = query(
                policy, obs_b, hidden, mask
            )

            a2 = query(
                policy, obs_a, hidden, mask
            )

            equivalent(a1, a2)
            equivalent(b1, b2)





            next_mask = torch.ones_like(mask)

            aa1 = query(
                policy, obs_a,
                a1[3], next_mask
            )

            bb1 = query(
                policy, obs_b,
                b1[3], next_mask
            )

            bb2 = query(
                policy, obs_b,
                b1[3], next_mask
            )

            aa2 = query(
                policy, obs_a,
                a1[3], next_mask
            )

            equivalent(aa1, aa2)
            equivalent(bb1, bb2)




            original_after = query(
                policy, obs, hidden, mask
            )

            equivalent(
                original,
                original_after
            )

            identical(obs, obs_before)
            identical(hidden, hidden_before)
            identical(mask, mask_before)

            row = {
                "step": step + 1,
                "visible_slot":
                    bool(visible_a and visible_b),
                "original_action":
                    original[1].cpu().tolist(),
                "branch_a_action":
                    a1[1].cpu().tolist(),
                "branch_b_action":
                    b1[1].cpu().tolist(),
                "max_action_delta_a":
                    action_difference(original, a1),
                "max_action_delta_b":
                    action_difference(original, b1),
                "max_action_delta_ab":
                    action_difference(a1, b1),
                "second_query_delta_ab":
                    action_difference(aa1, bb1),
                "isolation": True,
                "order_independence": True
            }

            rows.append(row)

            print(json.dumps(row))




            hidden = clone(original[3])

            obs, rew, done, infos = (
                eval_envs.step(
                    clone(original[1])
                )
            )

            if bool(np.asarray(done).reshape(-1)[0]):
                break

            mask = torch.ones_like(mask)

        assert len(rows) > 0

        identical(
            initial_weights,
            policy.state_dict()
        )

        final_sha = sha256(CHECKPOINT)

        assert initial_sha == final_sha

        visible_rows = [
            r for r in rows
            if r["visible_slot"]
        ]

        responsive = [
            r for r in visible_rows
            if r["max_action_delta_ab"] > ATOL
        ]

        summary = {
            "steps": len(rows),
            "visible_probe_steps":
                len(visible_rows),
            "responsive_probe_steps":
                len(responsive),
            "max_horizontal_action_difference":
                max(
                    r["max_action_delta_ab"]
                    for r in rows
                ),
            "max_absolute_vertical_command":
                max(
                    abs(r["original_action"][0][2])
                    for r in rows
                ),
            "deterministic_repeat": "PASS",
            "observation_isolation": "PASS",
            "hidden_state_isolation": "PASS",
            "branch_order_independence": "PASS",
            "recurrent_branch_isolation": "PASS",
            "policy_weights_unchanged": True,
            "checkpoint_sha256_before":
                initial_sha,
            "checkpoint_sha256_after":
                final_sha,
            "ppo_training_steps": 0,
            "test_split_used": False,
            "p107_integration": False,
            "ecmh_rollout_tested": False,
            "probe_type":
                "synthetic observation perturbation"
        }

        (ROOT/"step_audit.json").write_text(
            json.dumps(rows, indent=2)
        )

        (ROOT/"summary.json").write_text(
            json.dumps(summary, indent=2)
        )

        print("\n===== HB04b SUMMARY =====")

        print(json.dumps(summary, indent=2))

    finally:
        eval_envs.close()

    print("HB04b: PASS")



import copy
from hb_cf_ppo.hb03b_ecmh import ECMH
from p09_physics_v2 import swept_clearance

ECMH_BANK = Path(
    "hb_cf_ppo/hb03/hypothesis_bank.npz"
)

DT = 0.5
HORIZON = 3
MAX_REAL_STEPS = 40


def base_env(envs):

    if hasattr(envs.venv, "envs"):
        return envs.venv.envs[0].env

    return envs.venv.unwrapped.envs[0].env


def xy(robot):

    return np.array([
        float(robot.px),
        float(robot.py)
    ])


def observed_people(env):

    people = {}

    for i in range(env.scen_max_human_num):

        if not env.ped_visibility[i]:
            continue

        if not bool(env.peds.curr_mask[-1,i]):
            continue

        p = np.array([
            float(env.peds.px[i]),
            float(env.peds.py[i])
        ])

        assert np.isfinite(p).all()

        people[i] = p

    return people


def update_history(history, people, frame):




    for i,p in people.items():

        old = history.get(i, [])

        if old and old[-1][0] != frame-1:
            old = []

        history[i] = (
            old + [(frame,p.copy())]
        )[-3:]

    for i in list(history):

        if i not in people:
            del history[i]


def nominal_predictions(people, history):

    result = {}

    for i,p in people.items():

        h = history[i]

        if len(h) >= 2:

            v = (
                h[-1][1]-h[-2][1]
            )/DT

        else:
            v = np.zeros(2)

        result[i] = (
            p[None,:]
            + DT*np.arange(1,4)[:,None]*v
        )

    return result


def synthetic_observation(env, robot, positions, template):




    shadow = copy.copy(env)

    shadow.robot = robot

    n = env.scen_max_human_num

    pos = torch.zeros(
        1,n,5,
        dtype=torch.float32
    )

    presence = torch.zeros(
        1,n,
        dtype=torch.int8
    )

    for i,p in positions.items():

        pos[0,i,:2] = torch.tensor(
            p,dtype=torch.float32
        )

        presence[0,i] = 1

    raw = shadow.generate_ob(
        {
            "peds":{
                "pos":pos,
                "mask":presence
            }
        },
        sort=True,
        reset=False
    )

    out = {}

    for k,v in template.items():

        assert k in raw, k

        out[k] = torch.as_tensor(
            raw[k],
            dtype=v.dtype,
            device=v.device
        ).reshape_as(v)

        assert torch.isfinite(out[k]).all()

    return out


def rollout(policy, env, template, people,
            predictions, initial_result):



    robot = copy.copy(env.robot)

    robot.generated_traj_UptoNow = (
        env.robot.generated_traj_UptoNow.clone()
    )

    hidden = clone(initial_result[3])

    action = clone(initial_result[1])

    trajectory = [xy(robot).tolist()]
    actions = []

    min_clearance = float("inf")

    previous_people = {
        i:p.copy()
        for i,p in people.items()
    }

    for k in range(HORIZON):

        before = xy(robot)

        a = action[0].cpu().numpy().copy()

        assert a.shape == (3,)

        assert abs(float(a[2])) < ATOL

        clipped = robot.policy.clip_action(
            a[:2],robot.v_pref
        )

        robot.step(clipped)

        after = xy(robot)

        robot.dataset_curr_timestep = (
            float(robot.dataset_curr_timestep)+DT
        )

        current_people = {
            i:predictions[i][k]
            for i in people
        }

        for i,p in current_people.items():

            c = swept_clearance(
                [*before,1.2],
                [*after,1.2],
                previous_people[i],
                p,
                float(env.peds.radius),
                float(robot.radius)
            )

            min_clearance = min(
                min_clearance,float(c)
            )

        trajectory.append(after.tolist())

        actions.append(a.tolist())

        branch_obs = synthetic_observation(
            env,
            robot,
            current_people,
            template
        )

        mask = torch.ones(
            1,1,
            device=action.device
        )

        result = query(
            policy,
            branch_obs,
            hidden,
            mask
        )

        action = result[1]
        hidden = result[3]

        previous_people = current_people

    return {
        "trajectory":trajectory,
        "actions":actions,
        "terminal_action":
            action[0].cpu().tolist(),
        "min_clearance":
            float(min_clearance),
        "predicted_collision":
            bool(min_clearance < 0)
    }


def branch_difference(a,b):

    ta = np.asarray(a["trajectory"])
    tb = np.asarray(b["trajectory"])

    aa = np.asarray(a["actions"])
    ab = np.asarray(b["actions"])

    return {
        "trajectory_difference":float(
            np.linalg.norm(
                ta-tb,axis=1
            ).max()
        ),
        "action_difference":float(
            np.abs(aa-ab).max()
        )
    }


def ecmh_evaluate(
    actor_critic,eval_envs,num_processes,
    device,logging,config,args,
    visualize=False
):

    policy = actor_critic

    assert not policy.training

    assert not any(
        p.requires_grad
        for p in policy.parameters()
    )

    assert sha256(CHECKPOINT) == EXPECTED_SHA

    weights_before = clone(
        policy.state_dict()
    )

    env = base_env(eval_envs)

    assert env.phase == "val"
    assert env.dataloader.phase == "val"

    assert abs(float(env.time_step)-DT)<ATOL

    model = ECMH(ECMH_BANK)

    hidden = {
        "human_node_rnn":torch.zeros(
            1,1,
            policy.base.human_node_rnn_size,
            device=device
        ),
        "human_human_edge_rnn":torch.zeros(
            1,policy.base.human_num+1,
            policy.base.human_human_edge_rnn_size,
            device=device
        )
    }

    mask = torch.zeros(
        1,1,device=device
    )

    rows = []
    history = {}

    real_steps = 0
    no_op_checks = 0

    try:

        obs = eval_envs.reset()

        for step in range(MAX_REAL_STEPS):

            real_steps += 1

            people = observed_people(env)

            update_history(
                history,people,int(env.frame)
            )

            initial = query(
                policy,obs,hidden,mask
            )

            eligible = [
                i for i in people
                if len(history[i]) == 3
            ]

            if eligible:

                focus = min(
                    eligible,
                    key=lambda i:np.linalg.norm(
                        people[i]-xy(env.robot)
                    )
                )

                past = np.asarray([
                    p for _,p in history[focus]
                ])

                hypotheses,prob = model.predict(
                    past
                )

                obs_before = clone(obs)
                hidden_before = clone(hidden)

                robot_before = xy(env.robot)
                frame_before = int(env.frame)




                reconstructed = synthetic_observation(
                    env,
                    copy.copy(env.robot),
                    people,
                    obs
                )

                equivalent(
                    obs,reconstructed
                )

                no_op_checks += 1

                nominal = nominal_predictions(
                    people,history
                )

                cv = rollout(
                    policy,env,obs,
                    people,nominal,initial
                )

                branches = []

                for j,h in enumerate(hypotheses):

                    prediction = {
                        i:p.copy()
                        for i,p in nominal.items()
                    }

                    prediction[focus] = h.copy()

                    branch = rollout(
                        policy,env,obs,
                        people,prediction,
                        initial
                    )

                    branch.update({
                        "hypothesis":j,
                        "weight":float(prob[j]),
                        "pedestrian_future":
                            h.tolist()
                    })

                    branches.append(branch)




                for b in branches:

                    assert np.allclose(
                        b["actions"][0],
                        cv["actions"][0],
                        atol=ATOL,rtol=0
                    )

                    assert np.allclose(
                        b["trajectory"][1],
                        cv["trajectory"][1],
                        atol=ATOL,rtol=0
                    )



                for b in reversed(branches):

                    prediction = {
                        i:p.copy()
                        for i,p in nominal.items()
                    }

                    prediction[focus] = (
                        hypotheses[b["hypothesis"]]
                    )

                    repeated = rollout(
                        policy,env,obs,
                        people,prediction,
                        initial
                    )

                    for key in (
                        "actions","trajectory",
                        "terminal_action",
                        "min_clearance"
                    ):

                        assert np.allclose(
                            b[key],repeated[key],
                            atol=ATOL,rtol=0
                        )

                identical(obs,obs_before)

                identical(hidden,hidden_before)

                assert int(env.frame)==frame_before

                assert np.array_equal(
                    xy(env.robot),robot_before
                )

                equivalent(
                    initial,
                    query(policy,obs,hidden,mask)
                )

                differences = [
                    branch_difference(b,cv)
                    for b in branches
                ]

                row = {
                    "scenario":int(env.scenario_num),
                    "step":step+1,
                    "frame":frame_before,
                    "focus_slot":focus,
                    "visible_people":len(people),
                    "focus_past":past.tolist(),
                    "num_hypotheses":len(branches),
                    "cv":cv,
                    "ecmh":branches,
                    "max_trajectory_difference":max(
                        d["trajectory_difference"]
                        for d in differences
                    ),
                    "max_action_difference":max(
                        d["action_difference"]
                        for d in differences
                    ),
                    "clearance_spread":float(
                        np.ptp([
                            b["min_clearance"]
                            for b in branches
                        ])
                    )
                }

                rows.append(row)

                print(
                    "HB04c",
                    "step",step+1,
                    "branches",len(branches),
                    "action_delta",
                    row["max_action_difference"],
                    "path_delta",
                    row["max_trajectory_difference"]
                )



            hidden = clone(initial[3])

            obs,rew,done,infos = eval_envs.step(
                clone(initial[1])
            )

            if bool(
                np.asarray(done).reshape(-1)[0]
            ):
                break

            mask = torch.ones_like(mask)

        identical(
            weights_before,
            policy.state_dict()
        )

        assert sha256(CHECKPOINT)==EXPECTED_SHA

        assert rows, "No eligible observed history"

        summary = {
            "real_steps":real_steps,
            "evaluated_states":len(rows),
            "total_ecmh_branches":sum(
                r["num_hypotheses"]
                for r in rows
            ),
            "observation_no_op_checks":no_op_checks,
            "states_with_action_difference":sum(
                r["max_action_difference"]>ATOL
                for r in rows
            ),
            "max_action_difference":max(
                r["max_action_difference"]
                for r in rows
            ),
            "mean_trajectory_difference":float(
                np.mean([
                    r["max_trajectory_difference"]
                    for r in rows
                ])
            ),
            "max_trajectory_difference":max(
                r["max_trajectory_difference"]
                for r in rows
            ),
            "max_clearance_spread":max(
                r["clearance_spread"]
                for r in rows
            ),
            "cv_predicted_collision_states":sum(
                r["cv"]["predicted_collision"]
                for r in rows
            ),
            "ecmh_any_predicted_collision_states":sum(
                any(
                    b["predicted_collision"]
                    for b in r["ecmh"]
                )
                for r in rows
            ),
            "common_first_action":"PASS",
            "branch_order_independence":"PASS",
            "policy_integrity":"PASS",
            "checkpoint_sha256":EXPECTED_SHA,
            "future_ground_truth_used":False,
            "ppo_training_steps":0,
            "test_split_used":False,
            "altitude":1.2,
            "horizon_seconds":1.5
        }

        (ROOT/"ecmh_rollouts.json").write_text(
            json.dumps(rows,indent=2)
        )

        (ROOT/"summary.json").write_text(
            json.dumps(summary,indent=2)
        )

        print(json.dumps(summary,indent=2))

    finally:

        eval_envs.close()

    print("HB04c: PASS")




evaluator.evaluate = ecmh_evaluate

entry = Path("test_p107_empirical.py")

source = entry.read_text()




old_import = "import p107_empirical_integration"

old_install = "p107_empirical_integration.install()"

assert source.count(old_import) == 1
assert source.count(old_install) == 1

source = source.replace(
    old_import,
    "pass"
)

source = source.replace(
    old_install,
    "pass"
)

print("P107 SOCIAL INTEGRATION: DISABLED")

sys.argv = [
    str(entry),
    "--test_model",
    "No_pred"
]

exec(
    compile(source, str(entry), "exec"),
    {
        "__name__": "__main__",
        "__file__": str(entry.resolve())
    }
)

