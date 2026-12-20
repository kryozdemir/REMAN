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

        raw_before_clip = a.copy()

        clipped = robot.policy.clip_action(
            a[:2].copy(),robot.v_pref
        )

        assert np.array_equal(
            a,raw_before_clip
        ), "RAW ACTION MUTATED"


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




from hb_cf_ppo.hb05_geometry import (
    effective_radius,
    project_people
)

ALTITUDES = [
    1.2,1.7,1.9,2.1,2.3,2.5
]

MAX_STEPS_HB05 = 40


def hb05_evaluate(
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

    assert sha256(CHECKPOINT)==EXPECTED_SHA

    weights_before = clone(
        policy.state_dict()
    )

    env = base_env(eval_envs)

    assert env.phase=="val"
    assert env.dataloader.phase=="val"

    rh = float(env.peds.radius)
    rr = float(env.robot.radius)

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
    states = 0
    real_steps = 0

    try:

        obs = eval_envs.reset()

        for step in range(MAX_STEPS_HB05):

            real_steps += 1

            real = query(
                policy,obs,hidden,mask
            )

            people = observed_people(env)

            if people:

                states += 1

                obs_before = clone(obs)

                hidden_before = clone(hidden)

                robot_before = xy(env.robot)

                frame_before = int(env.frame)

                z_before = float(env.robot.z)

                no_op = synthetic_observation(
                    env,
                    copy.copy(env.robot),
                    people,
                    obs
                )

                equivalent(obs,no_op)

                for z in ALTITUDES:

                    robot = copy.copy(env.robot)

                    robot.z = z
                    robot.vz = 0.0

                    altitude_obs = clone(obs)

                    altitude_obs[
                        "robot_node"
                    ][0,0,-3:] = torch.tensor(
                        [
                            z/3.5,
                            (robot.gz-z)/3.5,
                            0.0
                        ],
                        dtype=obs[
                            "robot_node"
                        ].dtype,
                        device=device
                    )

                    altitude_result = query(
                        policy,
                        altitude_obs,
                        hidden,mask
                    )

                    projected = project_people(
                        xy(robot),
                        people,z,rh,rr
                    )

                    geometry_obs = (
                        synthetic_observation(
                            env,
                            robot,
                            projected,
                            obs
                        )
                    )

                    result = query(
                        policy,
                        geometry_obs,
                        hidden,mask
                    )

                    repeated = query(
                        policy,
                        geometry_obs,
                        hidden,mask
                    )

                    equivalent(result,repeated)

                    if z==1.2:

                        equivalent(
                            geometry_obs,obs
                        )

                        equivalent(result,real)

                    radius,gap = (
                        effective_radius(
                            z,rh,rr
                        )
                    )

                    row = {
                        "scenario":
                            int(env.scenario_num),
                        "step":step+1,
                        "z":z,
                        "visible_real_people":
                            len(people),
                        "virtual_obstacles":
                            len(projected),
                        "effective_radius":
                            radius,
                        "vertical_gap":gap,
                        "original_action":
                            real[1].cpu().tolist(),
                        "altitude_only_action":
                            altitude_result[1]
                            .cpu().tolist(),
                        "geometry_action":
                            result[1].cpu().tolist(),
                        "altitude_only_delta":
                            action_difference(
                                real,altitude_result
                            ),
                        "geometry_delta":
                            action_difference(
                                altitude_result,result
                            )
                    }

                    rows.append(row)

                identical(obs,obs_before)

                identical(hidden,hidden_before)

                assert int(env.frame)==frame_before

                assert float(env.robot.z)==z_before

                assert np.array_equal(
                    xy(env.robot),robot_before
                )

                equivalent(
                    real,
                    query(policy,obs,hidden,mask)
                )

                print(
                    "HB05a step",step+1,
                    "people",len(people),
                    "max geometry delta",
                    max(
                        r["geometry_delta"]
                        for r in rows[-len(ALTITUDES):]
                    )
                )



            hidden = clone(real[3])

            obs,rew,done,infos = eval_envs.step(
                clone(real[1])
            )

            if bool(
                np.asarray(done).reshape(-1)[0]
            ):
                break

            mask = torch.ones_like(mask)

        assert states>0

        identical(
            weights_before,
            policy.state_dict()
        )

        assert sha256(CHECKPOINT)==EXPECTED_SHA

        grouped = {}

        for z in ALTITUDES:

            subset = [
                r for r in rows if r["z"]==z
            ]

            grouped[str(z)] = {
                "states":len(subset),
                "max_altitude_only_delta":max(
                    r["altitude_only_delta"]
                    for r in subset
                ),
                "mean_geometry_delta":float(
                    np.mean([
                        r["geometry_delta"]
                        for r in subset
                    ])
                ),
                "max_geometry_delta":max(
                    r["geometry_delta"]
                    for r in subset
                ),
                "responsive_states":sum(
                    r["geometry_delta"]>ATOL
                    for r in subset
                )
            }

        summary = {
            "real_steps":real_steps,
            "evaluated_states":states,
            "total_probes":len(rows),
            "altitude_results":grouped,
            "baseline_no_op":"PASS",
            "policy_integrity":"PASS",
            "real_state_isolation":"PASS",
            "checkpoint_sha256":EXPECTED_SHA,
            "actual_vertical_movement":False,
            "ecmh_vertical_rollout":False,
            "ppo_training_steps":0,
            "test_split_used":False
        }

        (ROOT/"geometry_probes.json").write_text(
            json.dumps(rows,indent=2)
        )

        (ROOT/"summary.json").write_text(
            json.dumps(summary,indent=2)
        )

        print(json.dumps(summary,indent=2))

    finally:

        eval_envs.close()

    print("HB05a: PASS")




from p09_uav3d import advance_z

STRATEGIES = {
    "horizontal": 0.0,
    "ascend": 1.0,
    "descend": -1.0
}

MAX_REAL_STEPS_HB05B = 40


def rollout_3d(
    policy, env, template, people,
    predictions, initial_result,
    vz_command
):

    robot = copy.copy(env.robot)

    robot.generated_traj_UptoNow = (
        env.robot.generated_traj_UptoNow.clone()
    )

    hidden = clone(initial_result[3])
    action = clone(initial_result[1])

    trajectory = [
        [*xy(robot),float(robot.z)]
    ]

    actions = []
    clearances = []
    virtual_counts = []

    previous_people = {
        i:p.copy()
        for i,p in people.items()
    }

    rh = float(env.peds.radius)
    rr = float(robot.radius)

    for k in range(HORIZON):

        before = [
            *xy(robot),float(robot.z)
        ]

        a = action[0].cpu().numpy().copy()

        assert a.shape == (3,)
        assert np.isfinite(a).all()
        assert abs(float(a[2])) < ATOL

        robot.z,robot.vz = advance_z(
            float(robot.z),
            vz_command,
            DT,
            locked=False
        )

        raw_before_clip = a.copy()

        clipped = robot.policy.clip_action(
            a[:2].copy(),robot.v_pref
        )

        assert np.array_equal(
            a,raw_before_clip
        ), "RAW ACTION MUTATED"


        robot.step(clipped)

        robot.dataset_curr_timestep = (
            float(robot.dataset_curr_timestep)+DT
        )

        after = [
            *xy(robot),float(robot.z)
        ]

        assert 0.5-ATOL <= robot.z <= 3.5+ATOL

        assert abs(
            after[2]-before[2]
        ) <= DT+ATOL

        current_people = {
            i:predictions[i][k]
            for i in people
        }




        clearance_step = min(
            float(swept_clearance(
                before,
                after,
                previous_people[i],
                p,rh,rr
            ))
            for i,p in current_people.items()
        )

        assert np.isfinite(clearance_step)

        clearances.append(clearance_step)

        trajectory.append(after)

        a[2] = vz_command
        actions.append(a.tolist())



        projected = project_people(
            xy(robot),
            current_people,
            float(robot.z),
            rh,rr
        )

        virtual_counts.append(
            len(projected)
        )

        branch_obs = synthetic_observation(
            env,
            robot,
            projected,
            template
        )

        result = query(
            policy,
            branch_obs,
            hidden,
            torch.ones(
                1,1,
                device=action.device
            )
        )

        action = result[1]
        hidden = result[3]

        previous_people = current_people

    tr = np.asarray(
        trajectory,dtype=float
    )

    goal = np.array([
        float(robot.gx),
        float(robot.gy)
    ])

    progress = (
        np.linalg.norm(tr[0,:2]-goal)
        -np.linalg.norm(tr[-1,:2]-goal)
    )

    return {
        "trajectory":trajectory,
        "actions":actions,
        "terminal_action":
            action[0].cpu().tolist(),
        "min_clearance":
            float(min(clearances)),
        "step_clearances":
            clearances,
        "predicted_collision":
            bool(min(clearances)<0),
        "horizontal_progress":
            float(progress),
        "path_length_3d":
            float(np.linalg.norm(
                np.diff(tr,axis=0),
                axis=1
            ).sum()),
        "vertical_distance":
            float(np.abs(
                np.diff(tr[:,2])
            ).sum()),
        "final_z":
            float(tr[-1,2]),
        "virtual_obstacle_counts":
            virtual_counts
    }


def hb05b_evaluate(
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

    assert sha256(CHECKPOINT)==EXPECTED_SHA

    weights_before = clone(
        policy.state_dict()
    )

    env = base_env(eval_envs)

    assert env.phase=="val"
    assert env.dataloader.phase=="val"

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

    history = {}
    rows = []
    real_steps = 0

    try:

        obs = eval_envs.reset()

        for step in range(MAX_REAL_STEPS_HB05B):

            real_steps += 1

            real = query(
                policy,obs,hidden,mask
            )

            people = observed_people(env)

            update_history(
                history,
                people,
                int(env.frame)
            )

            eligible = [
                i for i in people
                if len(history[i])==3
            ]

            if eligible:

                obs_before = clone(obs)
                hidden_before = clone(hidden)

                robot_before = xy(env.robot)
                z_before = float(env.robot.z)
                frame_before = int(env.frame)

                assert abs(z_before-1.2)<ATOL

                focus = min(
                    eligible,
                    key=lambda i:np.linalg.norm(
                        people[i]-robot_before
                    )
                )

                past = np.asarray([
                    p for _,p in history[focus]
                ])

                hypotheses,weights = (
                    model.predict(past)
                )

                nominal = nominal_predictions(
                    people,history
                )

                futures = [
                    ("cv",1.0,nominal)
                ]

                for j,h in enumerate(hypotheses):

                    pred = {
                        i:p.copy()
                        for i,p in nominal.items()
                    }

                    pred[focus] = h.copy()

                    futures.append((
                        str(j),
                        float(weights[j]),
                        pred
                    ))

                branches = []

                for name,w,pred in futures:

                    for strategy,vz in STRATEGIES.items():

                        b = rollout_3d(
                            policy,env,obs,
                            people,pred,real,vz
                        )

                        b.update({
                            "strategy":strategy,
                            "hypothesis":name,
                            "weight":w
                        })




                        if strategy=="horizontal":

                            ref = rollout(
                                policy,env,obs,
                                people,pred,real
                            )

                            assert np.allclose(
                                np.asarray(
                                    b["trajectory"]
                                )[:,:2],
                                ref["trajectory"],
                                atol=ATOL,
                                rtol=0
                            )

                            assert np.allclose(
                                b["actions"],
                                ref["actions"],
                                atol=ATOL,
                                rtol=0
                            )

                            assert np.isclose(
                                b["min_clearance"],
                                ref["min_clearance"],
                                atol=ATOL,
                                rtol=0
                            )

                        branches.append(b)




                for strategy in STRATEGIES:

                    subset = [
                        b for b in branches
                        if b["strategy"]==strategy
                    ]

                    for b in subset:

                        assert np.allclose(
                            b["actions"][0],
                            subset[0]["actions"][0],
                            atol=ATOL,rtol=0
                        )

                        assert np.allclose(
                            b["trajectory"][1],
                            subset[0]["trajectory"][1],
                            atol=ATOL,rtol=0
                        )



                for b in reversed(branches):

                    pred = next(
                        p for name,w,p in futures
                        if name==b["hypothesis"]
                    )

                    repeated = rollout_3d(
                        policy,env,obs,
                        people,pred,real,
                        STRATEGIES[b["strategy"]]
                    )

                    for key in [
                        "trajectory",
                        "actions",
                        "min_clearance",
                        "terminal_action"
                    ]:

                        assert np.allclose(
                            b[key],
                            repeated[key],
                            atol=ATOL,rtol=0
                        )

                identical(obs,obs_before)
                identical(hidden,hidden_before)

                assert int(env.frame)==frame_before

                assert float(
                    env.robot.z
                )==z_before

                assert np.array_equal(
                    xy(env.robot),
                    robot_before
                )

                equivalent(
                    real,
                    query(policy,obs,hidden,mask)
                )

                grouped = {}

                for strategy in STRATEGIES:

                    subset = [
                        b for b in branches
                        if b["strategy"]==strategy
                        and b["hypothesis"]!="cv"
                    ]

                    grouped[strategy] = {
                        "worst_clearance":min(
                            b["min_clearance"]
                            for b in subset
                        ),
                        "mean_progress":float(
                            np.mean([
                                b["horizontal_progress"]
                                for b in subset
                            ])
                        ),
                        "collision_hypotheses":sum(
                            b["predicted_collision"]
                            for b in subset
                        )
                    }

                row = {
                    "scenario":
                        int(env.scenario_num),
                    "step":step+1,
                    "frame":frame_before,
                    "focus_slot":focus,
                    "hypotheses":len(hypotheses),
                    "focus_history":past.tolist(),
                    "branches":branches,
                    "strategies":grouped
                }

                rows.append(row)

                print(
                    "HB05b step",step+1,
                    "branches",len(branches),
                    "clearances",
                    {
                        k:round(
                            v["worst_clearance"],4
                        )
                        for k,v in grouped.items()
                    }
                )




            hidden = clone(real[3])

            obs,rew,done,infos = eval_envs.step(
                clone(real[1])
            )

            if bool(
                np.asarray(done).reshape(-1)[0]
            ):
                break

            mask = torch.ones_like(mask)

        assert rows

        identical(
            weights_before,
            policy.state_dict()
        )

        assert sha256(CHECKPOINT)==EXPECTED_SHA

        horizontal_collision = sum(
            r["strategies"]["horizontal"]
            ["collision_hypotheses"]>0
            for r in rows
        )

        strategy_results = {}

        for strategy in STRATEGIES:

            subset = [
                r["strategies"][strategy]
                for r in rows
            ]

            gain = [
                r["strategies"][strategy]
                ["worst_clearance"]
                -r["strategies"]["horizontal"]
                ["worst_clearance"]
                for r in rows
            ]

            strategy_results[strategy] = {
                "mean_worst_clearance":
                    float(np.mean([
                        x["worst_clearance"]
                        for x in subset
                    ])),
                "minimum_worst_clearance":
                    min(
                        x["worst_clearance"]
                        for x in subset
                    ),
                "mean_clearance_gain_vs_horizontal":
                    float(np.mean(gain)),
                "max_clearance_gain_vs_horizontal":
                    float(max(gain)),
                "mean_horizontal_progress":
                    float(np.mean([
                        x["mean_progress"]
                        for x in subset
                    ])),
                "predicted_collision_states":
                    sum(
                        x["collision_hypotheses"]>0
                        for x in subset
                    )
            }

        summary = {
            "real_steps":real_steps,
            "evaluated_states":len(rows),
            "total_branches":sum(
                len(r["branches"])
                for r in rows
            ),
            "horizontal_collision_states":
                horizontal_collision,
            "strategy_results":strategy_results,
            "horizontal_equivalence":"PASS",
            "common_first_action":"PASS",
            "branch_order_independence":"PASS",
            "real_state_isolation":"PASS",
            "policy_integrity":"PASS",
            "checkpoint_sha256":EXPECTED_SHA,
            "actual_vertical_movement":False,
            "future_ground_truth_used":False,
            "ppo_training_steps":0,
            "test_split_used":False,
            "horizon_seconds":1.5
        }

        (ROOT/"combined_rollouts.json").write_text(
            json.dumps(rows,indent=2)
        )

        (ROOT/"summary.json").write_text(
            json.dumps(summary,indent=2)
        )

        print("\n===== HB05b SUMMARY =====")
        print(json.dumps(summary,indent=2))

    finally:

        eval_envs.close()

    print("HB05b: PASS")




import time
from collections import Counter

THRESHOLDS = [0.0, 0.05, 0.25]


def classify(cv, worst, threshold):

    if cv >= threshold:

        if worst >= threshold:
            return "A"

        return "B"

    if worst < threshold:
        return "C"

    return "D"


def hb06a_evaluate(
    actor_critic, eval_envs, num_processes,
    device, logging, config, args,
    visualize=False
):

    policy = actor_critic

    assert not policy.training
    assert not any(
        p.requires_grad
        for p in policy.parameters()
    )

    assert sha256(CHECKPOINT)==EXPECTED_SHA

    weights_before = clone(policy.state_dict())

    env = base_env(eval_envs)

    assert env.phase=="val"
    assert env.dataloader.phase=="val"

    model = ECMH(ECMH_BANK)

    n_episodes = env.dataloader.num_scenarios

    assert n_episodes==48

    states = []
    episodes = []

    total_steps = 0
    total_branches = 0

    start = time.time()

    try:

        for ep in range(n_episodes):

            env.episode_k = ep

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

            history = {}

            obs = eval_envs.reset()

            scenario = int(env.scenario_num)

            episode_steps = 0
            episode_states = 0

            episode_start = len(states)

            done = False

            while not done:

                total_steps += 1
                episode_steps += 1

                people = observed_people(env)

                update_history(
                    history,people,int(env.frame)
                )

                real = query(
                    policy,obs,hidden,mask
                )

                eligible = [
                    i for i in people
                    if len(history[i])==3
                ]

                if eligible:

                    episode_states += 1

                    robot_before = xy(env.robot)

                    frame_before = int(env.frame)

                    focus = min(
                        eligible,
                        key=lambda i:np.linalg.norm(
                            people[i]-robot_before
                        )
                    )

                    past = np.asarray([
                        p for _,p in history[focus]
                    ])

                    hypotheses,weights = (
                        model.predict(past)
                    )

                    nominal = nominal_predictions(
                        people,history
                    )

                    cv = rollout_3d(
                        policy,env,obs,
                        people,nominal,real,0.0
                    )

                    branches = []

                    for j,h in enumerate(hypotheses):

                        pred = {
                            i:p.copy()
                            for i,p in nominal.items()
                        }

                        pred[focus] = h.copy()

                        b = rollout_3d(
                            policy,env,obs,
                            people,pred,real,0.0
                        )

                        b.update({
                            "hypothesis":j,
                            "weight":float(weights[j])
                        })

                        assert np.allclose(
                            b["actions"][0],
                            cv["actions"][0],
                            atol=ATOL,
                            rtol=0
                        )

                        branches.append(b)

                    total_branches += (
                        1+len(branches)
                    )

                    cv_clear = float(
                        cv["min_clearance"]
                    )

                    worst = min(
                        b["min_clearance"]
                        for b in branches
                    )

                    best = max(
                        b["min_clearance"]
                        for b in branches
                    )

                    row = {
                        "scenario":scenario,
                        "step":episode_steps,
                        "frame":frame_before,
                        "visible_people":len(people),
                        "focus_slot":focus,
                        "focus_history":past.tolist(),
                        "robot_xy":
                            robot_before.tolist(),
                        "cv_clearance":cv_clear,
                        "ecmh_worst_clearance":worst,
                        "ecmh_best_clearance":best,
                        "clearance_spread":best-worst,
                        "cv_minus_ecmh_worst":
                            cv_clear-worst,
                        "hypotheses":len(branches),
                        "classification":{
                            str(t):classify(
                                cv_clear,worst,t
                            )
                            for t in THRESHOLDS
                        }
                    }

                    if min(cv_clear,worst)<0.25:

                        row["cv_rollout"] = cv

                        row["ecmh_rollouts"] = (
                            branches
                        )


                    if min(cv_clear,worst)<0.25:

                        obs_snapshot = clone(obs)
                        hidden_snapshot = clone(hidden)

                        futures = [
                            ("cv",1.0,nominal)
                        ]

                        for j,h in enumerate(hypotheses):

                            pred = {
                                i:p.copy()
                                for i,p in nominal.items()
                            }

                            pred[focus] = h.copy()

                            futures.append((
                                str(j),
                                float(weights[j]),
                                pred
                            ))

                        alternatives,decisions = (
                            evaluate_alternatives(
                                policy,env,obs,people,
                                futures,real
                            )
                        )

                        row["alternatives"] = alternatives
                        row["decisions"] = decisions


                        recovery = recovery_audit(
                            policy,env,obs,people,
                            futures,real,alternatives
                        )

                        if recovery is not None:

                            row["recovery"] = recovery

                            print(
                                "HB06d recovery",
                                scenario,
                                episode_steps,
                                recovery["category"],
                                recovery["selected_candidate"],
                                recovery["selected_clearance"]
                            )


                        identical(obs,obs_snapshot)
                        identical(hidden,hidden_snapshot)

                        equivalent(
                            real,
                            query(policy,obs,hidden,mask)
                        )

                        print(
                            "HB06b alternatives",
                            scenario,episode_steps,
                            decisions["0.05"]
                        )

                    states.append(row)

                    assert int(env.frame)==frame_before

                    assert np.array_equal(
                        xy(env.robot),robot_before
                    )

                    assert abs(
                        float(env.robot.z)-1.2
                    )<ATOL

                hidden = clone(real[3])

                obs,rew,d,infos = eval_envs.step(
                    clone(real[1])
                )

                done = bool(
                    np.asarray(d).reshape(-1)[0]
                )

                mask = torch.ones_like(mask)

            outcome = type(
                infos[0]["info"]
            ).__name__

            episode_rows = states[episode_start:]

            counts = {}

            for t in THRESHOLDS:

                counts[str(t)] = dict(
                    Counter(
                        r["classification"][str(t)]
                        for r in episode_rows
                    )
                )

            ep_row = {
                "scenario":scenario,
                "steps":episode_steps,
                "evaluated_states":episode_states,
                "outcome":outcome,
                "risk_counts":counts
            }

            episodes.append(ep_row)

            print(
                "HB06a",
                f"{ep+1}/{n_episodes}",
                "scenario",scenario,
                "outcome",outcome,
                "states",episode_states,
                "risk",counts["0.05"],
                "elapsed",
                round(time.time()-start,1)
            )




            (ROOT/"episodes.json").write_text(
                json.dumps(episodes,indent=2)
            )

            (ROOT/"states.json").write_text(
                json.dumps(states,indent=2)
            )

        assert len(episodes)==48

        ids = [
            r["scenario"]
            for r in episodes
        ]

        assert len(set(ids))==48

        assert set(ids)==set(
            env.dataloader.scenario_num_list
        )

        assert states

        identical(
            weights_before,
            policy.state_dict()
        )

        assert sha256(CHECKPOINT)==EXPECTED_SHA

        grouped = {}

        for t in THRESHOLDS:

            k = str(t)

            grouped[k] = {}

            for label in ["A","B","C","D"]:

                subset = [
                    r for r in states
                    if r["classification"][k]==label
                ]

                grouped[k][label] = {
                    "states":len(subset),
                    "scenarios":sorted(set(
                        r["scenario"]
                        for r in subset
                    ))
                }

        summary = {
            "validation_episodes":len(episodes),
            "real_steps":total_steps,
            "evaluated_states":len(states),
            "coverage_fraction":
                len(states)/total_steps,
            "total_counterfactual_branches":
                total_branches,
            "outcomes":dict(Counter(
                r["outcome"]
                for r in episodes
            )),
            "risk_classification":grouped,
            "max_clearance_spread":max(
                r["clearance_spread"]
                for r in states
            ),
            "max_cv_minus_ecmh_worst":max(
                r["cv_minus_ecmh_worst"]
                for r in states
            ),
            "elapsed_seconds":
                time.time()-start,
            "policy_integrity":"PASS",
            "checkpoint_sha256":EXPECTED_SHA,
            "ppo_training_steps":0,
            "actual_vertical_movement":False,
            "test_split_used":False
        }

        (ROOT/"summary.json").write_text(
            json.dumps(summary,indent=2)
        )

        print("\n===== HB06a SUMMARY =====")

        print(json.dumps(summary,indent=2))

    finally:

        eval_envs.close()

    print("HB06a: PASS")




STRATEGY_SET = {
    "nominal":       (1.0, 0.0, 0.0),
    "slow":          (0.5, 0.0, 0.0),
    "wait":          (0.0, 0.0, 0.0),
    "turn_left":     (0.5, 0.5, 0.0),
    "turn_right":    (0.5,-0.5, 0.0),
    "ascend":        (1.0, 0.0, 1.0),
    "slow_ascend":   (0.5, 0.0, 1.0),
    "hover_ascend":  (0.0, 0.0, 1.0),
    "descend":       (1.0, 0.0,-1.0)
}

SAFETY_THRESHOLDS = [0.0, 0.05, 0.25]


def strategy_rollout(
    policy, env, template, people,
    predictions, initial_result,
    strategy
):

    scale, turn, vz = STRATEGY_SET[strategy]

    robot = copy.copy(env.robot)

    robot.generated_traj_UptoNow = (
        env.robot.generated_traj_UptoNow.clone()
    )

    hidden = clone(initial_result[3])
    action = clone(initial_result[1])

    trajectory = [
        [*xy(robot),float(robot.z)]
    ]

    previous_people = {
        i:p.copy()
        for i,p in people.items()
    }

    rh = float(env.peds.radius)
    rr = float(robot.radius)

    clearances = []
    actions = []

    for k in range(HORIZON):

        before = [
            *xy(robot),float(robot.z)
        ]

        a = action[0].cpu().numpy().copy()

        a[0] *= scale

        if scale == 0.0:
            a[0] = 0.0
            a[1] = 0.0
        else:
            a[1] += turn

        a[2] = vz

        assert np.isfinite(a).all()

        robot.z,robot.vz = advance_z(
            float(robot.z),
            vz,
            DT,
            locked=False
        )

        raw_before_clip = a.copy()

        clipped = robot.policy.clip_action(
            a[:2].copy(),robot.v_pref
        )

        assert np.array_equal(
            a,raw_before_clip
        ), "RAW ACTION MUTATED"


        robot.step(clipped)

        robot.dataset_curr_timestep = (
            float(robot.dataset_curr_timestep)+DT
        )

        after = [
            *xy(robot),float(robot.z)
        ]

        current_people = {
            i:predictions[i][k]
            for i in people
        }

        c = min(
            float(swept_clearance(
                before,
                after,
                previous_people[i],
                p,rh,rr
            ))
            for i,p in current_people.items()
        )

        assert np.isfinite(c)

        clearances.append(c)
        trajectory.append(after)
        actions.append(a.tolist())

        projected = project_people(
            xy(robot),
            current_people,
            float(robot.z),
            rh,rr
        )

        branch_obs = synthetic_observation(
            env,robot,projected,template
        )

        result = query(
            policy,
            branch_obs,
            hidden,
            torch.ones(
                1,1,
                device=action.device
            )
        )

        action = result[1]
        hidden = result[3]
        previous_people = current_people

    tr = np.asarray(trajectory)

    goal = np.array([
        float(robot.gx),
        float(robot.gy)
    ])

    progress = (
        np.linalg.norm(tr[0,:2]-goal)
        -np.linalg.norm(tr[-1,:2]-goal)
    )

    return {
        "strategy":strategy,
        "trajectory":trajectory,
        "actions":actions,
        "min_clearance":float(min(clearances)),
        "step_clearances":clearances,
        "progress":float(progress),
        "vertical_distance":float(
            np.abs(np.diff(tr[:,2])).sum()
        )
    }


def evaluate_alternatives(
    policy,env,obs,people,
    futures,initial
):

    grouped = {}

    for strategy in STRATEGY_SET:

        branches = []

        for name,w,pred in futures:

            b = strategy_rollout(
                policy,env,obs,people,
                pred,initial,strategy
            )

            if strategy == "nominal":

                ref = rollout_3d(
                    policy,env,obs,people,
                    pred,initial,0.0
                )

                assert np.allclose(
                    b["trajectory"],
                    ref["trajectory"],
                    atol=ATOL,rtol=0
                )

                assert np.isclose(
                    b["min_clearance"],
                    ref["min_clearance"],
                    atol=ATOL,rtol=0
                )

            b["hypothesis"] = name
            b["weight"] = w

            branches.append(b)

        for b in branches:

            assert np.allclose(
                b["actions"][0],
                branches[0]["actions"][0],
                atol=ATOL,rtol=0
            )





        grouped[strategy] = {
            "cv_clearance":
                branches[0]["min_clearance"],
            "ecmh_worst_clearance":min(
                b["min_clearance"]
                for b in branches[1:]
            ),
            "robust_clearance":min(
                b["min_clearance"]
                for b in branches
            ),
            "mean_progress":float(np.mean([
                b["progress"]
                for b in branches[1:]
            ])),
            "worst_progress":min(
                b["progress"]
                for b in branches
            ),
            "branches":branches
        }

    decisions = {}

    for threshold in SAFETY_THRESHOLDS:

        safe_horizontal = [
            name for name,v in grouped.items()
            if STRATEGY_SET[name][2]==0
            and v["robust_clearance"]>=threshold
        ]

        safe_vertical = [
            name for name,v in grouped.items()
            if STRATEGY_SET[name][2]!=0
            and v["robust_clearance"]>=threshold
        ]

        if "nominal" in safe_horizontal:
            category = "nominal_sufficient"

        elif safe_horizontal:
            category = "horizontal_alternative"

        elif safe_vertical:
            category = "vertical_candidate"

        else:
            category = "no_safe_candidate"

        decisions[str(threshold)] = {
            "category":category,
            "safe_horizontal":safe_horizontal,
            "safe_vertical":safe_vertical
        }

    return grouped,decisions



def scheduled_rollout(
    policy, env, template, people,
    predictions, initial_result,
    strategy, vz_schedule
):

    scale, turn, vz = STRATEGY_SET[strategy]

    robot = copy.copy(env.robot)

    robot.generated_traj_UptoNow = (
        env.robot.generated_traj_UptoNow.clone()
    )

    hidden = clone(initial_result[3])
    action = clone(initial_result[1])

    trajectory = [
        [*xy(robot),float(robot.z)]
    ]

    previous_people = {
        i:p.copy()
        for i,p in people.items()
    }

    rh = float(env.peds.radius)
    rr = float(robot.radius)

    clearances = []
    actions = []

    for k in range(len(vz_schedule)):
        vz = float(vz_schedule[k])

        before = [
            *xy(robot),float(robot.z)
        ]

        a = action[0].cpu().numpy().copy()

        a[0] *= scale

        if scale == 0.0:
            a[0] = 0.0
            a[1] = 0.0
        else:
            a[1] += turn

        a[2] = vz

        assert np.isfinite(a).all()

        robot.z,robot.vz = advance_z(
            float(robot.z),
            vz,
            DT,
            locked=False
        )

        raw_before_clip = a.copy()

        clipped = robot.policy.clip_action(
            a[:2].copy(),robot.v_pref
        )

        assert np.array_equal(
            a,raw_before_clip
        ), "RAW ACTION MUTATED"


        robot.step(clipped)

        robot.dataset_curr_timestep = (
            float(robot.dataset_curr_timestep)+DT
        )

        after = [
            *xy(robot),float(robot.z)
        ]

        current_people = {
            i:predictions[i][k]
            for i in people
        }

        c = min(
            float(swept_clearance(
                before,
                after,
                previous_people[i],
                p,rh,rr
            ))
            for i,p in current_people.items()
        )

        assert np.isfinite(c)

        clearances.append(c)
        trajectory.append(after)
        actions.append(a.tolist())

        projected = project_people(
            xy(robot),
            current_people,
            float(robot.z),
            rh,rr
        )

        branch_obs = synthetic_observation(
            env,robot,projected,template
        )

        result = query(
            policy,
            branch_obs,
            hidden,
            torch.ones(
                1,1,
                device=action.device
            )
        )

        action = result[1]
        hidden = result[3]
        previous_people = current_people

    tr = np.asarray(trajectory)

    goal = np.array([
        float(robot.gx),
        float(robot.gy)
    ])

    progress = (
        np.linalg.norm(tr[0,:2]-goal)
        -np.linalg.norm(tr[-1,:2]-goal)
    )

    return {
        "strategy":strategy,
        "trajectory":trajectory,
        "actions":actions,
        "min_clearance":float(min(clearances)),
        "step_clearances":clearances,
        "progress":float(progress),
        "vertical_distance":float(
            np.abs(np.diff(tr[:,2])).sum()
        )
    }



from hb_cf_ppo.hb06c_decision import (
    select_strategy
)

RECOVERY_STEPS = 9
RECOVERY_MARGIN = 0.05

HORIZONTAL_NAMES = [
    "nominal",
    "slow",
    "wait",
    "turn_left",
    "turn_right"
]

ASCENT_NAMES = [
    "ascend",
    "slow_ascend",
    "hover_ascend"
]


def extend_predictions(pred, mode):

    out = {}

    for pid, path in pred.items():

        path = np.asarray(path,dtype=float)

        assert path.shape == (3,2)

        last = path[-1]

        if mode == "cv_tail":

            delta = path[-1]-path[-2]

        elif mode == "stop_tail":

            delta = np.zeros(2)

        else:

            raise ValueError(mode)

        tail = (
            last[None,:]
            + np.arange(
                1,RECOVERY_STEPS-2
            )[:,None]*delta
        )

        out[pid] = np.concatenate(
            [path,tail],
            axis=0
        )

        assert out[pid].shape == (
            RECOVERY_STEPS,2
        )

        assert np.isfinite(
            out[pid]
        ).all()

        assert np.array_equal(
            out[pid][:3],path
        )

    return out


def maneuver_schedules():

    schedules = []

    for name in HORIZONTAL_NAMES:

        schedules.append({
            "name":name,
            "strategy":name,
            "vertical":False,
            "schedule":[0.0]*RECOVERY_STEPS
        })

    for name in ASCENT_NAMES:

        for hold in range(4):

            schedule = (
                [1.0]*3
                + [0.0]*hold
                + [-1.0]*3
            )

            schedule += [0.0]*(
                RECOVERY_STEPS-len(schedule)
            )

            assert len(schedule)==RECOVERY_STEPS

            schedules.append({
                "name":f"{name}_hold{hold}",
                "strategy":name,
                "vertical":True,
                "schedule":schedule
            })

    return schedules


def recovery_audit(
    policy,env,obs,people,
    futures,initial,alternatives
):

    selected = select_strategy(
        alternatives,
        margin=RECOVERY_MARGIN,
        mode="robust"
    )

    if selected["strategy"] not in ASCENT_NAMES:

        return None

    assert abs(float(env.robot.z)-1.2)<ATOL

    obs_before = clone(obs)

    robot_before = xy(env.robot)

    frame_before = int(env.frame)

    z_before = float(env.robot.z)

    candidates = []

    for candidate in maneuver_schedules():

        branches = []

        for name,w,pred in futures:

            for tail in [
                "cv_tail",
                "stop_tail"
            ]:

                extended = extend_predictions(
                    pred,tail
                )

                b = scheduled_rollout(
                    policy,env,obs,people,
                    extended,initial,
                    candidate["strategy"],
                    candidate["schedule"]
                )

                tr = np.asarray(
                    b["trajectory"]
                )

                assert tr.shape == (10,3)

                assert np.isfinite(tr).all()

                assert np.all(
                    tr[:,2]>=0.5-ATOL
                )

                assert np.all(
                    tr[:,2]<=3.5+ATOL
                )

                assert np.all(
                    np.abs(
                        np.diff(tr[:,2])
                    )<=DT+ATOL
                )

                assert abs(
                    tr[-1,2]-1.2
                )<ATOL

                original = next(
                    x for x in alternatives[
                        candidate["strategy"]
                    ]["branches"]
                    if x["hypothesis"]==name
                )




                assert np.allclose(
                    tr[:4],
                    original["trajectory"],
                    atol=ATOL,
                    rtol=0
                )

                assert np.allclose(
                    b["actions"][:3],
                    original["actions"],
                    atol=ATOL,
                    rtol=0
                )

                assert np.isclose(
                    min(b["step_clearances"][:3]),
                    original["min_clearance"],
                    atol=ATOL,
                    rtol=0
                )

                b.update({
                    "hypothesis":name,
                    "weight":float(w),
                    "tail":tail,
                    "prefix_clearance":float(
                        min(b["step_clearances"][:3])
                    ),
                    "recovery_clearance":float(
                        min(b["step_clearances"][3:])
                    ),
                    "final_z":float(tr[-1,2])
                })

                branches.append(b)

        for b in branches:

            assert np.allclose(
                b["actions"][0],
                branches[0]["actions"][0],
                atol=ATOL,
                rtol=0
            )

        worst = min(
            b["min_clearance"]
            for b in branches
        )

        candidates.append({
            **candidate,
            "branches":branches,
            "worst_clearance":float(worst),
            "worst_prefix_clearance":min(
                b["prefix_clearance"]
                for b in branches
            ),
            "worst_recovery_clearance":min(
                b["recovery_clearance"]
                for b in branches
            ),
            "worst_progress":min(
                b["progress"]
                for b in branches
            ),
            "margin_satisfied":bool(
                worst>=RECOVERY_MARGIN
            )
        })

    identical(obs,obs_before)

    assert int(env.frame)==frame_before

    assert float(env.robot.z)==z_before

    assert np.array_equal(
        xy(env.robot),robot_before
    )

    safe_horizontal = [
        c for c in candidates
        if not c["vertical"]
        and c["margin_satisfied"]
    ]

    safe_vertical = [
        c for c in candidates
        if c["vertical"]
        and c["margin_satisfied"]
    ]

    if safe_horizontal:

        category = "horizontal_sufficient"

        pool = safe_horizontal

    elif safe_vertical:

        category = "complete_vertical_candidate"

        pool = safe_vertical

    else:

        category = "no_complete_safe_candidate"

        pool = []

    if pool:

        best = max(
            pool,
            key=lambda c:(
                c["worst_progress"],
                c["worst_clearance"]
            )
        )

    else:

        best = max(
            candidates,
            key=lambda c:(
                c["worst_clearance"],
                c["worst_progress"]
            )
        )

    return {
        "hb06c_selection":selected,
        "category":category,
        "selected_candidate":best["name"],
        "selected_clearance":
            best["worst_clearance"],
        "selected_progress":
            best["worst_progress"],
        "margin_satisfied":
            best["margin_satisfied"],
        "safe_horizontal":[
            c["name"] for c in safe_horizontal
        ],
        "safe_vertical":[
            c["name"] for c in safe_vertical
        ],
        "candidates":candidates,
        "horizon_seconds":4.5,
        "ecmh_horizon_seconds":1.5,
        "tail_models":[
            "cv_tail","stop_tail"
        ]
    }




from collections import Counter
import time

PILOT_SCENARIOS = {0,9,13,25,39,48}

HB_MARGIN = 0.05
GOAL_ALTITUDE = 1.2


def toward_goal_z(z):

    return float(np.clip(
        (GOAL_ALTITUDE-z)/DT,
        -1.0,1.0
    ))


def altitude_schedule(z, target, steps=3):

    result = []

    for _ in range(steps):

        vz = float(np.clip(
            (target-z)/DT,
            -1.0,1.0
        ))

        result.append(vz)

        z,_ = advance_z(
            z,vz,DT,locked=False
        )

    return result


def build_futures(model,people,history):

    nominal = nominal_predictions(
        people,history
    )

    futures = [
        ("cv",1.0,nominal)
    ]

    eligible = [
        i for i in people
        if len(history[i])==3
    ]

    if not eligible:
        return futures,None

    return futures,eligible


def evaluate_candidate(
    policy,env,obs,people,futures,
    initial,strategy,schedule,name
):

    branches = []

    for hypothesis,w,pred in futures:

        if len(schedule)>3:

            prediction_sets = [
                extend_predictions(
                    pred,"cv_tail"
                ),
                extend_predictions(
                    pred,"stop_tail"
                )
            ]

        else:

            prediction_sets = [pred]

        for prediction in prediction_sets:

            b = scheduled_rollout(
                policy,env,obs,people,
                prediction,initial,
                strategy,schedule
            )

            branches.append(b)

    first = np.asarray(
        branches[0]["actions"][0]
    )

    for b in branches:

        assert np.allclose(
            b["actions"][0],
            first,
            atol=ATOL,rtol=0
        )

    return {
        "name":name,
        "strategy":strategy,
        "action":first.tolist(),
        "schedule":schedule,
        "clearance":min(
            b["min_clearance"]
            for b in branches
        ),
        "progress":min(
            b["progress"]
            for b in branches
        ),
        "branches":len(branches),
        "final_z":float(
            branches[0]["trajectory"][-1][2]
        )
    }


def choose_closed_loop(
    policy,env,obs,people,futures,
    initial
):

    z = float(env.robot.z)

    candidates = []

    def add(strategy,schedule,name):

        c = evaluate_candidate(
            policy,env,obs,people,
            futures,initial,
            strategy,schedule,name
        )

        candidates.append(c)

        return c

    def safe(c):
        return c["clearance"]>=HB_MARGIN

    def rank(c):
        return (
            c["progress"],
            c["clearance"]
        )

    def finish(c,category):

        return {
            **c,
            "category":category,
            "margin_satisfied":safe(c),
            "evaluated_candidates":
                len(candidates),
            "evaluated_branches":sum(
                x["branches"]
                for x in candidates
            )
        }




    at_goal_z = abs(
        z-GOAL_ALTITUDE
    )<ATOL

    if at_goal_z:

        nominal = add(
            "nominal",[0.0]*3,
            "nominal"
        )

        if safe(nominal):

            return finish(
                nominal,
                "nominal_sufficient"
            )

        horizontal = []

        for name in [
            "slow","wait",
            "turn_left","turn_right"
        ]:

            horizontal.append(
                add(name,[0.0]*3,name)
            )

        feasible = [
            c for c in horizontal
            if safe(c)
        ]

        if feasible:

            return finish(
                max(feasible,key=rank),
                "horizontal_alternative"
            )




        vertical = []

        for c in maneuver_schedules():

            if not c["vertical"]:
                continue

            vertical.append(
                add(
                    c["strategy"],
                    c["schedule"],
                    c["name"]
                )
            )

        feasible = [
            c for c in vertical
            if safe(c)
        ]

        if feasible:

            return finish(
                max(feasible,key=rank),
                "vertical_candidate"
            )

    else:




        recovery = altitude_schedule(
            z,GOAL_ALTITUDE,steps=3
        )

        returning = []

        for strategy in [
            "nominal","slow","wait",
            "turn_left","turn_right"
        ]:

            returning.append(
                add(
                    strategy,recovery,
                    strategy+"_return"
                )
            )

        feasible = [
            c for c in returning
            if safe(c)
        ]

        if feasible:

            return finish(
                max(feasible,key=rank),
                "return_to_goal_altitude"
            )




        holding = []

        for strategy in [
            "nominal","slow","wait",
            "turn_left","turn_right"
        ]:

            holding.append(
                add(
                    strategy,[0.0]*3,
                    strategy+"_hold"
                )
            )

        feasible = [
            c for c in holding
            if safe(c)
        ]

        if feasible:

            return finish(
                max(feasible,key=rank),
                "hold_altitude"
            )



        for target in [
            min(3.5,z+1.5),
            max(0.5,z-1.5)
        ]:

            schedule = altitude_schedule(
                z,target,steps=3
            )

            for strategy in [
                "nominal","slow","wait"
            ]:

                add(
                    strategy,schedule,
                    strategy+"_z"+str(target)
                )

        feasible = [
            c for c in candidates
            if safe(c)
        ]

        if feasible:

            return finish(
                max(feasible,key=rank),
                "altitude_adjustment"
            )




    best = max(
        candidates,
        key=lambda c:(
            c["clearance"],
            c["progress"],
            -abs(c["action"][2])
        )
    )

    return finish(
        best,
        "no_safe_candidate"
    )


def hb07a_evaluate(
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

    assert sha256(CHECKPOINT)==EXPECTED_SHA

    weights_before = clone(
        policy.state_dict()
    )

    env = base_env(eval_envs)

    assert env.phase=="val"
    assert env.dataloader.phase=="val"
    assert abs(float(env.time_step)-DT)<ATOL

    model = ECMH(ECMH_BANK)

    rows = []
    episodes = []

    start = time.time()

    try:

        for ep in range(
            env.dataloader.num_scenarios
        ):

            env.episode_k = ep

            obs = eval_envs.reset()

            scenario = int(env.scenario_num)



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

            history = {}

            step = 0
            done = False

            episode_rows = []

            z_values = [
                float(env.robot.z)
            ]

            while not done:

                step += 1

                t0 = time.perf_counter()

                z_before = float(env.robot.z)

                robot_before = xy(env.robot)

                frame_before = int(env.frame)

                people = observed_people(env)

                update_history(
                    history,people,frame_before
                )




                if abs(
                    z_before-GOAL_ALTITUDE
                )<ATOL:

                    policy_obs = clone(obs)

                else:

                    projected = project_people(
                        robot_before,
                        people,
                        z_before,
                        float(env.peds.radius),
                        float(env.robot.radius)
                    )

                    policy_obs = (
                        synthetic_observation(
                            env,
                            copy.copy(env.robot),
                            projected,
                            obs
                        )
                    )

                initial = query(
                    policy,policy_obs,
                    hidden,mask
                )

                obs_before = clone(obs)
                hidden_before = clone(hidden)

                focus = None

                if people:

                    futures,eligible = build_futures(
                        model,people,history
                    )

                    if eligible:

                        focus = min(
                            eligible,
                            key=lambda i:np.linalg.norm(
                                people[i]-robot_before
                            )
                        )

                        past = np.asarray([
                            p for _,p
                            in history[focus]
                        ])

                        hypotheses,weights = (
                            model.predict(past)
                        )

                        nominal = futures[0][2]

                        for j,h in enumerate(
                            hypotheses
                        ):

                            pred = {
                                i:p.copy()
                                for i,p
                                in nominal.items()
                            }

                            pred[focus] = h.copy()

                            futures.append((
                                str(j),
                                float(weights[j]),
                                pred
                            ))

                    decision = choose_closed_loop(
                        policy,env,obs,
                        people,futures,initial
                    )

                else:




                    a = (
                        initial[1][0]
                        .cpu().numpy().copy()
                    )

                    a[2] = toward_goal_z(
                        z_before
                    )

                    decision = {
                        "name":"no_visible_people",
                        "strategy":"nominal",
                        "action":a.tolist(),
                        "category":
                            "no_visible_people",
                        "clearance":None,
                        "margin_satisfied":None,
                        "evaluated_candidates":0,
                        "evaluated_branches":0
                    }

                identical(obs,obs_before)
                identical(hidden,hidden_before)

                assert int(env.frame)==frame_before

                assert float(
                    env.robot.z
                )==z_before

                assert np.array_equal(
                    xy(env.robot),
                    robot_before
                )

                chosen = torch.as_tensor(
                    decision["action"],
                    dtype=initial[1].dtype,
                    device=device
                ).reshape_as(initial[1])

                assert torch.isfinite(chosen).all()

                if decision["category"] in [
                    "nominal_sufficient",
                    "no_visible_people"
                ]:

                    assert torch.equal(
                        chosen[:,:2],
                        initial[1][:,:2]
                    ), (
                        "NOMINAL ACTION CORRUPTION",
                        scenario,
                        step,
                        chosen.tolist(),
                        initial[1].tolist()
                    )



                assert abs(
                    float(chosen[0,2])
                )<=1.0+ATOL





                hidden = clone(initial[3])

                compute_ms = (
                    time.perf_counter()-t0
                )*1000

                obs,rew,d,infos = (
                    eval_envs.step(chosen)
                )

                info = infos[0]

                done = bool(
                    np.asarray(d).reshape(-1)[0]
                )

                z_after = float(
                    info["uav_z"]
                )

                expected_z,_ = advance_z(
                    z_before,
                    float(chosen[0,2]),
                    DT,
                    locked=False
                )

                assert abs(
                    z_after-expected_z
                )<ATOL

                assert (
                    0.5-ATOL
                    <=z_after
                    <=3.5+ATOL
                )

                z_values.append(z_after)

                row = {
                    "scenario":scenario,
                    "step":step,
                    "frame":frame_before,
                    "visible_people":len(people),
                    "ecmh_available":
                        focus is not None,
                    "decision":decision,
                    "z_before":z_before,
                    "z_after":z_after,
                    "compute_ms":compute_ms,
                    "actual_info":
                        type(info["info"]).__name__,
                    "nominal_action":
                        initial[1][0].cpu().tolist(),
                    "applied_action":
                        chosen[0].cpu().tolist()
                }

                rows.append(row)
                episode_rows.append(row)

                if decision["category"] not in [
                    "nominal_sufficient",
                    "no_visible_people"
                ]:

                    print(
                        "HB07a intervention",
                        scenario,step,
                        decision["name"],
                        "z",round(z_after,3),
                        "clearance",
                        decision["clearance"]
                    )

                mask = torch.ones_like(mask)

            outcome = type(
                info["info"]
            ).__name__

            summary = {
                "scenario":scenario,
                "outcome":outcome,
                "steps":step,
                "duration":step*DT,
                "path_3d":float(
                    info["p09_path_3d"]
                ),
                "path_xy":float(
                    info["p09_path_xy"]
                ),
                "final_z":z_values[-1],
                "max_z":max(z_values),
                "min_z":min(z_values),
                "vertical_distance":float(
                    np.abs(
                        np.diff(z_values)
                    ).sum()
                ),
                "vertical_steps":sum(
                    abs(
                        r["z_after"]-r["z_before"]
                    )>ATOL
                    for r in episode_rows
                ),
                "decision_counts":dict(Counter(
                    r["decision"]["category"]
                    for r in episode_rows
                )),
                "mean_compute_ms":float(
                    np.mean([
                        r["compute_ms"]
                        for r in episode_rows
                    ])
                ),
                "p95_compute_ms":float(
                    np.quantile([
                        r["compute_ms"]
                        for r in episode_rows
                    ],.95)
                )
            }

            episodes.append(summary)

            print(
                "HB07a episode:",
                json.dumps(summary)
            )

            (ROOT/"episodes.json").write_text(
                json.dumps(episodes,indent=2)
            )

            (ROOT/"steps.json").write_text(
                json.dumps(rows,indent=2)
            )

        assert len(episodes)==48

        assert len({
            e["scenario"]
            for e in episodes
        })==48

        assert {
            e["scenario"]
            for e in episodes
        }==set(
            env.dataloader.scenario_num_list
        )

        identical(
            weights_before,
            policy.state_dict()
        )

        assert sha256(CHECKPOINT)==EXPECTED_SHA

        summary = {
            "episodes":len(episodes),
            "outcomes":dict(Counter(
                e["outcome"]
                for e in episodes
            )),
            "total_steps":len(rows),
            "vertical_steps":sum(
                e["vertical_steps"]
                for e in episodes
            ),
            "decisions":dict(Counter(
                r["decision"]["category"]
                for r in rows
            )),
            "elapsed_seconds":time.time()-start,
            "checkpoint_sha256":EXPECTED_SHA,
            "policy_integrity":"PASS",
            "ppo_training_steps":0,
            "test_split_used":False,
            "episodes_detail":episodes
        }

        (ROOT/"summary.json").write_text(
            json.dumps(summary,indent=2)
        )

        print("\n===== HB07a SUMMARY =====")

        print(json.dumps(summary,indent=2))

    finally:

        eval_envs.close()

    print("HB07b: PASS")




evaluator.evaluate = hb07a_evaluate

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

