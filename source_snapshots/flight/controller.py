import os
import sys
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

OUT = Path(os.environ["HB04_OUT"])
ROOT = Path.cwd()

FINAL = (
    ROOT / "hb_cf_ppo/ecmh_v2/"
    "e10_5_full_20261216_005344"
)

RUNNER = FINAL / "runner"

FROZEN = (
    ROOT / "hb_cf_ppo/hb07/"
    "freeze_v1/hb_cf_ppo_v1.py"
)

def sha(p):
    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()

expected = {
    "goal_patch.py":
        "b15f5937bb164a75be700536d307586ff637978e8facafbf678de5ffe46a32b6",
    "worker.py":
        "471692b6ab398570b6726a9ad3e6e7936c0ecb0c2aa539fc4a2851bfeb87c6d2",
    "frozen_runner.py":
        "f83d780ddaaecb5aee06d12969ae95fb298fec28246f6bb485f22cc5ddc2f057",
    "pilot.py":
        "d05ce9a17c814453152412aaa4f0207d67b67575cbd2deb2088e801e47d04828"
}

for name, digest in expected.items():
    assert sha(RUNNER / name) == digest, name
    print("INTEGRITY PASS:", name)

assert sha(FROZEN) == (
    "41b0424f4006e149135af0f90594eaaf2"
    "ca775375270f288a19e58be878ab909"
)

plan = json.loads(
    (FINAL / "plan.json").read_text()
)

for rel, digest in plan["source_sha256"].items():
    assert sha(ROOT / rel) == digest, rel

print("E10.5 SOURCE INTEGRITY PASS")

sys.path.insert(0, str(RUNNER))

from frozen_runner import build
from hb_cf_ppo.ecmh_e05b import AU
from hb_cf_ppo.ecmh_e05c import progressive




source = build(FROZEN.read_text())

lo = source.index("def scheduled_rollout(")
hi = source.index("\nfrom hb_cf_ppo.hb06c_decision", lo)

section = source[lo:hi]

old = '        projected = project_people(\n            xy(robot),\n            current_people,\n            float(robot.z),\n            rh,rr\n        )'
new = '        if k == len(vz_schedule)-1:\n            break\n\n        projected = project_people(\n            xy(robot),\n            current_people,\n            float(robot.z),\n            rh,rr\n        )'

assert section.count(old) == 1

source = (
    source[:lo]
    + section.replace(old,new,1)
    + source[hi:]
)



marker = "# Replace evaluation entry point in memory."

assert source.count(marker) == 1

source = source.split(marker)[0]

namespace = {
    "__name__": "rd_ecmh_frozen",
    "__file__": str(FROZEN),
    "AU": AU,
    "progressive": progressive
}

exec(
    compile(source, str(FROZEN), "exec"),
    namespace
)

method = os.environ["E14_METHOD"]
assert method in ("cv_goal", "ca_goal", "risk_goal")
assert os.environ["E10_MODE"] == ("ecmh_goal" if method=="risk_goal" else method)
patch = RUNNER / "goal_patch.py" if method=="risk_goal" else Path(__file__).parent / (method+"_patch.py")
assert sha(patch) == {
    "cv_goal":"2617adbc50f116eedc89d81ed60a1dcc03c4b8ac5499b4d39de83b0cd3089fd3",
    "ca_goal":"e75bce955de93644508cabe3966dc571271dc8d0559c564aaf69361126953a59",
    "risk_goal":expected["goal_patch.py"]
}[method]
print("E14 METHOD SOURCE PASS",method,sha(patch),flush=True)

exec(
    compile(patch.read_text(), str(patch), "exec"),
    namespace
)

import copy
import time
import inspect

import rl.evaluation_p09_validation as evaluator

N = namespace




original_query = N["query"]

cache = {}

cache_stats = {
    "hits": 0,
    "misses": 0
}

def exact_key(x):

    if torch.is_tensor(x):

        a = x.detach().cpu().contiguous().numpy()

        return (
            "tensor",
            str(a.dtype),
            tuple(a.shape),
            a.tobytes()
        )

    if isinstance(x, dict):

        return (
            "dict",
            tuple(
                (k, exact_key(v))
                for k,v in sorted(x.items())
            )
        )

    if isinstance(x, (tuple,list)):

        return (
            type(x).__name__,
            tuple(exact_key(v) for v in x)
        )

    return x


def cached_query(policy, obs, hidden, mask):

    key = (
        exact_key(obs),
        exact_key(hidden),
        exact_key(mask)
    )

    if key in cache:

        cache_stats["hits"] += 1

        return N["clone"](cache[key])

    cache_stats["misses"] += 1

    result = original_query(
        policy, obs, hidden, mask
    )

    cache[key] = N["clone"](result)

    return result

N["query"] = cached_query



def assign_scalar(obj, key, value):
    old = getattr(obj, key)

    if torch.is_tensor(old):
        new = torch.full_like(old, float(value))
    elif isinstance(old, np.ndarray):
        new = np.full_like(old, float(value))
    elif isinstance(old, np.generic):
        new = type(old)(value)
    else:
        new = float(value)

    setattr(obj, key, new)


def controller_test(
    actor_critic, eval_envs, num_processes,
    device, logging, config, args,
    visualize=False
):
    policy = actor_critic

    assert not policy.training
    assert not any(
        p.requires_grad for p in policy.parameters()
    )

    checkpoint = Path(os.environ["P09_CHECKPOINT"])
    assert sha(checkpoint) == N["EXPECTED_SHA"]

    before_weights = N["clone"](policy.state_dict())

    try:



        template = eval_envs.reset()

        original = N["base_env"](eval_envs)

        assert original.phase == "val"
        assert abs(float(original.time_step)-0.5) < 1e-6
        assert not original.config.args.consider_veh

        env = copy.copy(original)
        env.robot = copy.copy(original.robot)



        original_v_pref = float(env.robot.v_pref)
        assign_scalar(env.robot, "v_pref", 1.0)
        assert abs(float(env.robot.v_pref)-1.0) < 1e-6
        print("E14c preferred speed:", original_v_pref, "->", float(env.robot.v_pref), flush=True)


        env.robot.generated_traj_UptoNow = (
            original.robot.generated_traj_UptoNow.clone()
        )

        env.scen_max_human_num = 5

        assert env.config.sim.max_human_num >= 5
        assert env.robot.kinematics == "unicycle"

        assert abs(float(env.robot.radius)-0.40) < 1e-6
        assert abs(float(env.peds.radius)-0.35) < 1e-6

        values = {
            "px": 0.0,
            "py": 0.0,
            "gx": 6.0,
            "gy": 0.0,
            "vx": 0.0,
            "vy": 0.0,
            "theta": 0.0,
            "z": 1.2,
            "gz": 1.2,
            "vz": 0.0
        }

        for key, value in values.items():
            assign_scalar(env.robot, key, value)

        model = AU(N["ECMH_BANK"])

        print("PPO CHECKPOINT PASS")
        print("ECMH BANK WINDOWS:", len(model.x))
        print("ECMH BANK PEOPLE:", len(set(model.ids)))
        print("Robot preferred speed:",
              float(env.robot.v_pref))
        print("Sensor range:",
              float(env.robot.sensor_range))
        print("Robot FOV:", float(env.robot_fov))
        print("Observation shapes:",
              {k: list(v.shape)
               for k, v in template.items()})

        hidden = {
            "human_node_rnn": torch.zeros(
                1, 1,
                policy.base.human_node_rnn_size,
                device=device
            ),
            "human_human_edge_rnn": torch.zeros(
                1, policy.base.human_num+1,
                policy.base.human_human_edge_rnn_size,
                device=device
            )
        }

        mask = torch.zeros(1, 1, device=device)

        history = {}
        rows = []


        names = [f"physical_human_{i:02d}" for i in range(1,6)]
        (OUT/"ready").touch()
        for frame in range(120):
            deadline = time.monotonic()+180
            path = OUT/f"obs_{frame:03d}.json"
            while not path.exists():
                if (OUT/"stop").exists(): break
                if time.monotonic()>deadline: raise TimeoutError("observation")
                time.sleep(.02)
            if (OUT/"stop").exists(): break
            packet = json.loads(path.read_text())
            assert packet["heading_valid"] and packet["frame"] == frame
            assert sorted(packet["humans"]) == names

            cache.clear()
            cache_stats["hits"] = 0
            cache_stats["misses"] = 0

            started = time.perf_counter()

            px, py, measured_z = (
                packet["ego_position_enu"]
            )

            vx, vy, vz = (
                packet["ego_velocity_enu"]
            )

            values = {
                "px": px,
                "py": py,
                "vx": vx,
                "vy": vy,
                "theta": packet["ego_heading_enu"],
                "z": measured_z,
                "vz": vz,
                "gx": packet["goal"][0],
                "gy": packet["goal"][1],
                "gz": 1.2
            }

            for key, value in values.items():
                assign_scalar(env.robot, key, value)

            assign_scalar(env.robot, "v", float(np.hypot(vx, vy)))

            all_people = {
                i: np.asarray(
                    packet["humans"][name][:2],
                    dtype=np.float32
                )
                for i,name in enumerate(names)
            }

            people = {
                i: p.copy()
                for i, p in all_people.items()
                if env.detect_visible(
                    env.robot,
                    torch.tensor(
                        p, dtype=torch.float32
                    ),
                    env.peds.radius
                )
            }

            N["update_history"](
                history, people, frame
            )

            obs = N["synthetic_observation"](
                env,
                copy.copy(env.robot),
                all_people,
                template
            )

            z = float(env.robot.z)

            if abs(z-N["GOAL_ALTITUDE"]) < N["ATOL"]:
                policy_obs = N["clone"](obs)
            else:
                projected = N["project_people"](
                    N["xy"](env.robot),
                    people,
                    z,
                    float(env.peds.radius),
                    float(env.robot.radius)
                )

                policy_obs = N["synthetic_observation"](
                    env,
                    copy.copy(env.robot),
                    projected,
                    obs
                )

            initial = N["query"](
                policy, policy_obs, hidden, mask
            )

            a = initial[1][0].cpu().numpy().copy()
            a[2] = N["toward_goal_z"](z)

            base = dict(
                name="no_visible_people",
                strategy="nominal",
                action=a.tolist(),
                category="no_visible_people",
                clearance=None,
                margin_satisfied=None,
                evaluated_candidates=0,
                evaluated_branches=0
            )

            decision = N["e10_select"](
                policy, env, obs, people,
                history, initial, model, base
            )

            action = np.asarray(
                decision["action"],
                dtype=np.float32
            )

            assert action.shape == (3,)
            assert np.isfinite(action).all()
            assert not decision["e10_future_access"]
            assert decision["e10_mode"] == os.environ["E10_MODE"]

            clipped = env.robot.policy.clip_action(
                action[:2].copy(),
                env.robot.v_pref
            )




            robot = copy.copy(env.robot)

            robot.generated_traj_UptoNow = (
                env.robot.generated_traj_UptoNow.clone()
            )

            robot.z, robot.vz = N["advance_z"](
                float(robot.z),
                float(action[2]),
                0.5,
                locked=False
            )

            robot.step(clipped)
            assert abs(float(clipped.v)) <= 1.000001, "E14c speed limit"
            assert np.linalg.norm(N["xy"](robot)-N["xy"](env.robot)) <= 0.50001, "E14c displacement limit"


            elapsed = (
                time.perf_counter()-started
            )*1000

            row = {
                "frame": frame,
                "source_sim_time": packet["sim_time"],
                "measured_ego_z": measured_z,
                "test_ego_z": measured_z,
                "heading_valid": packet["heading_valid"],
                "time": frame*0.5,
                "visible_people": len(people),
                "raw_action": action.tolist(),
                "clipped_speed": float(clipped.v),
                "preferred_speed_mps": float(env.robot.v_pref),
                "clipped_rotation": float(clipped.r),
                "next_pose": [
                    float(robot.px),
                    float(robot.py),
                    float(robot.z),
                    float(robot.theta)
                ],
                "hypotheses":
                    decision["e10_hypotheses"],
                "decision": decision,
                "compute_ms": elapsed
            }


            row["cache_hits"] = cache_stats["hits"]
            row["cache_misses"] = cache_stats["misses"]

            rows.append(row)
            tmp = OUT/"decision.tmp"
            tmp.write_text(json.dumps(row))
            tmp.replace(OUT/f"decision_{frame:03d}.json")

            print(
                "FRAME", frame,
                "| visible", len(people),
                "| hypotheses",
                decision["e10_hypotheses"],
                "| action",
                np.round(action, 3).tolist(),
                "| next pose",
                np.round(row["next_pose"], 3).tolist(),
                "| ms", round(elapsed, 2),
                flush=True
            )




            hidden = N["clone"](initial[3])
            mask = torch.ones_like(mask)






        N["identical"](
            before_weights, policy.state_dict()
        )

        assert sha(checkpoint) == N["EXPECTED_SHA"]

        assert rows, "No decisions"

        result = {
            "test": "E13.26 lockstep pilot controller",
            "steps": rows,
            "ppo_training_steps": 0,
            "policy_integrity": "PASS",
            "px4_commands_sent": 0
        }

        (OUT / "live_decision_results.json").write_text(
            json.dumps(result, indent=2)
        )




        with (OUT / "robot_interfaces.txt").open("w") as f:
            for fn in [
                type(env.robot).step,
                type(env.robot).planned_traj,
                type(env.robot).get_full_state_list_noV,
                type(env.robot.policy).clip_action
            ]:
                f.write(inspect.getsource(fn))
                f.write("\n\n")

        print("=== E13.26 CONTROLLER COMPLETE ===")
        print("PPO WEIGHTS UNCHANGED")
        print("PX4 COMMANDS SENT: 0")

    finally:
        eval_envs.close()


evaluator.evaluate = controller_test



entry = ROOT / "test_p107_empirical.py"

text = entry.read_text()

for old in [
    "import p107_empirical_integration",
    "p107_empirical_integration.install()"
]:
    assert text.count(old) == 1
    text = text.replace(old, "pass")

sys.argv = [
    str(entry),
    "--test_model",
    "No_pred"
]

exec(
    compile(text, str(entry), "exec"),
    {
        "__name__": "__main__",
        "__file__": str(entry)
    }
)
