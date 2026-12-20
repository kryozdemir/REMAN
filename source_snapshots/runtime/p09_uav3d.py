import os
import inspect
import textwrap
import numpy as np
import torch
import torch.nn as nn
import gym

from ped_sim.envs.ped_sim_no_pred import PedSim
from rl.networks.selfAttn_srnn_temp_node import (
    selfAttn_merge_SRNN
)

Z_START = 1.2
Z_GOAL = 1.2
Z_MIN = 0.5
Z_MAX = 3.5
VZ_MAX = 1.0
HUMAN_HEIGHT = 1.8
GOAL_Z_TOL = 0.3

LOCK_Z = os.environ.get(
    "P09_LOCK_Z", "1"
) == "1"


def vertical_gap(z, radius):
    low = radius
    high = HUMAN_HEIGHT - radius

    return max(low-z, z-high, 0.0)


def clearance(dx, dy, z, human_r, drone_r):
    gap = vertical_gap(z, human_r)

    return (
        (dx**2 + dy**2 + gap**2)**0.5
        - human_r - drone_r
    )


def advance_z(z, command, dt, locked=False):
    if locked:
        return Z_START, 0.0

    command = float(
        np.clip(command, -VZ_MAX, VZ_MAX)
    )

    new_z = float(
        np.clip(z + command*dt, Z_MIN, Z_MAX)
    )

    return new_z, (new_z-z)/dt



original_reset = PedSim.reset
original_step = PedSim.step
original_set_robot = PedSim.set_robot
original_generate_ob = PedSim.generate_ob

original_network_init = (
    selfAttn_merge_SRNN.__init__
)


def set_robot_3d(self, robot):
    original_set_robot(self, robot)

    self.robot.z = Z_START
    self.robot.gz = Z_GOAL
    self.robot.vz = 0.0

    self.observation_space.spaces[
        "robot_node"
    ] = gym.spaces.Box(
        low=-np.inf,
        high=np.inf,
        shape=(1, 10),
        dtype=np.float32
    )

    self.action_space = gym.spaces.Box(
        low=-np.inf,
        high=np.inf,
        shape=(3,),
        dtype=np.float32
    )


def reset_3d(self, *args, **kwargs):
    self.robot.z = Z_START
    self.robot.gz = Z_GOAL
    self.robot.vz = 0.0

    return original_reset(
        self, *args, **kwargs
    )


def generate_ob_3d(self, *args, **kwargs):
    obs = original_generate_ob(
        self, *args, **kwargs
    )

    original_node = np.asarray(
        obs["robot_node"],
        dtype=np.float32
    ).reshape(-1)

    extra = np.array([
        self.robot.z / Z_MAX,
        (self.robot.gz-self.robot.z)/Z_MAX,
        self.robot.vz/VZ_MAX
    ], dtype=np.float32)

    obs["robot_node"] = np.concatenate(
        [original_node, extra]
    ).reshape(1, 10)

    return obs


def step_3d(self, action):
    action = np.asarray(
        action
    ).reshape(-1)

    assert action.size == 3
    assert np.isfinite(action).all()

    self.robot.z, self.robot.vz = advance_z(
        self.robot.z,
        action[2],
        self.time_step,
        LOCK_Z
    )

    obs, reward, done, info = original_step(
        self, action[:2].copy()
    )

    info["uav_z"] = self.robot.z
    info["uav_vz"] = self.robot.vz
    info["vertical_locked"] = LOCK_Z

    return obs, reward, done, info


def network_init_3d(
    self, obs_space_dict, args, infer=False
):
    original_network_init(
        self, obs_space_dict, args, infer
    )

    old = self.robot_linear[0]

    assert old.in_features == 9

    new = nn.Linear(
        12, old.out_features
    )

    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :9].copy_(old.weight)
        new.bias.copy_(old.bias)

    self.robot_linear[0] = new


def install():



    original = PedSim.calc_reward

    source = textwrap.dedent(
        inspect.getsource(original)
    )

    old = (
        "closest_dist = (dx ** 2 + dy ** 2)"
        " ** (1 / 2) - self.peds.radius"
        " - self.robot.radius"
    )

    new = (
        "closest_dist = clearance("
        "dx, dy, self.robot.z, "
        "self.peds.radius, self.robot.radius)"
    )

    assert source.count(old) == 1
    source = source.replace(old, new)

    old = "        elif reaching_goal:"


    old = "    elif reaching_goal:"

    new = (
        "    elif reaching_goal and "
        "abs(self.robot.z - self.robot.gz)"
        " <= GOAL_Z_TOL:"
    )

    assert source.count(old) == 1
    source = source.replace(old, new)

    scope = dict(original.__globals__)

    scope.update({
        "clearance": clearance,
        "GOAL_Z_TOL": GOAL_Z_TOL
    })

    exec(
        compile(
            source,
            "<P09_3D_reward>",
            "exec"
        ),
        scope
    )

    PedSim.calc_reward = scope["calc_reward"]
    PedSim.set_robot = set_robot_3d
    PedSim.reset = reset_3d
    PedSim.generate_ob = generate_ob_3d
    PedSim.step = step_3d

    selfAttn_merge_SRNN.__init__ = (
        network_init_3d
    )

    print("3D ENVIRONMENT EXTENSION: INSTALLED")
    print("Vertical movement locked:", LOCK_Z)


def physics_tests():

    for rho in [0, 0.5, 0.75, 1, 2, 5]:
        expected = rho - 0.35 - 0.4

        result = clearance(
            rho, 0, 1.2, 0.35, 0.4
        )

        assert abs(
            result-expected
        ) < 1e-10


    assert clearance(
        0, 0, 1.2, 0.35, 0.4
    ) < 0


    assert clearance(
        0, 0, 2.5, 0.35, 0.4
    ) > 0


    z, vz = advance_z(1.2, 0, 0.5)
    assert z == 1.2 and vz == 0.0


    z, vz = advance_z(1.2, 1, 0.5)
    assert np.isclose(z, 1.7)
    assert np.isclose(vz, 1.0)

    z, vz = advance_z(1.2, -1, 0.5)
    assert np.isclose(z, 0.7)


    z, vz = advance_z(3.4, 1, 0.5)
    assert z == Z_MAX

    z, vz = advance_z(0.6, -1, 0.5)
    assert z == Z_MIN


    z, vz = advance_z(
        1.2, 1, 0.5, locked=True
    )

    assert z == Z_START and vz == 0.0

    print("FIXED ALTITUDE GEOMETRY: PASS")
    print("VERTICAL KINEMATICS: PASS")
    print("ALTITUDE BOUNDS: PASS")
    print("3D COLLISION GEOMETRY: PASS")


if __name__ == "__main__":
    physics_tests()
    install()
