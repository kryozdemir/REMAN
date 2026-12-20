import inspect
import textwrap
import numpy as np
import p09_uav3d as base

from ped_sim.envs.ped_sim_no_pred import PedSim


def swept_clearance(r0, r1, p0, p1, hr, rr):
    """
    Exact minimum clearance for linear relative
    motion against a vertical capsule.
    """
    r0 = np.asarray(r0, dtype=float)
    r1 = np.asarray(r1, dtype=float)

    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)

    a = r0.copy()
    b = r1.copy()

    a[:2] -= p0
    b[:2] -= p1

    v = b - a

    low = hr
    high = base.HUMAN_HEIGHT - hr

    cuts = [0.0, 1.0]

    if abs(v[2]) > 1e-12:
        for z in (low, high):
            t = (z-a[2])/v[2]

            if 0 < t < 1:
                cuts.append(float(t))

    cuts = sorted(set(cuts))
    values = []

    for left, right in zip(cuts[:-1], cuts[1:]):

        middle = (left+right)/2
        z = a[2]+middle*v[2]

        q = a.copy()
        u = v.copy()

        if z < low:
            q[2] -= low
        elif z > high:
            q[2] -= high
        else:
            q[2] = 0.0
            u[2] = 0.0

        candidates = [left, right]

        denom = np.dot(u, u)

        if denom > 1e-15:
            t = -np.dot(q, u)/denom
            candidates.append(
                float(np.clip(t, left, right))
            )

        for t in candidates:
            point = q+t*u
            values.append(
                float(np.dot(point, point))
            )

    return np.sqrt(min(values))-hr-rr


def robot_xyz(env):
    return np.array([
        float(env.robot.px),
        float(env.robot.py),
        float(env.robot.z)
    ])


def goal_distance(env):
    goal = np.asarray(
        env.robot.get_goal_position(),
        dtype=float
    ).reshape(-1)

    xyz = robot_xyz(env)

    return float(np.linalg.norm(
        xyz - np.array([
            goal[0],
            goal[1],
            env.robot.gz
        ])
    ))


def snapshot_peds(env):
    result = {}

    for i in range(env.scen_max_human_num):
        if env.peds.curr_mask[-1, i] != 0:
            result[i] = np.array([
                float(env.peds.px[i]),
                float(env.peds.py[i])
            ])

    return result


def current_clearance(env, i):
    r1 = robot_xyz(env)

    p1 = np.array([
        float(env.peds.px[i]),
        float(env.peds.py[i])
    ])

    hr = float(env.peds.radius)
    rr = float(env.robot.radius)

    if (
        hasattr(env, "_p09_previous_peds")
        and i in env._p09_previous_peds
    ):
        c = swept_clearance(
            env._p09_previous_xyz,
            r1,
            env._p09_previous_peds[i],
            p1,
            hr,
            rr
        )
    else:
        c = swept_clearance(
            r1, r1, p1, p1, hr, rr
        )

    return float(c)


def patch_reward():
    original = base.original_step.__globals__[
        "PedSim"
    ].calc_reward




    source_file = inspect.getsourcefile(PedSim)

    from pathlib import Path

    lines = Path(source_file).read_text().splitlines()

    start = next(
        i for i, line in enumerate(lines)
        if line.startswith(
            "    def calc_reward("
        )
    )

    end = next(
        i for i in range(start+1, len(lines))
        if lines[i].startswith("    def ")
    )

    s = textwrap.dedent(
        "\n".join(lines[start:end])
    )

    old = (
        "closest_dist = (dx ** 2 + dy ** 2)"
        " ** (1 / 2) - self.peds.radius"
        " - self.robot.radius"
    )

    assert s.count(old) == 1

    s = s.replace(
        old,
        "closest_dist = current_clearance(self, i)"
    )

    old = "closest_dist = closest_dist.numpy()"

    assert s.count(old) == 1
    s = s.replace(old, "")

    old = "elif reaching_goal:"

    assert s.count(old) == 1

    s = s.replace(
        old,
        "elif reaching_goal and "
        "abs(self.robot.z-self.robot.gz)"
        " <= base.GOAL_Z_TOL:"
    )

    old = """potential_cur = np.linalg.norm(
            np.array([self.robot.px, self.robot.py]) - np.array(self.robot.get_goal_position()))"""




    import re

    pattern = (
        r"potential_cur = np\.linalg\.norm\(\s*"
        r"np\.array\(\[self\.robot\.px, "
        r"self\.robot\.py\]\) - "
        r"np\.array\(self\.robot\.get_goal_position"
        r"\(\)\)\)"
    )

    s, count = re.subn(
        pattern,
        "potential_cur = goal_distance(self)",
        s
    )

    assert count == 1, (
        "Potential replacement failed"
    )



    old = """if ((self.frame) >= self.time_out_f):"""

    assert s.count(old) == 1

    s = s.replace(
        old,
        "if collision:\n"
        "        reward = self.collision_penalty\n"
        "        done = True\n"
        "        episode_info = Collision(self.robot.v)\n"
        "    elif ((self.frame) >= self.time_out_f):"
    )





    old = "return reward, done, episode_info"

    assert s.count(old) == 1

    s = s.replace(
        old,
        "self.potential = -goal_distance(self)\n"
        "    return reward, done, episode_info"
    )

    scope = dict(original.__globals__)

    scope.update({
        "base": base,
        "current_clearance": current_clearance,
        "goal_distance": goal_distance
    })

    exec(
        compile(s, "<P09_PHYSICS_V2>", "exec"),
        scope
    )

    PedSim.calc_reward = scope["calc_reward"]


def install():
    base.install()
    patch_reward()

    old_reset = PedSim.reset
    old_step = PedSim.step

    def reset(self, *args, **kwargs):
        obs = old_reset(
            self, *args, **kwargs
        )

        self._p09_path_3d = 0.0
        self._p09_path_xy = 0.0

        self._p09_previous_xyz = robot_xyz(self)
        self._p09_previous_peds = snapshot_peds(self)

        self.potential = -goal_distance(self)

        return obs

    def step(self, action):

        before = robot_xyz(self)

        self._p09_previous_xyz = before.copy()
        self._p09_previous_peds = snapshot_peds(self)

        obs, reward, done, info = old_step(
            self, action
        )

        after = robot_xyz(self)

        diff = after-before

        step_3d = float(np.linalg.norm(diff))
        step_xy = float(np.linalg.norm(diff[:2]))

        self._p09_path_3d += step_3d
        self._p09_path_xy += step_xy

        info["p09_path_3d"] = self._p09_path_3d
        info["p09_path_xy"] = self._p09_path_xy
        info["p09_step_3d"] = step_3d

        info["p09_goal_distance"] = goal_distance(self)

        assert (
            self._p09_path_3d+1e-8
            >= self._p09_path_xy
        )

        assert np.isfinite(float(reward))

        return obs, reward, done, info

    PedSim.reset = reset
    PedSim.step = step

    print("P09 PHYSICS V2: INSTALLED")


def tests():

    hr = 0.35
    rr = 0.40


    c = swept_clearance(
        [-1.1, 0, 1.2],
        [1.1, 0, 1.2],
        [0, 0], [0, 0],
        hr, rr
    )

    assert np.isclose(c, -0.75)


    c = swept_clearance(
        [-1.1, 0, 2.5],
        [1.1, 0, 2.5],
        [0, 0], [0, 0],
        hr, rr
    )

    assert c > 0


    c = swept_clearance(
        [0, 0, 1.2],
        [0, 0, 1.2],
        [-1.5, 0], [1.5, 0],
        hr, rr
    )

    assert np.isclose(c, -0.75)


    c = swept_clearance(
        [0, 0, 2.5],
        [0, 0, 1.2],
        [0, 0], [0, 0],
        hr, rr
    )

    assert c < 0


    c = swept_clearance(
        [-1, 2, 1.2],
        [1, 2, 1.2],
        [0, 0], [0, 0],
        hr, rr
    )

    assert np.isclose(c, 1.25)


    for rho in [0, 0.5, 0.75, 1, 2, 5]:
        c = swept_clearance(
            [rho, 0, 1.2],
            [rho, 0, 1.2],
            [0, 0], [0, 0],
            hr, rr
        )

        assert np.isclose(c, rho-hr-rr)

    print("SWEPT COLLISION: PASS")
    print("VERTICAL AVOIDANCE: PASS")
    print("MOVING PEDESTRIAN: PASS")
    print("VERTICAL DESCENT: PASS")
    print("STATIC GEOMETRY: PASS")



    rng = np.random.default_rng(10001)

    t = np.linspace(0, 1, 10001)

    for _ in range(100):
        r0 = rng.uniform(
            [-3, -3, 0.5], [3, 3, 3.5]
        )
        r1 = rng.uniform(
            [-3, -3, 0.5], [3, 3, 3.5]
        )

        p0 = rng.uniform(-2, 2, size=2)
        p1 = rng.uniform(-2, 2, size=2)

        R = r0+t[:, None]*(r1-r0)
        P = p0+t[:, None]*(p1-p0)

        xy = np.linalg.norm(
            R[:, :2]-P, axis=1
        )

        dz = np.maximum.reduce([
            hr-R[:, 2],
            R[:, 2]-(base.HUMAN_HEIGHT-hr),
            np.zeros_like(t)
        ])

        numeric = np.min(
            np.sqrt(xy**2+dz**2)-hr-rr
        )

        exact = swept_clearance(
            r0, r1, p0, p1, hr, rr
        )

        assert exact <= numeric+1e-8
        assert numeric-exact < 0.002

    print("100 NUMERICAL CROSS-CHECKS: PASS")


if __name__ == "__main__":
    tests()
    install()
