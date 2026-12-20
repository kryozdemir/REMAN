import pickle
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("hb_cf_ppo/hb02")

SOURCE = Path(
    "ped_pred/Data/preprocessed/"
    "trajectories_train.cpkl"
)

DT = 0.5

with SOURCE.open("rb") as f:
    data = pickle.load(f)

ped_data = data[2]
frame_lists = data[3]
scenario_ids = data[13]

assert len(ped_data) == len(frame_lists)
assert len(ped_data) == len(scenario_ids)

rows = []

for scenario, frames, observations in zip(
    scenario_ids,
    frame_lists,
    ped_data
):

    assert len(frames) == len(observations)

    for frame, agents in zip(
        frames, observations
    ):

        arr = np.asarray(
            agents, dtype=float
        )

        if arr.size == 0:
            continue

        assert arr.ndim == 2
        assert arr.shape[1] == 6

        for agent in arr:

            rows.append({
                "scenario": int(scenario),
                "frame": int(frame),
                "ped_id": int(agent[0]),
                "x": agent[1],
                "y": agent[2],
                "vx": agent[3],
                "vy": agent[4],
                "timestamp": agent[5]
            })

raw = pd.DataFrame(rows)

assert not raw.empty

keys = ["ped_id", "frame"]




duplicate_count = int(
    raw.duplicated(keys).sum()
)

spread = raw.groupby(keys)[
    ["x","y","vx","vy"]
].agg(
    lambda x: x.max()-x.min()
)

assert spread.to_numpy().max() < 1e-6

tracks = (
    raw.drop_duplicates(keys)
    .sort_values(keys)
    .reset_index(drop=True)
)

assert np.isfinite(
    tracks[["x","y","vx","vy"]]
    .to_numpy()
).all()

tracks["speed"] = np.hypot(
    tracks.vx,
    tracks.vy
)

tracks.to_csv(
    ROOT/"unique_train_tracks.csv",
    index=False
)

records = []

for pid, g in tracks.groupby("ped_id"):

    g = g.sort_values("frame")

    f = g.frame.to_numpy()
    p = g[["x","y"]].to_numpy()
    v = g[["vx","vy"]].to_numpy()

    for i in range(len(g)-3):

        if not np.array_equal(
            f[i:i+4],
            f[i]+np.arange(4)
        ):
            continue

        v0 = v[i]
        v1 = v[i+1]

        speed0 = np.linalg.norm(v0)
        speed1 = np.linalg.norm(v1)

        acceleration = (
            v1-v0
        )/DT

        longitudinal = np.nan
        lateral = np.nan
        yaw_rate = np.nan

        if speed0 > 0.2:

            direction = v0/speed0

            normal = np.array([
                -direction[1],
                direction[0]
            ])

            longitudinal = float(
                acceleration @ direction
            )

            lateral = float(
                acceleration @ normal
            )

            if speed1 > 0.2:

                cross = (
                    v0[0]*v1[1]
                    -v0[1]*v1[0]
                )

                dot = float(v0 @ v1)

                yaw_rate = (
                    np.arctan2(cross,dot)/DT
                )

        predicted = p[i]+v0*1.5

        error = p[i+3]-predicted

        records.append({
            "ped_id": int(pid),
            "frame": int(f[i]),
            "speed": speed0,
            "speed_next": speed1,
            "speed_1p5":
                np.linalg.norm(v[i+3]),
            "acceleration":
                np.linalg.norm(acceleration),
            "longitudinal_acc":
                longitudinal,
            "lateral_acc":
                lateral,
            "yaw_rate": yaw_rate,
            "cv_error_x": error[0],
            "cv_error_y": error[1],
            "cv_error_1p5":
                np.linalg.norm(error)
        })

motion = pd.DataFrame(records)

assert not motion.empty

motion.to_csv(
    ROOT/"train_motion_samples.csv",
    index=False
)

stats = []

for col in [
    "speed",
    "acceleration",
    "longitudinal_acc",
    "lateral_acc",
    "yaw_rate",
    "cv_error_1p5"
]:

    x = motion[col].dropna()

    assert len(x) > 0

    stats.append({
        "variable": col,
        "n": len(x),
        "mean": x.mean(),
        "std": x.std(),
        "q01": x.quantile(.01),
        "q05": x.quantile(.05),
        "q25": x.quantile(.25),
        "median": x.median(),
        "q75": x.quantile(.75),
        "q95": x.quantile(.95),
        "q99": x.quantile(.99)
    })

stats = pd.DataFrame(stats)

stats.to_csv(
    ROOT/"motion_statistics.csv",
    index=False
)

summary = {
    "source": str(SOURCE),
    "source_sha256": hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest(),
    "split": "train",
    "scenarios": len(scenario_ids),
    "raw_rows": len(raw),
    "duplicate_rows": duplicate_count,
    "unique_rows": len(tracks),
    "unique_pedestrians":
        int(tracks.ped_id.nunique()),
    "motion_samples": len(motion),
    "dt": DT,
    "prediction_horizon": 1.5,
    "near_stationary_threshold": 0.2,
    "near_stationary_samples": int(
        (motion.speed <= 0.2).sum()
    ),
    "validation_used": False,
    "test_used": False,
    "ppo_training_steps": 0
}

(ROOT/"summary.json").write_text(
    json.dumps(summary,indent=2)
)

print("\n===== HB02 DATA AUDIT =====")

print(json.dumps(summary,indent=2))

print("\n===== MOTION STATISTICS =====")

print(
    stats.round(5).to_string(index=False)
)

print("\nHB02 DATA AUDIT: PASS")
