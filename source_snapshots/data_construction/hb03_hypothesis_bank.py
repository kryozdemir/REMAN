import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("hb_cf_ppo/hb03")

DT = 0.5
K = 3
EPS = 1e-9

SOURCE = Path(
    "hb_cf_ppo/hb02/unique_train_tracks.csv"
)

data = pd.read_csv(SOURCE)

features = []
futures = []
identities = []

for pid, g in data.groupby("ped_id"):

    g = g.sort_values("frame")

    p = g[["x","y"]].to_numpy()
    f = g.frame.to_numpy()




    for i in range(2, len(g)-K):

        window = f[i-2:i+K+1]

        if not np.array_equal(
            window,
            window[0]+np.arange(K+3)
        ):
            continue

        v = (p[i]-p[i-1])/DT

        previous_v = (
            p[i-1]-p[i-2]
        )/DT

        speed = np.linalg.norm(v)

        acc = (v-previous_v)/DT





        heading_source = v

        if speed <= 0.2:

            heading_source = previous_v

        stationary = (
            np.linalg.norm(heading_source)
            <= 0.2
        )

        if stationary:

            direction = np.array([1.,0.])

        else:

            direction = (
                heading_source
                /np.linalg.norm(heading_source)
            )

        lateral = np.array([
            -direction[1],
            direction[0]
        ])

        rotation = np.column_stack([
            direction,
            lateral
        ])

        local_v = v @ rotation

        local_a = acc @ rotation

        displacement = (
            p[i+1:i+K+1]-p[i]
        )

        local_future = (
            displacement @ rotation
        )

        features.append([
            speed,
            local_a[0],
            local_a[1],
            int(stationary)
        ])

        futures.append(local_future)

        identities.append([
            int(pid),
            int(f[i])
        ])

X = np.asarray(features,dtype=float)

Y = np.asarray(futures,dtype=float)

IDs = np.asarray(identities,dtype=int)

assert len(X) == len(Y) == len(IDs)

assert Y.shape[1:] == (3,2)

assert np.isfinite(X).all()
assert np.isfinite(Y).all()

assert len(X) > 1000

assert len(np.unique(IDs,axis=0)) == len(IDs)





rng = np.random.default_rng(13001)

pedestrians = np.unique(IDs[:,0])

shuffled = rng.permutation(pedestrians)

n_holdout = int(len(shuffled)*0.20)

holdout_ids = shuffled[:n_holdout]

holdout = np.isin(
    IDs[:,0], holdout_ids
)

bank = ~holdout

assert not (
    set(IDs[bank,0])
    &set(IDs[holdout,0])
)

np.savez_compressed(
    ROOT/"hypothesis_bank.npz",
    features=X[bank],
    futures=Y[bank],
    identities=IDs[bank],
    dt=DT
)

np.savez_compressed(
    ROOT/"internal_holdout.npz",
    features=X[holdout],
    futures=Y[holdout],
    identities=IDs[holdout],
    dt=DT
)

summary = {
    "source":str(SOURCE),
    "total_windows":len(X),
    "total_pedestrians":len(pedestrians),
    "bank_windows":int(bank.sum()),
    "bank_pedestrians":int(
        len(np.unique(IDs[bank,0]))
    ),
    "holdout_windows":int(holdout.sum()),
    "holdout_pedestrians":int(
        len(np.unique(IDs[holdout,0]))
    ),
    "history_duration":1.0,
    "future_duration":1.5,
    "feature_names":[
        "speed",
        "longitudinal_acceleration",
        "lateral_acceleration",
        "stationary_heading"
    ],
    "validation_used":False,
    "test_used":False,
    "ppo_training_steps":0,
    "split_seed":13001
}

(ROOT/"summary.json").write_text(
    json.dumps(summary,indent=2)
)

print("===== HB03 HYPOTHESIS BANK =====")

print(json.dumps(summary,indent=2))

print("HB03 BANK BUILD: PASS")
