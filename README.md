# REMAN
**Risk-Directed Empirical Multi-Hypothesis Aerial Navigation**

Private research repository staging package for the REMAN manuscript. REMAN allocates empirical pedestrian-motion hypotheses according to predicted geometric risk, combines them with a goal-directed three-dimensional planner, and retains a frozen PPO fallback. No additional PPO training is required by the reported approach.

## Repository layout

| Directory | Purpose |
|---|---|
| `source_snapshots/kinematic/` | Clean reading copies of the archived mathematical-simulation controllers and experiment drivers |
| `source_snapshots/flight/` | Clean reading copies of the Gazebo/PX4 controller, scenario code and launch scripts |
| `source_snapshots/runtime/` | Clean reading copies of the core REMAN components |
| `source_snapshots/data_construction/` | Empirical motion-bank construction scripts |
| `artifacts/frozen_source.zip` | Exact, unedited source snapshots required for source-hash checks and historical reproduction |
| `manifests/` | Frozen scenario configurations, checkpoint/data hashes and experiment plans |
| `analysis/` | Derived research data, statistical reproduction scripts and reference results |
| `publication/` | Figure-generation scripts, source data and vector PDF figures |
| `tools/` | Checks for archived source and statistical results |
| `local_inputs/` | Private, non-versioned research inputs; excluded from git |

The readable Python copies omit nonessential comments. The immutable archive preserves the original source bytes, including historical comments, patch templates and upstream notices. Do not substitute the reading copies for the frozen sources in historical experiment launches: source checks and string-based runtime patches require exact bytes.

## Reproduce the reported statistical analysis

Use Python 3.12 and the separate analysis environment:

```bash
python -m pip install -r analysis/requirements.txt
python tools/check_repository.py
python analysis/analyze.py --source analysis/input_M01 --out reproduced
python analysis/verify_paired_statistics.py analysis/input_M01
```

The analysis uses 10,000 paired bootstrap resamples with seed 20261217. The original four statistical tables are checked against newly generated values. This reproduces reported statistics, not new navigation episodes.

## Historical navigation experiments

The original experiments were run in Python 3.9.25 with PyTorch 1.12.1 CPU, NumPy 1.20.3, SciPy 1.10.0, pandas 1.5.2 and Gym 0.15.7. Gazebo/PX4 uses the pinned container digest in the flight manifest. The two environments and termination definitions are distinct.

To verify the existing research machine without starting a simulation:

```bash
python tools/verify_artifacts.py --project-root /path/to/UncertaintyAware_DRL_CrowdNav-main --require-all
```

This repository is not yet a standalone installation. The original local project, its upstream dependencies, the hash-verified frozen checkpoint, and the original preprocessed trajectory partitions are needed. Extract the frozen source archive into a separate directory for exact historical files; do not overwrite a working project. Historical launch scripts contain original experiment paths and must be reviewed before execution.

The two motion-bank arrays are included only in the local private package, not in git. The upstream model checkpoint and three original HBS-derived trajectory partitions must be supplied locally after verification. Raw flight traces remain in the original archive. To verify the flight trace archive locally, extract it and run `python analysis/verify_flight.py /path/to/extracted/E14c_Main flight_recheck.csv`.

## Evaluation overview

- Mixed retrospective navigation: 293 scenario instances, CV/ECMH/REMAN.
- Recorded-motion navigation: 58 matched scenarios, CV/ECMH/REMAN.
- Synthetic challenge: 250 matched scenarios, CV/CA/ECMH/REMAN.
- Gazebo/PX4: 25 matched scenarios, CV/CA/REMAN (75 final trials).

The archived method identifier `risk_goal` corresponds to REMAN. The flight simulation is a complementary assessment under controlled simulation time rather than a real-time or real-world deployment claim. The recorded-motion evaluation is retrospective; its reused data and geometric interaction measures are not independent evidence of perceived human comfort.

## Attribution and release

The upstream no-prediction PPO policy and shared-space environment are based on Golchoubian et al., *Uncertainty-Aware DRL for Autonomous Vehicle Crowd Navigation in Shared Space* (IEEE IV, 2024):
https://github.com/Golchoubian/UncertaintyAware_DRL_CrowdNav

The empirical bank uses HBS-derived training observations from the same upstream implementation. The origin and construction are documented in `docs/provenance/`.

Do not publish this private staging repository or redistribute the upstream code, checkpoint, HBS-derived data, or traces until the respective license and release conditions are reviewed. No third-party license is assigned here. The author will select a license for original work before public release.
