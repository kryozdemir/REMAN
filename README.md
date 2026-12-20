# REMAN

**Risk-Directed Empirical Multi-Hypothesis Aerial Navigation**

REMAN combines risk-directed empirical pedestrian-motion prediction, goal-directed three-dimensional trajectory evaluation, and a frozen recurrent PPO fallback. It selects the pedestrian receiving additional motion hypotheses according to predicted geometric risk rather than nearest-person distance alone. No additional PPO training is needed by the reported approach.

**Research status:** Manuscript and private reproducibility repository in preparation.

[Method](#method) · [Experimental results](#experimental-results) · [Gazebo/PX4](#gazebopx4-evaluation) · [Reproduction](#reproduce-the-reported-statistical-analysis) · [License](#license-and-attribution)

## Method

![REMAN architecture](docs/preview/architecture.png)

The primary planner evaluates candidate three-dimensional trajectories against empirical motion alternatives. The pretrained policy is used as a fallback; the planner supplies vertical commands. The HBS-derived empirical bank contains 11,474 retrieval windows from 582 pedestrians; its person-disjoint calibration set contains 2,771 windows from 145 pedestrians. See [data provenance](docs/provenance/status.md).

## Experimental results

### Navigation success

| Evaluation | Scenarios per method | CV | CA | ECMH | REMAN |
|:---|---:|---:|---:|---:|---:|
| Mixed retrospective scenarios | 293 | 99.32% | — | 99.66% | **100.00%** |
| Recorded motion | 58 | 96.55% | — | 96.55% | **96.55%** |
| Synthetic challenge | 250 | 93.60% | 96.80% | 97.60% | **98.00%** |
| Gazebo/PX4 | 25 | 88.00% | 88.00% | — | **92.00%** |

CV: constant velocity; CA: constant acceleration; ECMH: nearest-person empirical conditional multi-hypothesis allocation. An em dash indicates a method not evaluated in that protocol. The protocols are not pooled.

![Navigation success rates and confidence intervals](docs/preview/success.png)

On the synthetic challenge, REMAN improved success relative to CV by 4.4 percentage points (Holm-adjusted paired test p = 0.0222). The differences relative to CA and ECMH were not statistically significant. The Gazebo/PX4 success-rate difference is descriptive and was not statistically significant.

[Outcome counts](publication/results/tables/T01_navigation_outcomes.csv) · [Confidence intervals](publication/results/tables/T02_success_intervals.csv) · [Paired success tests](publication/results/tables/T03_paired_success_tests.csv)

### Synthetic challenge: hypotheses and computation

| Method | Mean retained hypotheses | Mean decision computation (ms) |
|:---|---:|---:|
| CV | 1.000 | 73.19 |
| CA | 1.000 | 73.34 |
| ECMH | 3.490 | 146.10 |
| REMAN | 3.401 | 138.30 |

Hypothesis counts are decision-weighted; computation values are trial-level means across all 250 matched scenarios per method. Relative to ECMH, REMAN uses fewer hypotheses and has a lower average computation time in this benchmark. These measured decision times do not establish a real-time guarantee.

The common-success synthetic replay also yields a paired mean minimum swept clearance difference of +0.00585 m for REMAN versus ECMH (Holm-adjusted p = 0.00982; 230 shared successful scenarios). This is a conditional geometric measure.

[Navigation metrics](publication/results/tables/T04_navigation_metrics.csv) · [Mechanism data](publication/results/tables/T09_mechanism.csv) · [Paired continuous tests](publication/results/tables/T06_paired_continuous_tests.csv)

### Motion prediction audit

| Predictor | Pedestrians | Mean ADE (cm) | Mean FDE (cm) |
|:---|---:|---:|---:|
| CV | 145 | 18.14 | 31.91 |
| ECMH | 145 | **11.68** | **21.86** |

Person-weighted means, using the internal calibration partition again for this audit; not an independent generalization test. This assesses the empirical prediction component rather than the risk-allocation mechanism itself. [Prediction summary](publication/results/tables/T07_prediction_person_summary.csv).

## Gazebo/PX4 evaluation

![Illustrative Gazebo corridor scene with UAV and pedestrians](publication/results/data/G01_Isometric_v2.png)

This screenshot depicts a separate illustrative corridor configuration; its walls and visual actors are not the quantitative flight scenarios. The measured controlled-time experiments evaluate CV, CA and REMAN on the same 25 scenarios (75 final trials). REMAN completed 23 of 25 trials, compared with 22 of 25 for both CV and CA.

- [Annotated corridor view](publication/results/figures/F13_gazebo_annotated.pdf)
- [Prescribed flight scenario paths](publication/scenarios/figures/F17_gazebo_scenarios.pdf)
- [Final flight trial records](analysis/input_M01/E14c_trials.csv)

## Figures and tables

The 17 manuscript figure PDFs are available in [results figures](publication/results/figures/) and [scenario figures](publication/scenarios/figures/). [Tables](publication/results/tables/) contain CSV and LaTeX source files. The statistical and figure-generation pipelines are included.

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

## License and attribution

- **Original REMAN research code:** no general public license has been selected yet. An explicit license for original REMAN material will be chosen before public release.
- **Upstream shared-space navigation code:** MIT License, copyright (c) 2024 Mahsa Golchoubian. The unmodified [upstream license notice](licenses/Golchoubian-MIT.txt) is retained with the [original repository](https://github.com/Golchoubian/UncertaintyAware_DRL_CrowdNav).
- **HBS-derived trajectories, pretrained checkpoint, empirical bank and other third-party materials:** applicable redistribution conditions are reviewed separately; a software license is not assumed to cover all data and weights.

The framework builds on Golchoubian et al., *Uncertainty-Aware DRL for Autonomous Vehicle Crowd Navigation in Shared Space* (IEEE IV, 2024). The empirical bank uses HBS-derived training observations from the upstream implementation. See [license status](docs/LICENSE_STATUS.md), [data provenance](docs/provenance/) and the [release checklist](docs/RELEASE_CHECKLIST.md).

Keep this repository private until release review and standalone reproduction checks are completed.
