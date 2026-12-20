# M01 — Master analysis: initial audit

Generated from seven uploaded archives, not from the entire local research directory. `source_manifest.csv` records archive SHA-256 hashes and exact names. `audit.py` rebuilds the tables from those archives (Python 3 standard library only). Run `python3 audit.py --source /path/to/archives --out /path/to/output`.

## Findings
- 601 mathematical-simulation scenario records across three protocols, not necessarily independent: 293 E10.5, 58 E11.1, 250 E11.2. Keep protocols separate.
- E14c: 25 paired scenarios, 75 final trials, 76 total attempts; zero missing PX4 telemetry in final trials and all landed. Geometric violations are not verified contacts.
- E08.1: 2,771 windows, 2,560 moving windows for the CV comparison, 145 people. Calibration holdout reused; not independent final test. Use person-level inference rather than treating overlapping windows as independent.
- E11.1 plan explicitly states historical test reused and independent final test false. E11.2 is synthetic, not independent real-human validation.
- E12: 1,174 social episode records, replay of E11 protocols rather than independent new navigation trials. Metrics are geometric proxies, not perceived comfort.
- 580 executed checks passed, none failed. Checks include paired counts, E11 paired-vs-episode equality, available declared runner/code hashes, E14c scenario hash, complete pairs, landing and telemetry. The count includes repeated per-trial code hashes and is not a count of independent experiments.

## Outputs
- `navigation_counts.csv`: counts recalculated from paired episodes and final trial records.
- `E10_5_paired.csv`, `E11_1_paired.csv`, `E11_2_paired.csv`: one row per scenario/method; preserve stage and group keys.
- `E14c_trials.csv`, `E14c_attempts.csv`: final outcomes and all attempts kept separately.
- `E08_1_windows.csv`, `E12_social_episodes.csv`: source-derived analysis tables.
- `checks.csv`, `audit_output.json`, `source_manifest.csv`: audit trail.

## Remaining audit items before submission
- Full local source tree, pretrained PPO checkpoint and empirical bank bytes must be checked against expected hashes; these are not certified by this audit. E10.5 paired results were checked for count/keys, not fully reconciled to upstream reused episode files. Check all dependencies, licenses, source versions and train/calibration/test person and trajectory overlap. No claim of independent real-human test.
- Compare E14c result records to all individual flight/decision/physics traces; this initial pass does not independently recompute clearance or path length from physics samples.
- Verify definitions of every metric, handling of failed trials and paired confidence intervals; do not merge protocols into a single inferential sample.
- CA-MH audit retained separately, not in main results per research decision; disclose relevant limitation rather than claim superiority over that variant.
- Corridor E15 illustration is separate from E14c measured trials. Use original PNG screenshots with direct annotations, not AI-redrawn imagery, for documentary figures.
- Literature inventory and novelty claims require further verification. This package is not a runnable public repository and contains no new simulation results.
