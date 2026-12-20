# M05 — REMAN publication figures and tables

REMAN = Risk-Directed Empirical Multi-Hypothesis Aerial Navigation. Display names CV, CA, ECMH and REMAN map to the original cv_goal, ca_goal, ecmh_goal and risk_goal identifiers. Original source CSVs and PNGs are unmodified in data/. No new simulations or generative image editing were used.

Run `python generate.py` from any directory after installing requirements.txt. Outputs: figures/ (PDF, SVG, PNG and TIFF), tables/ (CSV, LaTeX booktabs fragments, HTML). The PDF and SVG plots/diagrams have vector text and geometry; screenshot panels contain original raster images, whose detail cannot increase by exporting at 600 dpi. PNG and TIFF are exported at 600 dpi. LaTeX fragments require booktabs and may need column layout adjustment to fit the target journal. CSVs preserve unrounded numerical values. HTML tables are editable/copyable working tables, not final typeset journal layouts. Captions deliberately omitted from figures and tables for manuscript authoring.

Figure provenance / interpretation (working notes, not captions):
- F01: M02 success_summary; exact marginal 95% Clopper–Pearson intervals; missing method/protocol combinations not plotted.
- F02: M02 continuous_summary; equal trial weights, all outcomes; distinct protocols/hardware conditions are not pooled.
- F03: M02 category_summary; synthetic groups 0–4 from E11_2_challenge.py (50 each); Gazebo groups five each. Panels (a) synthetic, (b) Gazebo.
- F04: M02 paired_tests; REMAN minus reference; conservative paired binary intervals described in M02 README. E14c is not a superiority claim.
- F05: E08.1 moving-valid windows averaged within person, 145 people; calibration reused, not independent holdout.
- F06: E12 replay, common successful scenarios only (a) human-motion n=56, (b) synthetic n=230. ECDFs not unconditional safety.
- F07: M02 paired mean clearance differences, paired bootstrap 95% intervals; common successes, as above.
- F08/F09: E11.2 decision-level descriptive metrics; repeated decisions are not independent observations. The vertical 500 ms line denotes decision budget, not guaranteed real-time deployment.
- F10: S5_02 recorded Gazebo clearance and altitude; traces terminate at recorded endpoints; dotted t=2 line marks selected case decision. F11: each method's own pedestrian and UAV traces through 4.05 s or earlier termination. Pedestrian IDs 1–5; open markers first sample, filled markers last sample, x failed UAV termination. No fabricated t=0 samples or goal markers. Selected illustrative case, not general causal proof.
- F12/F13: original E15 Gazebo screenshots cropped and annotated only. E15 corridor and visual actors are a separate demonstrative scene, not the E14c quantitative environment. No measured avoidance trajectory implied.
- F14/F15: source-aligned conceptual architecture and geometric cross-section based on M04. No safety guarantee. F14 simplifies branches and no-history cases; consult M04 pseudocode for exact behavior.

Table notes: T01 uses separate outcome columns (missing means not applicable). T02–T06 retain exact M02 data, with display names mapped. In T03 differences/intervals are proportions, not percentages. In T06 differences are proposed minus reference, including ECMH vs CV for E08.1; units as in M02 (metres, seconds, ms); effect is paired rank-biserial; Holm adjustment within stage/metric/subset. T07 is person-weighted. T08 conditional common successes, shares use pooled people-present steps as denominator. T09 decision-weighted, not trial-weighted. T10 selected Gazebo case. T11 protocol settings from M04 and E14c working records. No claim of superiority over separately archived CA-MH. Remaining M01–M04 provenance and raw-physics audit limitations still apply.

Revision: solid fills, no hatching, solid method lines. Data and tables unchanged.

## M21 publication terminology
The six plots F01, F02, F03, F04, F06 and F07 were regenerated from the same source inputs with descriptive evaluation labels. The other nine figures are preserved byte-for-byte. The 11 display tables were regenerated with descriptive stage labels (where applicable); all numeric fields remain unchanged. The original 15 source data files are byte-identical to M05. The experiment_name_crosswalk.csv file maps publication labels to archived identifiers. Internal identifiers remain in data and source code for reproducibility. Run `python generate.py --updated-only` to reproduce the six revised plots and tables; omit the flag to regenerate all plots. No captions embedded.
