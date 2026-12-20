# M23: shared policy and empirical data provenance

Updated Section 5.1 only (including one compact provenance table). All scientific results, existing figures, equations, references and headings retained.

Evidence:
- HB01_source_input.tar.gz: archived No_pred arguments.py and configs/config.py, p09_transfer.py and p09_uav3d.py establish the upstream defaults and zero-initialized adaptation procedure. The archived artifact manifest (M19) confirms the local checkpoint SHA-256, but the original and adapted weight files were not supplied for a new tensor-by-tensor check. The original training execution log was not recovered; the 40 million figure is a configuration budget, not a verified completed step count. Upstream paper: https://arxiv.org/abs/2405.13969; code: https://github.com/Golchoubian/UncertaintyAware_DRL_CrowdNav.
- P09_validation_results.tar.gz, steps_0.log and checkpoint_ranking.csv: the validation run loads No_pred_3d.pt at zero additional training steps, tests 48 validation scenarios, and compares earlier fine-tuned candidates up to 100,320 steps. The zero-step model ranks first (44/48). The manuscript does not include this historical pilot as a new experiment.
- HB02_behavior_results.tar.gz: source metadata, summary and unique_train_tracks.csv inspected; 18,000 unique records, 735 IDs, no duplicated pedestrian-frame pairs. Raw upstream preprocessed train pickle is only represented by its previously checked hash; the deduplication was not repeated from the original pickle in M23.
- HB03_hypothesis_results.tar.gz: exact SHA-256 match for both frozen NPZs; both inspected directly. Original generator rerun against archived HB02 unique tracks in an isolated directory. Both identity arrays and sampling intervals exactly reproduced. Maximum feature/future absolute deviations 4.44e-16 and 8.88e-16, respectively. No shared IDs. Machine-readable measurements supplied in bank_rebuild_verification.json. The original generator is in HB03, not redistributed here.
- No new simulation or training; no new references added (existing L05, M09R02 retained).

Compiled Elsevier preprint: 65 pages. No undefined references/citations or overfull boxes in final log. Table 1 visually inspected. Some fonts use embedded Type 3 fallback; final submission should use a complete TeX installation.
