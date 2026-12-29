# 📌 Interpretable Cyber-Physical Attack Detection in Smart Grids under Temporal, Adversarial and Observability Constraints

## 👥 Authors

- **Muhammad Ridwanul Hoque**
  *INQUIRE Laboratory and School of Electrical and Computer Engineering, University of Oklahoma, Norman, OK, USA*
- **Sarah Sharif**
  *INQUIRE Laboratory and School of Electrical and Computer Engineering, University of Oklahoma, Norman, OK, USA*
- **Reza Saeed Kandezy**
  *School of Electrical and Computer Engineering, University of Oklahoma, Norman, OK, USA*
- **Yaser Banad\***
  *INQUIRE Laboratory and School of Electrical and Computer Engineering, University of Oklahoma, Norman, OK, USA*

\*Corresponding author: bana@ou.edu

[![License: Noncommercial](https://img.shields.io/badge/License-Noncommercial-blue.svg)](LICENSE)

## 📄 Abstract

Machine-learning detectors for cyber-physical attacks on smart grids are usually evaluated on clean, temporally shuffled data, which can overstate their reliability. We study how far such claims hold, using an interpretable, time-windowed Random Forest that fuses network and physical measurements, and we report the pessimistic result wherever evaluation protocols disagree. Experiments span a public paired cyber-physical dataset, real substation control traffic and the IEEE 14-bus and 118-bus test systems. On the paired dataset, the macro-averaged F1 score falls from 0.96 under shuffled cross-validation to 0.88 ± 0.06 under rolling-origin temporal evaluation, and every model family tested shows the same inflation. On random splits, feature-space adaptive attacks reduce the score to 0.71 and 0.42, and a physically feasible evasion on the 14-bus system lowers false data injection recall to 0.31 under limited observability; adversarial training restores it only partly. On real control traffic, network features detect structural attacks (recall 0.87 to 0.98) but largely miss manipulated values (recall 0.11 to 0.35). Stealthy false data injection evades every snapshot view, and slow ramps defeat a forecasting-aided temporal test. Two spatial tests, distance from a benign subspace and prediction from neighboring buses, restore much of this detection. At 0.02 degrees per step on the 118-bus system they detect 48% and 98% of attacks, against 14% for the temporal test, but both raise frequent false alarms when demand rises by 20%. Detectability therefore depends on which quantities a detector observes, and time-ordered evaluation should precede the deployment of AI-based grid security.

## 🗂️ Repository Contents

| Script | Result in the paper |
|---|---|
| `build_features.py` | Builds the 1,529 fused 0.5 s windows of dataset 1. **Run first.** |
| `cyber_physical_fusion.py` | Physical vs. cyber vs. fusion detection |
| `ornl_baseline_shap.py` | SHAP feature importances |
| `exp1_blocked_cv.py` | Shuffled vs. time-blocked CV vs. chronological hold-out |
| `exp8_rolling_origin.py` | Rolling-origin temporal evaluation (0.88 ± 0.06) |
| `exp10_temporal_baselines.py` | Five model families under shuffled and rolling-origin protocols |
| `exp10b_lstm_optional.py` | Optional recurrent LSTM baseline (needs a deep-learning backend) |
| `exp2_gnn_headtohead.py` | Topology-free GCN control |
| `advanced_experiments.py`, `adversarial_robustness.py` | Feature-space attacks, adversarial training, randomized smoothing |
| `selective_detection.py` | Risk-coverage and selective abstention |
| `exp3_feasible_advtrain.py`, `exp3_run.py`, `exp3b_testbed2_ci.py` | IEEE 14-Bus physics-feasible FDI and evolution-strategy evasion |
| `iec104_crossval.py`, `iec104_hmi_crossval.py` | Real IEC-104 behavioral attacks |
| `exp4_semantic_fusion.py`, `exp4b_taxonomy_ci.py` | Observability taxonomy (20 seeds, Wilson 95% CIs) |
| `exp5_ac_stealth_temporal.py` | Full AC WLS estimator; stealthy FDI vs. bad-data detection |
| `exp6_manifold_detector.py`, `exp6_submission.py` | Temporal, manifold and fused detectors at 50 trials/point, common 5% false-alarm target |
| `exp6b_ksweep.py` | Manifold-dimension sensitivity sweep |
| `exp7c_ieee118_full.py` | Full end-to-end IEEE 118-Bus validation (resumable) |
| `exp9_manifold_attacker.py` | Manifold-aligned attacker bound |
| `regen_all_figs.py` | Regenerates the figures of the first version from the files in `results/` |

### Added for the revised article

| Script | Result in the paper |
|---|---|
| `exp11_ablation_temporal.py` | Physical, cyber and fusion views under all protocols (Table 3) |
| `exp12_low_fpr_operating_points.py` | IEC-104 operating points at low false-positive rates |
| `exp13_block_bootstrap.py`, `exp13b_paired_difference.py` | Block-bootstrap intervals on the chronological hold-out |
| `exp14_failure_confidence.py` | Confidence of errors and missed attacks |
| `exp16_manifold_independent.py`, `exp16b_K_sensitivity.py` | Slow ramps with independent load histories; sweep over K. **Run `exp16` first**: later scripts reuse its cached streams |
| `exp17_mixed_load.py`, `exp17b_fixed_k.py` | Demand at 0.8, 1.0 and 1.2 times nominal |
| `exp18_baselines.py` | Temporal, subspace and topology-aware baselines |
| `exp19_adaptive_attacks.py`, `exp24_robustness_seeds.py` | Feature-space attacks and smoothing over five seeds (Table 4) |
| `exp20_noise_floor_K.py` | A noise-based rule for K (did not give a usable value) |
| `exp21_dc_perunit_check.py`, `exp21b_full_observability.py` | IEEE 14-Bus DC studies with reactances in per unit |
| `exp22_target_bus.py`, `exp23_neighbor_target_bus.py` | Slow ramps on every bus; manifold test and neighbor prediction |
| `exp25_static_bdd_large.py` | Bad-data tests on 2,000 benign and 2,000 attacked snapshots (Table 7) |
| `baseline_comparison/baseline.py`, `baseline_comparison/compare.py` | Ten monitors on the same estimated states (Section 5.5, Table 10). Run after `exp16`, `exp17` and `exp7c` |
| `attack_footprint.py` | Number of measurements each injection changes |
| `revision_figures.py` | New figures of the revised article |

### Corrections to the first version

- **Units.** `exp3_run.py`, `exp3b_testbed2_ci.py`, `exp4_semantic_fusion.py` and `exp4b_taxonomy_ci.py` use branch reactances in ohms. `exp21_dc_perunit_check.py` runs them with per-unit values, and the article reports those results (`results/exp21/`). `exp3c_seed_errorbars.py` and its results use the original units and are kept for comparison only.
- **Bus numbering.** The code index 3 is bus 4 in IEEE numbering.
- **Load histories.** `exp6_submission.py` fits, calibrates and tests on one load history. `exp16_manifold_independent.py` replaces it.
- **Robustness values.** `regen_robustness_spectrum.py` holds typed values that could not be reproduced. `exp19` and `exp24` replace them.

Scripts kept for reference only: `exp5_submission.py` (withdrawn ramp curves), `exp7_ieee118.py`, `exp7_bench.py` and `exp7b_ieee118_partial.py` (superseded by `exp7c_ieee118_full.py`).

## ⚙️ Setup

```bash
pip install -r requirements.txt
```

## 📊 Data

The datasets are not redistributed here.

- **Dataset 1:** SmartGrid-CyberPhysical-Attack-Dataset, IEEE DataPort, doi:10.21227/symr-bz19. Place it under `Dataset/`.
- **Dataset 3:** ICS dataset for smart grid anomaly detection (Matoušek et al.), IEEE DataPort, doi:10.21227/1trw-n685. Place it under `data/`.
- **IEEE 14-Bus and 118-Bus testbeds:** generated inside the scripts with `pandapower`; no download is needed.

## 🔁 Reproducibility Notes

- Random seeds are fixed in every script (seed 42 unless stated otherwise).
- Detector thresholds target a 5% false-alarm rate per benign stream. On IEEE 14-Bus with independent load histories, the rates measured on 400 test streams are 5.8%, 8.5% and 10.0% (temporal, manifold, fused).
- The benign manifold is fitted on **estimated** states. Its dimension is selected on benign streams only: K = 12 on IEEE 14-Bus and K = 8 on IEEE 118-Bus. This rule is unstable, so the article reports the full sweep over K.
- All numerical outputs used by the figures are in `results/`.

## 📝 License

Original INQUIRE Lab code is licensed under the PolyForm Noncommercial License 1.0.0 (`LICENSE-CODE.txt`). Original INQUIRE Lab data, figures, and documentation are licensed under CC BY-NC 4.0 (`LICENSE-MATERIALS.txt`). See [LICENSE](LICENSE) for the scope. Datasets and software from other rights holders keep their original terms.

## 📚 Citation

If you use this code, please cite the associated article (citation details will be added on publication).
