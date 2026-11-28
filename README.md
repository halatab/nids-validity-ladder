# NIDS Robustness Evaluation — Release

Research code for evaluating the robustness of a flow-based ML-NIDS (a 3-signal fusion of a
KitNET anomaly score, a timing decision tree, and a functional decision tree) against adaptive
evasion attacks, with a functional-validity + global-plausibility threat model and adversarial
retraining.

This is a **clean code release**: it contains the source, numbered stage scripts, configs,
result summaries (JSON/Markdown) and every hash file. It does **not** contain the datasets or the
trained model files (see *Data & models* below).

## Repository layout
- `src/` — all importable modules (flat, so inter-module imports resolve). Roles:
  - **data prep**: `clean_data.py`, `c18_clean.py`, `c18_split.py`, `step2a_split.py`, `step3a_timing_split.py`
  - **detectors**: `imp_common.py` (KitNET + `Detectors` + 3-signal fusion), `c18_common.py`,
    `step2c_kitnet.py`, `step2f_fusion.py`, `step3b_timing_classifier.py`, `step5a_fusion_tune.py`
  - **attackers**: `impR_relaxed.py` (H0 hill-climb + relaxed builder), `he_attackers.py`
    (H2 differential evolution, CMA-ES), `stageN5_common.py` (**E**, the envelope-native CMA attacker),
    random sampler (`stageN4.py`, cheap mode)
  - **extended validity checker**: `stageN.py` (`repair_ext`, `ExtBuilder`), `impV_validity.py`,
    `step6_checks.py` (calibrated violation checker), `step6e_repair.py`
  - **functional proxies incl. joint**: `stageN4_common.py` (RF type classifier + per-type envelopes +
    validators), `stageN5_common.py` (`build_joint` = per-type kNN global-plausibility)
  - **packet synthesiser v2**: `stageM.py` (`synth_flow_v2`, exact CICFlowMeter-V4 inversion),
    `stageJ_build.py`, `stageK1_eval.py` (`JMAP`: dataset-feature -> Java-CFM column)
  - **evaluation / GAN surrogate**: `step6b_train_gan.py`, `step6c_generate.py`, `step7*`, `step8*`
- `stages/` — numbered/stage driver scripts (N2 retrain, N3 functional test, N4 sensitivity sweep,
  N5a/b/c envelope-native attacker + retrain + pre-registered test, synthesiser round-trips).
- `configs/` — `default.json` with dataset paths (placeholders), seeds, budgets and thresholds.
- `results/` — JSON/Markdown result summaries (N5a/N5b/N5c reports, stage summaries, pre-reg criteria).
- `hashes/` — SHA-256 hash files for every frozen model set and every pre-registered criteria file.

## Data & models (linked, not bundled)
- **CICIDS2017**: https://www.unb.ca/cic/datasets/ids-2017.html
- **CSE-CIC-IDS2018**: https://www.unb.ca/cic/datasets/ids-2018.html
  Place the pre-processed flow splits under `splits/` (2017) and `results2018/splits/` (2018). The
  code reads parquet splits (`benign_train`, `benign_val`, `fusion_val_attack`, `timing_train_attack`,
  `attack_test`, `benign_test`) with a `_meta.parquet` carrying the `Label` column.
- **Trained models** (KitNET, trees, fusion, hardened/retrained `.joblib`, GAN `.pt`) are **not**
  included (size). Re-create them by running the stage scripts, or request the frozen artifacts whose
  SHA-256 hashes are in `hashes/`.
- **Java CICFlowMeter V4**: install separately (ISCX/ahlashkari) with a JDK 8 and Npcap; set its path
  in `configs/default.json` (`java_cfm`). The pip `cicflowmeter` is only a caveated fallback.

## Setup
```
python -m venv .venv && . .venv/Scripts/activate   # (Windows); use bin/activate on POSIX
pip install -r requirements.txt
```

## Running (high level; see each stage's docstring for args)
Typical order once splits + models are in place (times are approximate, CPU, ~1k-row samples):
1. Detectors/fusion already trained -> `stages/stageN2.py <ds> run`         (~adversarial retrain, hrs)
2. `stages/stageN3d.py <ds> dry|run`   pre-registered functional test       (~min dry / tens of min run)
3. `stages/stageN4.py <ds> run`        functional-constraint sensitivity     (~hrs)
4. `stages/stageN5a.py <ds> run`       envelope-native attacker E            (~2-3 h)
5. `stages/stageN5b_orch.py`           retrain against E (5 design seeds)    (~4-6 h)
6. `stages/stageN5c.py <ds> dry|run`   pre-registered test, E in primary     (~40-60 min run)
`<ds>` is `2017` or `2018`. Env: `PYTHONPATH=src`, `N5_SKIP_TOP5=1` (skip Knob-A features), and
thread caps (`OMP_NUM_THREADS=2`) on RAM-limited machines.

## Expected outputs
Each stage writes a JSON/txt summary next to the split dirs; the headline reports are mirrored in
`results/` here (`*_N5a_report.md`, `*_N5b_report.md`, `*_N5c_report.md`). Pre-registered test
criteria + their SHA-256 are in `hashes/`.

## Key findings (summary; full numbers in `results/`)
- The functional **envelope alone is not sufficient**: an envelope-native attacker **E** evades the
  fusion with packet-realisable but **globally-implausible** flows (0% pass a per-type kNN check that
  ~95% of real flows pass).
- Adding the **joint global-plausibility** check + **retraining on E+joint evaders** restores a defence
  that passes a pre-registered test under that threat model on both datasets.
- Caveats: a 2017 clean-accuracy cost from retraining, and a separate **consistency-only** attacker
  that still evades outside this threat model. See `results/` reports for the honest, per-criterion
  numbers.

## Reproducibility notes
- Seeds are explicit (design 42,1-4; eval 5-14; CMA-ES 123). The joint kNN reference is capped at 500
  per type for speed/memory in N5b/N5c (uncapped in N5a); real-flow calibration ~0.95 either way.
- Absolute paths and personal information have been stripped; `<HOME>`/`<REPO_*>` placeholders mark
  where machine-specific paths were.

## Authors
Hala Al Tabech and Karen Elmay, Beirut Arab University
Supervisor: Dr. Mostafa Al Bizri
