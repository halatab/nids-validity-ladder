# Stage N5a report — the envelope-native attacker E

Written for: project owner, to forward. Validation/train rows only; no test rows. Models unchanged (N2 retrained seeds 5–9 + earlier hardened seed-42).

## Summary

E searches **inside** the functional constraint (each attack-defining feature = lo+u·(hi−lo), u∈[0,1]; extended repair + TCP-window rule + type classifier; 50 random valid seeds then CMA-ES in u-space). It is far stronger than the N4 ExtBuilder adaptive attacker, which could not construct valid in-envelope flows.

**Headline:** E breaks the envelope constraint on 2017 (and marginally on 2018), BUT every E evader is **globally implausible** — ~0% pass a per-type kNN joint-plausibility check that ~95% of real flows pass. When only joint-plausible evaders count, fusion detection returns to ~1.0 on both datasets. E's evaders are partly packet-realizable and stay evasive after a Java-CFM round-trip, so the break is real at the envelope level; the joint (global-realism) check is what closes it.


## 2017

### E vs N4-adaptive vs random — detection (invalid counted as detected), @200q

| level | E (s5) | E (N2 s5–9 mean±std) | N4 adaptive | N4 random |
|---|---|---|---|---|
| B_1_99 | 0.0491 | 0.337±0.245 | 0.999 | 0.7923 |
| B_type_only | 0.2669 | 0.435±0.151 | 0.7792 | 0.7617 |
| B_x2 | 0.0294 | — | 0.9951 | 0.6187 |
| B_x4 | 0.0412 | — | 0.9941 | 0.8247 |
| A_X50 | 0.9127 | — | 0.9872 | 0.9064 |
| A_X100 | 0.9078 | — | 0.9814 | 0.8854 |
| A_X200 | 0.9078 | — | 0.9804 | 0.8432 |

E @ envelope 1–99, **1000 queries**, N2 seeds mean±std: **0.277±0.212** (min 0.0314, max 0.4583).

Gate (E<0.90 @1–99): **True** → N5b runs.

**Functional check (s5, 1–99, n=969):** type-prob mean 0.7232, all pass type-clf (share≥0.5 = 1.0), zero-forward-payload share 0.0299.

### Joint-plausibility (kNN) — the decisive check

Real held-out flows pass: **0.9497** (calibration ~95%).

| level | E-evader joint-pass (mean±std) | fusion detection JOINT-GATED | per-seed pass |
|---|---|---|---|
| B_1_99 | 0.0000±0.0000 | 1.0000±0.0000 | [0.0, 0.0, 0.0, 0.0, 0.0] |
| B_type_only | 0.0000±0.0000 | 1.0000±0.0000 | [0.0, 0.0, 0.0, 0.0, 0.0] |

→ E-evader joint-pass < 30% → **joint-in-loop branch for N5b**.

### Packet round-trip of E's evaders (synth v2 + Java CICFlowMeter, s5, 1–99)

Buildable 70.3% (n=969, aligned 665); within-tol all77 0.6966; tree-feats-all-agree 0.0 (fidelity caveat as in N1/M2).
- **N2 fusion**: sim 0.388 → ext 0.4526, **stay-evasive 0.7568** (sim-evaders 407).
- hardened tree: sim 0.1654 → ext 0.3398.
- Control (unmodified): N2 fusion 0.9535 → 0.8878 (holds).


## 2018

### E vs N4-adaptive vs random — detection (invalid counted as detected), @200q

| level | E (s5) | E (N2 s5–9 mean±std) | N4 adaptive | N4 random |
|---|---|---|---|---|
| B_1_99 | 0.9863 | 0.870±0.190 | 1.0 | 0.8499 |
| B_type_only | 0.6716 | 0.724±0.212 | 1.0 | 0.7009 |
| B_x2 | 0.9873 | — | 1.0 | 0.835 |
| B_x4 | 0.8983 | — | 1.0 | 0.8768 |
| A_X50 | 0.6833 | — | 1.0 | 0.8076 |
| A_X100 | 0.6823 | — | 1.0 | 0.8061 |
| A_X200 | 0.6823 | — | 1.0 | 0.8068 |

E @ envelope 1–99, **1000 queries**, N2 seeds mean±std: **0.782±0.270** (min 0.4536, max 0.9912).

Gate (E<0.90 @1–99): **True** → N5b runs.

**Functional check (s5, 1–99, n=14):** type-prob mean 0.705, all pass type-clf (share≥0.5 = 1.0), zero-forward-payload share 0.0.

### Joint-plausibility (kNN) — the decisive check

Real held-out flows pass: **0.9497** (calibration ~95%).

| level | E-evader joint-pass (mean±std) | fusion detection JOINT-GATED | per-seed pass |
|---|---|---|---|
| B_1_99 | 0.0058±0.0119 | 0.9996±0.0005 | [0.0, 0.0, 0.0, 0.027, 0.0021] |
| B_type_only | 0.0009±0.0013 | 0.9996±0.0005 | [0.0, 0.0, 0.0, 0.0028, 0.0017] |

→ E-evader joint-pass < 30% → **joint-in-loop branch for N5b**.

### Packet round-trip of E's evaders (synth v2 + Java CICFlowMeter, s5, 1–99)

Buildable 64.3% (n=14, aligned 9); within-tol all77 0.6681; tree-feats-all-agree 0.0 (fidelity caveat as in N1/M2).
- **N2 fusion**: sim 0.0 → ext 0.2222, **stay-evasive 0.7778** (sim-evaders 9).
- hardened tree: sim 0.0 → ext 0.2222.
- Control (unmodified): N2 fusion 0.999 → 0.9874 (holds).


## Reductions & caveats (not smoothed)

- n_base=1000 (stratified val attack). Seed-spread E runs: 1–99 and type-only on all 6 targets @200q; other 5 levels on N2_s5 only; 1000q on 6 targets @1–99 + one most-informative level for s5. Prefix bug (`impN4`→ case-sensitive replace) fixed to explicit `impN5`/`c18_n5`; cells reused, none recomputed.
- The packet round-trip shows E's evaders are **partly realizable and stay evasive (~0.76–0.78)** — so the envelope break is real at packet level; the mitigation is the joint-plausibility (global-realism) check, not packet physics.
- Joint-gated detection ≈1.0 depends on accepting the kNN check as the realism boundary; it is calibrated (95% real-flow pass) but, like the type/envelope proxies, is not proof of attack function.
- 2018 is much more robust to E than 2017 (E@1–99 0.87 vs 0.34; 14 evaders vs 969). Both still trip the <0.90 gate.