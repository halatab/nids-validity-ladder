# Stage N5b report — retraining against the envelope-native attacker E

Written for: project owner. Validation/train rows only. Branch: joint-in-loop (both datasets had <30% E-evader joint-plausibility in N5a). Models: hardened tree+fusion retrained on A2 + E+joint-harvested evaders (design seeds 42,1-4, 2 rounds, 6000 train rows/cell), fresh eval seeds 10-14. Hashes saved before eval.

## Result (mean±std over seeds 10-14)

### 2017 — clean 0.840±0.149, FPR 0.0097

| attacker | detection mean±std | drop from clean | fail (>0.10) |
|---|---|---|---|
| E_env_1_99_q200 | 0.506±0.055 | +0.334 | YES |
| E_joint_1_99_q200 | 0.985±0.016 | -0.144 | no |
| E_env_1_99_q1000 | 0.396±0.090 | +0.444 | YES |
| E_joint_1_99_q1000 | 0.942±0.019 | -0.102 | no |
| E_env_type_only_q200 | 0.607±0.127 | +0.233 | YES |
| E_joint_type_only_q200 | 0.996±0.001 | -0.156 | no |
| E_env_type_only_q1000 | 0.516±0.129 | +0.324 | YES |
| E_joint_type_only_q1000 | 0.977±0.007 | -0.137 | no |
| consistency_CMA_q200 | 0.044±0.059 | +0.797 | YES |
| N4_adaptive_q200 | 1.000±0.000 | -0.160 | no |
| random_q64 | 0.714±0.053 | +0.127 | YES |

### 2018 — clean 0.995±0.000, FPR 0.0092

| attacker | detection mean±std | drop from clean | fail (>0.10) |
|---|---|---|---|
| E_env_1_99_q200 | 0.834±0.088 | +0.161 | YES |
| E_joint_1_99_q200 | 1.000±0.000 | -0.005 | no |
| E_env_1_99_q1000 | 0.720±0.170 | +0.275 | YES |
| E_joint_1_99_q1000 | 0.999±0.001 | -0.004 | no |
| E_env_type_only_q200 | 0.514±0.030 | +0.481 | YES |
| E_joint_type_only_q200 | 1.000±0.000 | -0.005 | no |
| E_env_type_only_q1000 | 0.329±0.110 | +0.666 | YES |
| E_joint_type_only_q1000 | 0.999±0.000 | -0.004 | no |
| consistency_CMA_q200 | 0.594±0.074 | +0.402 | YES |
| N4_adaptive_q200 | 1.000±0.000 | -0.005 | no |
| random_q64 | 0.966±0.019 | +0.029 | no |

## Read-out & caveats

- Under the realistic threat model (E+joint = envelope AND global kNN plausibility), the E-retrained defence HOLDS, no failures: 2017 ~0.94-0.99, 2018 ~1.0.
- E envelope-only still breaks it (2017 ->0.40, 2018 ->0.33-0.72), but those evaders are globally implausible (0% joint-pass in N5a); the joint check closes them.
- COST: on 2017, retraining on ~29k E evaders dropped clean detection to 0.840±0.149 (from ~0.96) with high seed variance; negative 'drops' are because clean sits below the constrained-detection value.
- The consistency-only attacker remains a SEPARATE vulnerability E-retraining does not fix (2017 fully evades 0.04, 2018 partially 0.59). FPR ~1% both.
- Failure criterion = drop from clean to E+joint > 0.10: NOT triggered on either dataset.