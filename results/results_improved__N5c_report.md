# Stage N5c report — pre-registered FROZEN test (E added to primary attackers)

Written for: project owner. One test read per dataset. Criteria written+SHA256-hashed BEFORE any test read. Final models = N5b-retrained tree+fusion (validation-only seed: 2017 seed 11, 2018 seed 10). Primary attackers = functionally-constrained H0/H2/CMA-ES(123) + E (envelope-native, joint in loop). Secondary, non-criterion = consistency-only CMA + E envelope-only. Test rows exclude the N3d sample.

DISCLOSURE: the test was read once per dataset for results, after an initial crash (a cell-caching bug that produced NO results — not a peek); criteria hashes, models, and seed selection were unchanged across the re-read. Prior test reads: 2017 (Step6/7 design, impF seed-42, N2 seed-5 at N3d); 2018 (c18_f seed-42, N2 seed-5 at N3d). First read for these N5b-retrained models.

## Result

### 2017 — seed 11, criteria SHA-256 d86ee261f55d6703ca694f48189a38ecdeca39c232e20506d06ffc3a3a59230b

clean 0.9319, benign FPR 0.0101

| criterion | value | pass |
|---|---|---|
| C1 worst-case primary detection >=0.90 | 0.9933 (H0 1.0, H2 0.9997, CMA 0.9997, **E+joint 0.9933**) | True |
| C2 drop from clean <=0.10 | -0.0614 | True |
| C3 benign FPR <=0.011 | 0.0101 | True |
| C4 no type <0.50 (n>=50) | none | True |

**ALL CRITERIA PASS: True** (failed: none)

SECONDARY (non-criterion): consistency-only CMA **0.0**, E envelope-only **0.4801**

### 2018 — seed 10, criteria SHA-256 9f8e44dee6ff4c100bda23bcd0a5b4b4ff96d9edf993880d845d24cbabfae040

clean 0.9986, benign FPR 0.0093

| criterion | value | pass |
|---|---|---|
| C1 worst-case primary detection >=0.90 | 1.0 (H0 1.0, H2 1.0, CMA 1.0, **E+joint 1.0**) | True |
| C2 drop from clean <=0.10 | -0.0014 | True |
| C3 benign FPR <=0.011 | 0.0093 | True |
| C4 no type <0.50 (n>=50) | none | True |

**ALL CRITERIA PASS: True** (failed: none)

SECONDARY (non-criterion): consistency-only CMA **0.6364**, E envelope-only **0.9257**

## Verdict & honest caveats

- Under the realistic threat model (primary = functionally-constrained attackers + E with the joint-plausibility check), the N5b-retrained defence PASSES the pre-registered test on BOTH datasets (2017 worst-case 0.993, 2018 1.000; drop <=0; FPR ~1%; no weak type).
- CRITICAL secondary finding: the CONSISTENCY-ONLY attacker (ExtBuilder, no functional constraint) FULLY evades on 2017 TEST (detection 0.000) and partially on 2018 (0.636). This is a real, separate vulnerability NOT covered by the primary criteria and NOT fixed by E-retraining. E envelope-only also still evades substantially (2017 0.480, 2018 0.926) but those flows are globally implausible (0% joint-pass in N5a).
- So the defence's test PASS is conditional on accepting (a) the functional constraint (type+envelope) and (b) the global kNN joint-plausibility as the threat-model boundary. A consistency-only attacker that ignores those and emits functionally-invalid flows still defeats the 2017 fusion entirely.
- Negative drops are an artifact: constrained/joint attackers count unbuildable-as-valid flows as detected, lifting detection above clean.