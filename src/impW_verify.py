"""Stage B10 (W1/W2/W3): verify the TCP-window rule is ACTUALLY enforced inside the search
used by Stage B9/D. VALIDATION ONLY; prefix impW_; reads no test split; modifies nothing.

Attacker builder = the Stage D attacker (RuleFullRelaxedBuilder, Level-1 seeded). Objective =
the undefended improved fusion (frozen imp + S3(b)) = the B9 V2 'improved_undef' setup, so the
sets are deterministically reproducible and detection is comparable to the known 0.2134 (+0%).

W1  rule-ON sets at +0% / +300%:
    (a) rows with Init_Win_bytes == -1 on a TCP flow with packets (must be 0 if enforced);
    (b) share of rows whose window values differ from the RULE-FREE sets (must be > 0);
    (c) rows whose evade/not-evade OUTCOME differs from rule-free, and the detection of each
        (so a bit-identical detection over differing sets is explicitly explained).
W2  mutation: disable the rule (TCP floor forced to -1); -1-on-TCP count must jump above 0.
W3  binding mutation: force TCP windows into [20000, 65535] inside the search (undefended
    fusion, +0%); detection must differ from the 0.2134 baseline (reported with a CI).
Verdict stored as a single line in impW_verdict.txt.
"""

import warnings

import numpy as np
import pandas as pd

from imp_common import OUT_DIR, SEED, read_split
import impR_relaxed as R
import impS_regression as S
import impV_validity as V

warnings.filterwarnings("ignore")

BUDGETS = (0.0, 3.0)
WF, WB, PF, PB = V.WF, V.WB, V.PF, V.PB
BASELINE_0 = 0.2134   # rule-ON / rule-free undefended-fusion detection at +0% (B9 V2)


def count_tcp_minus1(raw, I):
    tcp = V.tcp_evidence(raw, I)
    c = {}
    for name, (wcol, pcol) in (("fwd", (WF, PF)), ("bwd", (WB, PB))):
        c[name] = int((tcp & (raw[:, I[pcol]] > 0) & (raw[:, I[wcol]] == -1)).sum())
    c["total"] = c["fwd"] + c["bwd"]
    return c


def main():
    s = S.setup(); det = s["det"]; cols = s["columns"]; I = s["I"]; base = s["raw_feats"]
    n = len(base)
    thr = det.fusion_b["threshold"]                      # undefended improved fusion threshold
    scorer = lambda raw: det.improved_b(raw)

    # benign-TCP window range + global benign range
    btr = read_split("benign_train", V.TCP_FLAGS + [WF, WB, PF, PB]).to_numpy("float64")
    Itr = {c: i for i, c in enumerate(V.TCP_FLAGS + [WF, WB, PF, PB])}
    tcp_tr = (btr[:, [Itr[f] for f in V.TCP_FLAGS]] > 0).any(1)
    tcp_lo = np.zeros(2); tcp_hi = np.zeros(2)
    for k, (w, p) in enumerate(((WF, PF), (WB, PB))):
        sel = tcp_tr & (btr[:, Itr[p]] > 0); v = btr[sel, Itr[w]]
        tcp_lo[k] = v.min(); tcp_hi[k] = v.max()
    benign_lo = np.array([-1.0, -1.0]); benign_hi = tcp_hi.copy()

    mod_cols, lo_m, span_m, mod_lo_n, mod_hi_n, seed = S.level1_seed(base, cols, I)

    def rule_builder(tcp_lo_vec, tcp_hi_vec):
        wlo_row, whi_row = V.per_row_window_bounds(base, I, tcp_lo_vec, tcp_hi_vec, benign_lo, benign_hi)
        return V.RuleFullRelaxedBuilder(base, cols, I, lo_m, span_m, mod_cols, mod_lo_n, mod_hi_n,
                                        s["wlo"], s["whi"], seed, win_lo_row=wlo_row, win_hi_row=whi_row)

    fb_on = rule_builder(np.array([0.0, 0.0]), tcp_hi)              # rule ON  (TCP floor 0)
    fb_mut = rule_builder(np.array([-1.0, -1.0]), tcp_hi)           # mutant: rule disabled (floor -1)
    fb_off = S.FullRelaxedBuilder(base, cols, I, lo_m, span_m, mod_cols, mod_lo_n, mod_hi_n,
                                  s["wlo"], s["whi"], seed)          # rule-free (global [-1, hi])

    w1, w2 = [], []
    for budget in BUDGETS:
        pct = int(budget * 100)
        print(f"=== attack rule-ON +{pct}% ===", flush=True)
        _, on = R.search(det, scorer, fb_on, budget, True, f"W_on+{pct}")
        print(f"=== attack rule-FREE +{pct}% ===", flush=True)
        _, off = R.search(det, scorer, fb_off, budget, True, f"W_off+{pct}")
        print(f"=== attack MUTANT (rule disabled) +{pct}% ===", flush=True)
        _, mut = R.search(det, scorer, fb_mut, budget, True, f"W_mut+{pct}")

        c_on = count_tcp_minus1(on, I); c_off = count_tcp_minus1(off, I); c_mut = count_tcp_minus1(mut, I)
        flags_on = det.improved_b(on) > thr
        flags_off = det.improved_b(off) > thr
        win_diff = (np.abs(on[:, I[WF]] - off[:, I[WF]]) > 1e-6) | (np.abs(on[:, I[WB]] - off[:, I[WB]]) > 1e-6)
        outcome_diff = int((flags_on != flags_off).sum())
        rule_viol_on = int(V.rule_violation(on, I, tcp_lo, tcp_hi).sum())

        w1.append({"budget_pct": pct, "rows": n,
                   "ruleON_tcp_win-1": c_on["total"], "ruleON_rule_violations": rule_viol_on,
                   "ruleFREE_tcp_win-1": c_off["total"],
                   "share_windows_differ": round(float(win_diff.mean()), 4),
                   "rows_outcome_differs": outcome_diff,
                   "detection_ruleON": round(float(flags_on.mean()), 4),
                   "detection_ruleFREE": round(float(flags_off.mean()), 4)})
        w2.append({"budget_pct": pct, "ruleON_tcp_win-1": c_on["total"], "MUTANT_tcp_win-1": c_mut["total"],
                   "mutation_detected": bool(c_mut["total"] > 0 and c_on["total"] == 0)})

    # ---- W3: binding mutation -- force TCP windows into [20000, 65535], undefended fusion +0% ----
    print("=== W3 binding: TCP windows forced to [20000,65535], +0% ===", flush=True)
    fb_hi = rule_builder(np.array([20000.0, 20000.0]), np.array([65535.0, 65535.0]))
    _, hiset = R.search(det, scorer, fb_hi, 0.0, True, "W3_highwin+0")
    flags_hi = det.improved_b(hiset) > thr
    det_hi = float(flags_hi.mean()); lo_hi, hi_hi = R.boot_ci(flags_hi)
    w3 = pd.DataFrame([{"test": "TCP_windows_in_[20000,65535]_+0%", "detection": round(det_hi, 4),
                        "ci_low": round(lo_hi, 4), "ci_high": round(hi_hi, 4),
                        "baseline_+0%": BASELINE_0, "differs_from_baseline": bool(abs(det_hi - BASELINE_0) > 1e-4)}])

    w1df = pd.DataFrame(w1); w2df = pd.DataFrame(w2)
    w1df.to_csv(OUT_DIR / "impW_w1_enforcement.csv", index=False)
    w2df.to_csv(OUT_DIR / "impW_w2_mutation.csv", index=False)
    w3.to_csv(OUT_DIR / "impW_w3_binding.csv", index=False)
    print("\n=== W1: rule enforcement (rule-ON vs rule-free) ===")
    print(w1df.to_string(index=False))
    print("\n=== W2: mutation test (disable rule -> -1 must reappear) ===")
    print(w2df.to_string(index=False))
    print("\n=== W3: binding mutation (high windows -> detection must move) ===")
    print(w3.to_string(index=False))

    enforced = bool((w1df["ruleON_tcp_win-1"] == 0).all() and (w1df["ruleON_rule_violations"] == 0).all())
    binds = bool((w1df["share_windows_differ"] > 0).all())
    mutation_ok = bool(w2df["mutation_detected"].all())
    w3_ok = bool(w3["differs_from_baseline"].iloc[0])
    verified = enforced and binds and mutation_ok and w3_ok
    verdict = (f"W-VERDICT rule_verified_enforced={verified} | enforced(no -1 & no violations)={enforced} "
               f"| rule_binds(windows differ)={binds} | mutation_reappears_-1={mutation_ok} "
               f"| binding_highwin_detection={det_hi:.4f} (baseline {BASELINE_0}, differs={w3_ok})")
    (OUT_DIR / "impW_verdict.txt").write_text(verdict + "\n")
    print("\n" + verdict)


if __name__ == "__main__":
    main()
