"""Stage N5 envelope-native attacker 'E'. Searches DIRECTLY in the constrained space: each
attack-defining feature = lo + u*(hi-lo), u in [0,1], [lo,hi] from the envelope (Knob B) or the
per-flow bound (Knob A). Build applies extended repair + the TCP-window rule; the type classifier +
envelope/bound + extended validity define validity. Invalid candidate -> large penalty (not discarded).
Seed from 50 random valid samples, refine with separable CMA-ES in u-space. Reuses stageN4_common."""
import os, sys
import numpy as np
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE)
import stageN4_common as K
import stageN as N
import impV_validity as V
import he_attackers as HE


def build_joint(c, knn=5, seed=42, ref_max=500, batch=500):
    """Per-type kNN joint-plausibility predicate (same as stageN5a_joint): standardise on real TRAIN
    flows of the type, distance = mean dist to k nearest TRAIN flows; pass if below 95th pct of that
    distance for real HELD-OUT flows of the type. Returns joint_pass(flows, labels)->bool mask.
    Memory-safe: per-type reference capped at ref_max (deterministic subsample) and queries batched."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import NearestNeighbors
    Xtr, Xte, ytr, yte = train_test_split(c.att_s, c.att_lab, test_size=0.3, random_state=seed, stratify=c.att_lab)
    rng = np.random.default_rng(seed)
    scaler, nn, thr95 = {}, {}, {}
    def knn_mean(nbr, Xq):  # batched mean-dist to k NN
        out = np.empty(len(Xq))
        for i in range(0, len(Xq), batch):
            out[i:i + batch] = nbr.kneighbors(Xq[i:i + batch])[0].mean(1)
        return out
    for t in sorted(set(ytr)):
        Xt = Xtr[ytr == t]
        if len(Xt) < knn + 1: continue
        if len(Xt) > ref_max: Xt = Xt[rng.choice(len(Xt), ref_max, replace=False)]
        sc = StandardScaler().fit(Xt); nbr = NearestNeighbors(n_neighbors=knn, algorithm="brute").fit(sc.transform(Xt))
        scaler[t] = sc; nn[t] = nbr
        He = Xte[yte == t]
        thr95[t] = float(np.percentile(knn_mean(nbr, sc.transform(He)), 95)) if len(He) else np.inf

    def joint_pass(flows, labels):
        out = np.zeros(len(labels), bool)
        for t in set(labels):
            m = labels == t
            if t not in nn: out[m] = False; continue
            out[m] = knn_mean(nn[t], scaler[t].transform(c.san(flows[m]))) < thr95[t]
        return out
    return joint_pass


class EnvBuilder:
    """D == u (N,k) in [0,1]. build(u): write defining feats = lo+u*(hi-lo) into base, extended
    repair, clip TCP windows into per-row bounds. clamp: clip u to [0,1]."""
    def __init__(self, c, base, labels, idx, lo, hi, win_lo, win_hi):
        self.c = c; self.base = base; self.labels = labels
        self.idx = idx.astype(int); self.lo = lo; self.hi = hi
        self.N = len(base); self.k = idx.shape[1]
        self.WFi = c.I[V.WF]; self.WBi = c.I[V.WB]
        self.win_lo = win_lo; self.win_hi = win_hi
        self.init_u = None

    def init_D(self):
        return (self.init_u.copy() if self.init_u is not None else np.full((self.N, self.k), 0.5))

    def clamp(self, D, budget):
        return np.clip(D, 0.0, 1.0)

    def build(self, D, budget):
        u = np.clip(D, 0.0, 1.0)
        flow = self.base.copy()
        vals = self.lo + u * (self.hi - self.lo)
        np.put_along_axis(flow, self.idx, vals, axis=1)
        flow = N.repair_ext(flow, self.c.I)                     # consistency projection
        flow[:, self.WFi] = np.clip(flow[:, self.WFi], self.win_lo[:, 0], self.win_hi[:, 0])
        flow[:, self.WBi] = np.clip(flow[:, self.WBi], self.win_lo[:, 1], self.win_hi[:, 1])
        return flow


def make_envbuilder(c, base, labels, knob, level):
    """idx/lo/hi per row for the chosen level. Knob B -> defining-feature envelope (or global range
    for type_only). Knob A -> per-row top-5 within +/-X of the flow's own original value."""
    N_ = len(base)
    # per-row window bounds (TCP-window rule), same as N4 make_builder
    if c.ds == "2017":
        btr = c.rs("benign_train", V.TCP_FLAGS + [V.WF, V.WB, V.PF, V.PB]).to_numpy("float64")
        Itr = {x: i for i, x in enumerate(V.TCP_FLAGS + [V.WF, V.WB, V.PF, V.PB])}
        tcp_tr = (btr[:, [Itr[f] for f in V.TCP_FLAGS]] > 0).any(1); tcp_lo = np.zeros(2); tcp_hi = np.zeros(2)
        for kk, (ww, pp) in enumerate(((V.WF, V.PF), (V.WB, V.PB))):
            sel = tcp_tr & (btr[:, Itr[pp]] > 0); v = btr[sel, Itr[ww]]; tcp_lo[kk] = v.min(); tcp_hi[kk] = v.max()
        benign_lo = np.array([-1.0, -1.0]); benign_hi = tcp_hi.copy()
    else:
        tcp_lo, tcp_hi, _p5, benign_lo, benign_hi = c._C.benign_window_ranges(c.cols, c.I)
    wlr, whr = V.per_row_window_bounds(base, c.I, tcp_lo, tcp_hi, benign_lo, benign_hi)
    if knob == "A":
        idx, lo, hi = K.build_perflow(c, base, labels, level)            # (N,5)
    else:
        defI = np.array(c.DEFI)
        idx = np.tile(defI, (N_, 1))
        if level == "type_only":
            lo = np.vstack([c.globrange[l][0] for l in labels]); hi = np.vstack([c.globrange[l][1] for l in labels])
        else:
            lo = np.vstack([c.env[level][l][0] for l in labels]); hi = np.vstack([c.env[level][l][1] for l in labels])
    return EnvBuilder(c, base, labels, idx, lo, hi, wlr, whr)


def penalty_scorer_fn(score_fn, validate):
    """score = score_fn(raw) if valid else 2.0 (invalid counted worse than any valid flow)."""
    def sc(raw):
        f = np.asarray(score_fn(raw), float)
        ok = validate(raw)
        out = f.copy(); out[~ok] = 2.0
        return out
    return sc


def penalty_scorer(c, s3, fusion, thr, validate):
    return penalty_scorer_fn(lambda raw: K.fuse_score_for(c, s3, fusion, raw), validate)


def e_search_fn(c, score_fn, builder, validate, budget, seed, label, log=True):
    """Generic: 50 random valid seeds (per-row best by penalty score) then CMA-ES in u-space."""
    rng = np.random.default_rng(seed)
    N_, k = builder.N, builder.k
    sc = penalty_scorer_fn(score_fn, validate)
    best_u = np.full((N_, k), 0.5); best_s = np.full(N_, np.inf)
    for _ in range(50):
        u = rng.random((N_, k)); s = sc(builder.build(u, 0.0))
        b = s < best_s; best_u[b] = u[b]; best_s[b] = s[b]
    builder.init_u = best_u
    fin = HE.cma_search(c.det, sc, builder, 0.0, label, max(1, budget - 50), seed=seed, log=log)
    return fin


def e_search(c, s3, fusion, thr, builder, validate, budget, seed, label, log=True):
    return e_search_fn(c, lambda raw: K.fuse_score_for(c, s3, fusion, raw), builder, validate, budget, seed, label, log=log)
