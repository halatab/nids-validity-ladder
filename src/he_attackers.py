"""Stage E shared attacker engine (dataset-agnostic; operates on numpy + a detector object).

Two attackers that were NOT used to build the augmented defence:
  H1  window-sparse : the rule-respecting full-relaxed attacker (RuleFullRelaxedBuilder)
                      whose Init_Win_bytes values are confined to the region the
                      edge-weighted augmentation covered SPARSELY. Same Gaussian hill-climb
                      search as the original attacker (impR.search), 200 q/row.
  H2  differential  : the same relaxed feature set + rule, but the Gaussian hill-climb is
     evolution       replaced by a per-row vectorised differential-evolution search
                      (rand/1/bin). A "query" = one batch scorer evaluation (same accounting
                      as the hill-climb). Budgets 200 and 1,000 q/row.

Sparse region is determined EMPIRICALLY from the augmentation window values (see
determine_sparse_band): the edge-weighting piles aug mass at the floor / 0 / (0, p5];
the high-value band is under-covered, so that is where H1 probes whether the trees
generalise to window values they rarely saw.
"""
import time

import numpy as np

import impV_validity as V

WF, WB, PF, PB = V.WF, V.WB, V.PF, V.PB
WINDOWS_LOCAL = [WF, WB]


# --------------------------------------------------------------------- sparse region
def determine_sparse_band(aug_vals_by_win, pct=75, K=50):
    """aug_vals_by_win: list of two 1-D arrays (fwd, bwd) of augmentation Init_Win values.

    The edge-weighted augmentation piles mass at the floor / 0 / (0, p5]; above that a
    uniform component floors coverage at a flat, LOW density. So the augmentation covers
    the LOW end densely and the HIGH end sparsely. We designate the sparse band as the
    high-value region [P_pct, max] (upper quartile of aug window values by default) and
    REPORT the density contrast: the band's per-unit-value aug density vs the below-band
    density. A ratio << 1 confirms the band is genuinely under-covered.

    Returns (bands, report). bands[k] = (band_lo, band_hi) for window k.
    """
    bands = []; report = []
    for k, vals in enumerate(aug_vals_by_win):
        vals = np.asarray(vals, float)
        vmin, vmax = float(vals.min()), float(vals.max())
        band_lo = float(np.percentile(vals, pct)); band_hi = vmax
        in_band = (vals >= band_lo)
        mass_in = float(in_band.mean()); mass_below = float((vals < band_lo).mean())
        w_in = max(band_hi - band_lo, 1e-9); w_below = max(band_lo - vmin, 1e-9)
        dens_in = mass_in / w_in; dens_below = mass_below / w_below
        # coarse low/high per-bin density for context
        counts, edges = np.histogram(vals, bins=np.linspace(vmin, vmax, K + 1))
        d = counts / counts.sum()
        report.append({
            "window": WINDOWS_LOCAL[k],
            "value_min": round(vmin, 2), "value_max": round(vmax, 2),
            "band_lo": round(band_lo, 2), "band_hi": round(band_hi, 2),
            "band_value_width_frac": round(w_in / (vmax - vmin + 1e-9), 4),
            "aug_mass_in_band": round(mass_in, 5),
            "aug_mass_below_band": round(mass_below, 5),
            "density_ratio_band_over_below": round(dens_in / (dens_below + 1e-30), 5),
            "max_bin_density": round(float(d.max()), 5),
            "mean_band_bin_density": round(float(d[K * pct // 100:].mean()), 6),
        })
        bands.append((band_lo, band_hi))
    return bands, report


class SparseWindowRuleBuilder(V.RuleFullRelaxedBuilder):
    """RuleFullRelaxedBuilder whose window search dimension is confined to the sparse band
    [band_lo, band_hi] (per window), then clipped to each row's valid rule range so the
    TCP-window rule still holds. If a row's valid range does not reach the sparse band,
    clipping pins it to the valid bound (still rule-valid)."""

    def __init__(self, *a, sparse_bands=None, **k):
        self._sb = sparse_bands
        super().__init__(*a, **k)

    def init_D(self):
        # start windows at the LOW edge of the sparse band (within valid range)
        D = super().init_D()
        for k in range(2):
            blo, bhi = self._sb[k]
            lo = self._wlo_row[:, k]; hi = self._whi_row[:, k]
            target = np.clip(blo, lo, hi)
            span = np.where(bhi > blo, bhi - blo, 1.0)
            D[:, 45 + k] = np.clip((target - blo) / span, 0, 1)
        return D

    def build(self, D, budget):
        I = self.I
        r = self.base.copy()
        r[:, self.mod_j] = D[:, :43] * self.span_m + self.lo_m
        new_fwd = self.o_fwd_b * (1 + D[:, 43] * budget)
        new_bwd = self.o_bwd_b * (1 + D[:, 44] * budget)
        r[:, I["Total Length of Fwd Packets"]] = new_fwd; r[:, I["Subflow Fwd Bytes"]] = new_fwd
        r[:, I["Total Length of Bwd Packets"]] = new_bwd; r[:, I["Subflow Bwd Bytes"]] = new_bwd
        for k, w in enumerate(WINDOWS_LOCAL):
            blo, bhi = self._sb[k]
            lo = self._wlo_row[:, k]; hi = self._whi_row[:, k]
            val = blo + D[:, 45 + k] * (bhi - blo)       # within the sparse band
            r[:, I[w]] = np.clip(val, lo, hi)            # rule: stay in the valid range
        return V.R.repair_np(r, I)


# --------------------------------------------------------------------- H2: differential evolution
def de_search(det, scorer, builder, budget, label, queries, seed=42,
              NP=20, F=0.6, CR=0.9, log=True):
    """Per-row vectorised differential evolution (rand/1/bin). The attacker MINIMISES the
    detector score. A 'query' = one batch scorer evaluation (NP per generation + NP init).
    Returns final_raw for the best D found per row."""
    rng = np.random.default_rng(seed)
    base_D = builder.init_D()
    N, dim = base_D.shape
    lo_D = builder.clamp(np.full((N, dim), -1e9), budget)   # per-coord lower bound
    hi_D = builder.clamp(np.full((N, dim), 1e9), budget)    # per-coord upper bound

    def evaluate(D):
        return scorer(builder.build(D, budget))

    # ---- initialise population: member 0 = Level-1 seed; others = seed + broad noise ----
    pop = np.empty((NP, N, dim))
    pop[0] = base_D.copy()
    for i in range(1, NP):
        noise = rng.uniform(-1, 1, (N, dim)) * (hi_D - lo_D) * 0.5
        pop[i] = builder.clamp(base_D + noise, budget)
    pop_score = np.empty((NP, N))
    used = 0
    for i in range(NP):
        pop_score[i] = evaluate(pop[i]); used += 1
    best_idx = pop_score.argmin(0)
    best_D = np.take_along_axis(pop, best_idx[None, :, None], 0)[0].copy()
    best_s = pop_score.min(0).copy()

    t0 = time.perf_counter()
    gen = 0
    while used < queries:
        gen += 1
        for i in range(NP):
            if used >= queries:
                break
            # rand/1 mutation with per-row distinct donors
            a = rng.integers(0, NP, N); b = rng.integers(0, NP, N); c = rng.integers(0, NP, N)
            Da = np.take_along_axis(pop, a[None, :, None], 0)[0]
            Db = np.take_along_axis(pop, b[None, :, None], 0)[0]
            Dc = np.take_along_axis(pop, c[None, :, None], 0)[0]
            donor = Da + F * (Db - Dc)
            # binomial crossover from pop[i]
            cross = rng.random((N, dim)) < CR
            jrand = rng.integers(0, dim, N)
            cross[np.arange(N), jrand] = True
            trial = np.where(cross, donor, pop[i])
            trial = builder.clamp(trial, budget)
            s = evaluate(trial); used += 1
            better = s < pop_score[i]
            pop[i][better] = trial[better]; pop_score[i][better] = s[better]
            gb = s < best_s
            best_D[gb] = trial[gb]; best_s[gb] = s[gb]
        if log:
            print(f"    [{label} DE b={budget}] gen{gen} used{used}/{queries} "
                  f"mean {best_s.mean():.4f} {time.perf_counter()-t0:.0f}s", flush=True)
    return builder.build(best_D, budget)


# --------------------------------------------------------------------- H3: separable CMA-ES
def cma_search(det, scorer, builder, budget, label, queries, seed=123,
               lam=20, sigma0=0.3, log=True):
    """Per-row vectorised SEPARABLE CMA-ES (diagonal covariance; Ros & Hansen 2008).

    A genuinely different evolutionary search from H2 differential evolution: offspring are
    drawn from a Gaussian whose per-coordinate variance and global step-size are ADAPTED each
    generation (evolution paths), and the distribution mean is the WEIGHTED RECOMBINATION of
    the elite half -- not DE's donor-difference mutation + binomial crossover. Default seed is
    DIFFERENT from H2 (123 vs 42). The attacker MINIMISES the detector score. A 'query' = one
    batch scorer evaluation (lam offspring per generation). Same accounting as the hill-climb /
    DE, so budgets 200 and 1,000 are directly comparable. Returns final_raw for the best D/row.
    """
    rng = np.random.default_rng(seed)
    m = builder.init_D().copy()                       # (N, n) distribution mean = L1 seed
    N, n = m.shape
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w = w / w.sum()                                   # (mu,) positive recombination weights
    mu_eff = 1.0 / np.sum(w ** 2)
    c_sig = (mu_eff + 2) / (n + mu_eff + 5)
    d_sig = 1 + 2 * max(0.0, np.sqrt((mu_eff - 1) / (n + 1)) - 1) + c_sig
    c_c = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
    c_1 = 2 / ((n + 1.3) ** 2 + mu_eff)
    c_mu = min(1 - c_1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2) ** 2 + mu_eff))
    scale = (n + 2) / 3.0                             # sep-CMA: faster diagonal learning
    c_1 *= scale; c_mu *= scale
    s = c_1 + c_mu
    if s > 1:                                         # keep the convex combination valid
        c_1 /= s; c_mu /= s
    chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))

    sigma = np.full(N, float(sigma0))                # (N,)
    C = np.ones((N, n))                              # diagonal variances
    p_sig = np.zeros((N, n)); p_c = np.zeros((N, n))

    best_D = m.copy()
    best_s = scorer(builder.build(builder.clamp(m.copy(), budget), budget)).astype(float)
    used = 1
    t0 = time.perf_counter(); gen = 0
    while used < queries:
        gen += 1
        sqrtC = np.sqrt(C)
        Z = rng.standard_normal((lam, N, n))
        Xc = np.empty((lam, N, n)); S = np.empty((lam, N))
        for k in range(lam):
            if used >= queries:
                S = S[:k]; Xc = Xc[:k]; Z = Z[:k]; break
            xk = builder.clamp(m + sigma[:, None] * (sqrtC * Z[k]), budget)
            Xc[k] = xk
            S[k] = scorer(builder.build(xk, budget)); used += 1
        if len(S) < mu:                              # ran out of budget mid-generation
            imp = S.min(0) < best_s
            if imp.any():
                bidx = S.argmin(0)
                take = np.take_along_axis(Xc, bidx[None, :, None], 0)[0]
                best_D[imp] = take[imp]; best_s[imp] = S.min(0)[imp]
            break
        # realised steps from the actually-evaluated (clamped) offspring
        Y = (Xc - m[None]) / sigma[None, :, None]    # (k,N,n)
        order = np.argsort(S, axis=0)[:mu]           # (mu,N) elite, minimising score
        Ysel = np.take_along_axis(Y, order[:, :, None], 0)          # (mu,N,n)
        Zsel = np.take_along_axis(Z[:len(S)], order[:, :, None], 0)
        y_w = np.einsum("i,inj->nj", w, Ysel)        # (N,n)
        z_w = np.einsum("i,inj->nj", w, Zsel)
        m = builder.clamp(m + sigma[:, None] * y_w, budget)
        p_sig = (1 - c_sig) * p_sig + np.sqrt(c_sig * (2 - c_sig) * mu_eff) * z_w
        pn = np.linalg.norm(p_sig, axis=1)           # (N,)
        sigma = sigma * np.exp((c_sig / d_sig) * (pn / chiN - 1))
        sigma = np.clip(sigma, 1e-6, 10.0)
        hsig = (pn / np.sqrt(1 - (1 - c_sig) ** (2 * gen)) < (1.4 + 2 / (n + 1)) * chiN).astype(float)
        p_c = (1 - c_c) * p_c + hsig[:, None] * np.sqrt(c_c * (2 - c_c) * mu_eff) * y_w
        rank_mu = np.einsum("i,inj->nj", w, Ysel ** 2)
        dh = (1 - hsig) * c_c * (2 - c_c)
        C = (1 - c_1 - c_mu) * C + c_1 * (p_c ** 2 + dh[:, None] * C) + c_mu * rank_mu
        C = np.clip(C, 1e-12, None)
        # track best-so-far
        bidx = S.argmin(0); gmin = S.min(0)
        take = np.take_along_axis(Xc, bidx[None, :, None], 0)[0]
        imp = gmin < best_s
        best_D[imp] = take[imp]; best_s[imp] = gmin[imp]
        if log:
            print(f"    [{label} CMA b={budget}] gen{gen} used{used}/{queries} "
                  f"mean {best_s.mean():.4f} sig {sigma.mean():.3f} {time.perf_counter()-t0:.0f}s", flush=True)
    return builder.build(best_D, budget)


# --------------------------------------------------------------------- bootstrap
def boot_ci(flags, seed=42, n_boot=1000):
    rng = np.random.default_rng(seed); n = len(flags); f = flags.astype(float)
    m = np.array([f[rng.integers(n, size=n)].mean() for _ in range(n_boot)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_ci(a, b, seed=42, n_boot=1000):
    rng = np.random.default_rng(seed); a = a.astype(float); b = b.astype(float); n = len(a)
    d = np.array([(a[idx].mean() - b[idx].mean())
                  for idx in (rng.integers(n, size=n) for _ in range(n_boot))])
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
