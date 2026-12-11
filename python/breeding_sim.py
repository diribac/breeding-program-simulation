"""
breeding_sim.py - a small, readable simulator of an inbred-line breeding program
================================================================================
Everything a breeding-scheme simulation needs, written out in numpy:

  * a genome: 10 chromosomes of 1.5 Morgans (roughly sorghum's genetic map)
  * founders with realistic linkage disequilibrium, made by random mating a
    historical population for many generations
  * meiosis with crossovers (Haldane map: crossover counts are Poisson)
  * doubled-haploid (DH) lines from biparental crosses of inbred parents
  * an additive trait controlled by 1,000 QTL
  * field trials with stage-specific heritability and random trial effects
  * genomic prediction: rrBLUP / GBLUP fitted by REML
  * a breeding pipeline (crossing -> DH -> headrow -> PYT -> AYT -> EYT -> variety)
    that can be run under different selection strategies

Lines are fully inbred, so each line is stored as a single haplotype (0/1 per site).
This is a teaching model inspired by AlphaSimR (Gaynor et al. 2021) and by the
conventional vs genomic-selection comparisons of Gaynor et al. (2017, Crop Science).
"""

import numpy as np
from scipy.optimize import minimize_scalar

N_CHR = 10
CHR_LEN = 1.5                 # Morgans per chromosome
N_QTL_PER_CHR = 100
N_SNP_PER_CHR = 200

# ---- Program design (per year) ---------------------------------------------------
N_PARENTS = 40                # crossing block
N_CROSSES = 60
N_DH_PER_CROSS = 15           # 900 DH lines per year
N_PYT = 300                   # preliminary yield trial: 1 location
N_AYT = 60                    # advanced yield trial: 4 locations
N_EYT = 15                    # elite yield trial: 10 locations
FAMILY_CAP = 2                # max parents per family in the "RCGS + family cap" scenario

# Plot error variances give these entry-mean heritabilities in the founders
# (founder genetic variance = 1):  h2 = 1 / (1 + error variance)
ERROR_VAR = {"headrow": 9.0, "PYT": 7 / 3, "AYT": 1.0, "EYT": 3 / 7}   # h2 = 0.1, 0.3, 0.5, 0.7
TRIAL_SD = 1.0                # random effect of each trial (year x stage); shifts all entries
GS_TRAINING_YEARS = 3         # all yield-trial data (PYT, AYT, EYT) from the last 3 years train the model

SCENARIOS = {
    "PS": "Phenotypic selection (conventional)",
    "GS": "Genomic selection in the same pipeline",
    "RCGS": "Rapid-cycle genomic selection",
    "RCGS_cap": "Rapid-cycle GS, max 2 parents per family",
}


# =============================================================================
# Genome and meiosis
# =============================================================================
def meiosis(rng, hap_a, hap_b, chr_bounds, pos):
    """One recombinant gamete from each pair of haplotypes (rows of hap_a and hap_b)."""
    n = hap_a.shape[0]
    out = np.empty_like(hap_a)
    for start, end in chr_bounds:
        p = pos[start:end]
        k = rng.poisson(CHR_LEN, n)                        # number of crossovers per gamete
        kmax = max(int(k.max()), 1)
        xo = rng.uniform(0, CHR_LEN, (n, kmax))
        xo[np.arange(kmax)[None, :] >= k[:, None]] = np.inf
        parity = (xo[:, :, None] < p[None, None, :]).sum(axis=1) & 1   # odd number of crossovers before a site?
        from_b = (parity ^ rng.integers(0, 2, n)[:, None]).astype(bool)
        out[:, start:end] = np.where(from_b, hap_b[:, start:end], hap_a[:, start:end])
    return out


class Genome:
    """Founders, genetic map, QTL and SNP positions, QTL effects."""

    def __init__(self, rng, n_founders=50, sites_per_chr=600, ne=100, generations=60):
        chr_of = np.repeat(np.arange(N_CHR), sites_per_chr)
        pos = np.concatenate([np.sort(rng.uniform(0, CHR_LEN, sites_per_chr)) for _ in range(N_CHR)])
        bounds = [(c * sites_per_chr, (c + 1) * sites_per_chr) for c in range(N_CHR)]

        # Historical population: random mating with effective size `ne` builds LD by drift
        p0 = rng.uniform(0.05, 0.95, chr_of.size)
        haps = (rng.random((2 * ne, chr_of.size)) < p0).astype(np.int8)
        for _ in range(generations):
            par = rng.integers(0, ne, 2 * ne)                 # each new haplotype = a gamete of a random plant
            haps = meiosis(rng, haps[2 * par], haps[2 * par + 1], bounds, pos)
        ind = rng.integers(0, ne, n_founders)
        founders = meiosis(rng, haps[2 * ind], haps[2 * ind + 1], bounds, pos)   # DH lines from the population

        # Choose QTL and SNP markers among sites that segregate in the founders
        freq = founders.mean(axis=0)
        maf = np.minimum(freq, 1 - freq)
        keep_q, keep_s = [], []
        for c in range(N_CHR):
            idx = np.arange(*bounds[c])
            poly = idx[maf[idx] > 0]
            q = rng.choice(poly, N_QTL_PER_CHR, replace=False)
            rest = np.setdiff1d(idx[maf[idx] >= 0.05], q)
            s = rng.choice(rest, N_SNP_PER_CHR, replace=False)
            keep_q.append(q); keep_s.append(s)
        keep = np.sort(np.concatenate(keep_q + keep_s))
        self.founders = founders[:, keep]
        self.pos = pos[keep]
        self.chr_of = chr_of[keep]
        ends = np.cumsum(np.bincount(self.chr_of, minlength=N_CHR))
        self.bounds = list(zip(np.r_[0, ends[:-1]], ends))
        is_qtl = np.isin(keep, np.concatenate(keep_q))
        self.qtl = np.flatnonzero(is_qtl)
        self.snp = np.flatnonzero(~is_qtl)

        # Additive QTL effects scaled to genetic mean 0 and variance 1 in the founders
        eff = rng.normal(0, 1, self.qtl.size)
        g = self.founders[:, self.qtl] @ eff
        self.qtl_eff = eff / g.std()
        self.intercept = -(self.founders[:, self.qtl] @ self.qtl_eff).mean()

    def tbv(self, geno):
        """True genetic value of inbred lines."""
        return geno[:, self.qtl] @ self.qtl_eff + self.intercept

    def markers(self, geno):
        return geno[:, self.snp]

    def make_dh(self, rng, parents, pairs, n_per_cross):
        """DH lines from biparental crosses. Returns genotypes and family (cross) index."""
        a = np.repeat(pairs[:, 0], n_per_cross)
        b = np.repeat(pairs[:, 1], n_per_cross)
        geno = meiosis(rng, parents[a], parents[b], self.bounds, self.pos)
        return geno, np.repeat(np.arange(len(pairs)), n_per_cross)


# =============================================================================
# Genomic prediction: rrBLUP by REML (spectral decomposition, as in EMMA)
# =============================================================================
class RRBLUP:
    """y = X b + Z a + e,  a ~ N(0, s2a I).  Equivalent to GBLUP with G = ZZ'/m."""

    def fit(self, M, y, groups, rel_err):
        """rel_err: residual variance of each record relative to the others (known from the
        number of locations/reps of its trial). Records are weighted by 1/rel_err."""
        self.mu = M.mean(axis=0)
        s = 1 / np.sqrt(rel_err)
        Z = (M - self.mu) * s[:, None]
        n, m = Z.shape
        X = (groups[:, None] == np.unique(groups)[None, :]) * s[:, None]   # fixed effect of each trial
        y = y * s
        p = X.shape[1]
        d, U = np.linalg.eigh(Z @ Z.T / m)
        d = np.clip(d, 0, None)
        yt, Xt = U.T @ y, U.T @ X

        def gls(log_delta):
            w = 1 / (d + np.exp(log_delta))
            xwx = Xt.T @ (Xt * w[:, None])
            beta = np.linalg.solve(xwx, Xt.T @ (w * yt))
            r = yt - Xt @ beta
            return w, xwx, r

        def neg_reml(log_delta):
            w, xwx, r = gls(log_delta)
            s2 = (r * r * w).sum() / (n - p)
            return 0.5 * ((n - p) * np.log(s2) - np.log(w).sum() + np.linalg.slogdet(xwx)[1])

        opt = minimize_scalar(neg_reml, bounds=(-6, 8), method="bounded")
        w, _, r = gls(opt.x)
        self.delta = float(np.exp(opt.x))                       # s2e / s2g
        self.effects = Z.T @ (U @ (w * r)) / m                  # marker effects
        return self

    def predict(self, M):
        return (M - self.mu) @ self.effects


# =============================================================================
# The breeding program
# =============================================================================
def top(score, n):
    return np.argsort(-score, kind="stable")[:n]


def top_with_cap(score, family, n, cap):
    chosen, count = [], {}
    for i in np.argsort(-score, kind="stable"):
        if count.get(family[i], 0) < cap:
            chosen.append(i); count[family[i]] = count.get(family[i], 0) + 1
            if len(chosen) == n:
                break
    return np.array(chosen)


class Cohort:
    """A set of lines in one stage and year: genotypes, true values, records."""

    def __init__(self, geno, tbv, family=None):
        self.geno, self.tbv = geno, tbv
        self.family = family if family is not None else np.zeros(len(tbv), int)
        self.pheno = None
        self.gebv = None

    def subset(self, idx):
        return Cohort(self.geno[idx], self.tbv[idx], self.family[idx])


class BreedingProgram:
    def __init__(self, genome, rng):
        self.g = genome
        self.rng = rng
        self.parents = genome.founders[rng.choice(len(genome.founders), N_PARENTS, replace=False)]
        self.dh = self.pyt = self.ayt = self.eyt = None
        self.train_history = []               # (year, geno, pheno, trial id, relative error) for GS training
        self.model = None
        self.family_counter = 0
        self.year = 0
        self.variety_tbv = np.nan

    def trial(self, cohort, stage):
        cohort.pheno = (cohort.tbv + self.rng.normal(0, TRIAL_SD)
                        + self.rng.normal(0, np.sqrt(ERROR_VAR[stage]), cohort.tbv.size))
        if stage != "headrow":                                 # yield-trial records are kept for GS training
            n_trials = 1 + len(self.train_history)
            self.train_history.append((self.year, self.g.markers(cohort.geno), cohort.pheno,
                                       np.full(cohort.tbv.size, n_trials),
                                       np.full(cohort.tbv.size, ERROR_VAR[stage] / ERROR_VAR["PYT"])))
            self.train_history = [h for h in self.train_history if h[0] > self.year - GS_TRAINING_YEARS]

    def advance_pipeline(self, scenario):
        """Field stages of one year (the product pipeline runs the same way in every scenario,
        except how DH lines are chosen for the PYT)."""
        self.year += 1
        rng = self.rng
        if self.ayt is not None:                               # AYT(t-1) -> EYT(t) -> variety
            self.eyt = self.ayt.subset(top(self.ayt.pheno, N_EYT))
            self.trial(self.eyt, "EYT")
            self.variety_tbv = self.eyt.tbv[np.argmax(self.eyt.pheno)]
        if self.pyt is not None:                               # PYT(t-1) -> AYT(t)
            self.ayt = self.pyt.subset(top(self.pyt.pheno, N_AYT))
            self.trial(self.ayt, "AYT")
        if self.dh is not None:                                # DH(t-1) -> PYT(t)
            score = self.dh.gebv if scenario != "PS" else self.dh.pheno
            self.pyt = self.dh.subset(top(score, N_PYT))
            self.trial(self.pyt, "PYT")

        # New DH lines from last year's crossing block
        n = len(self.parents)
        pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n)])
        pairs = pairs[rng.choice(len(pairs), N_CROSSES, replace=False)]
        geno, fam = self.g.make_dh(rng, self.parents, pairs, N_DH_PER_CROSS)
        self.dh = Cohort(geno, self.g.tbv(geno), fam + self.family_counter)
        self.family_counter += N_CROSSES
        self.trial(self.dh, "headrow")                         # visual selection in headrows

    def select_parents(self, scenario):
        """End of year: (re)train the genomic model and choose next year's crossing block."""
        if scenario != "PS" and self.train_history:
            h = self.train_history
            self.model = RRBLUP().fit(np.vstack([x[1] for x in h]).astype(float), np.concatenate([x[2] for x in h]),
                                      np.concatenate([x[3] for x in h]), np.concatenate([x[4] for x in h]))
            for c in (self.dh, self.ayt, self.eyt):
                if c is not None:
                    c.gebv = self.model.predict(self.g.markers(c.geno).astype(float))

        if scenario in ("RCGS", "RCGS_cap"):                   # parents straight from this year's DH lines
            if scenario == "RCGS":
                idx = top(self.dh.gebv, N_PARENTS)
            else:
                idx = top_with_cap(self.dh.gebv, self.dh.family, N_PARENTS, FAMILY_CAP)
            self.parents = self.dh.geno[idx]
        elif self.ayt is not None:                             # parents from advanced trials
            pool = [self.ayt] + ([self.eyt] if self.eyt is not None else [])
            geno = np.vstack([c.geno for c in pool])
            if scenario == "PS":                               # phenotype as deviation from its trial mean
                score = np.concatenate([c.pheno - c.pheno.mean() for c in pool])
            else:
                score = np.concatenate([c.gebv for c in pool])
            self.parents = geno[top(score, N_PARENTS)]

    def record(self, scenario):
        dh = self.dh
        crit = dh.gebv if scenario != "PS" else dh.pheno
        f = dh.geno.mean(axis=0)
        return {
            "year": self.year,
            "scenario": scenario,
            "dh_mean": dh.tbv.mean(),
            "dh_genetic_var": dh.tbv.var(),
            "dh_selection_accuracy": np.corrcoef(crit, dh.tbv)[0, 1],
            "parent_mean": self.g.tbv(self.parents).mean(),
            "variety_value": self.variety_tbv,
            "qtl_segregating_pct": 100 * np.mean((f[self.g.qtl] > 0) & (f[self.g.qtl] < 1)),
            "snp_diversity_2pq": np.mean(2 * f[self.g.snp] * (1 - f[self.g.snp])),
        }
