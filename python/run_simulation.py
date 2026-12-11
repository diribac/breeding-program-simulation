"""
run_simulation.py - compare breeding strategies over 20 years
=============================================================
1. Build founders with realistic LD and a 1,000-QTL additive trait.
2. Burn-in: run a conventional (phenotypic selection) program for 10 years.
3. From the same burn-in, run four strategies for 20 more years:
     PS        phenotypic selection: headrow -> PYT -> AYT -> EYT; parents from AYT/EYT
     GS        same pipeline, but DH lines enter the PYT on genomic prediction and
               parents are chosen on GEBV
     RCGS      rapid-cycle GS: next year's parents are the best DH lines on GEBV
               (1-year breeding cycle instead of ~3 years)
     RCGS_cap  rapid-cycle GS, but at most 2 parents per family to slow the loss of diversity
4. Repeat everything 10 times and summarise genetic gain, genetic variance,
   selection accuracy and diversity.

Data are simulated. Run from the project folder:
    python python/run_simulation.py               # 10 replicates (about 5 minutes)
    python python/run_simulation.py --reps 2      # quick test
"""

import argparse
import copy
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import breeding_sim as bs

SEED = 20261211
BURN_IN_YEARS = 10
FUTURE_YEARS = 20
COLORS = {"PS": "#4D4D4D", "GS": "#2166AC", "RCGS": "#B2182B", "RCGS_cap": "#E08214"}


def run_replicate(rep):
    rng = np.random.default_rng([SEED, rep])
    genome = bs.Genome(rng)
    prog = bs.BreedingProgram(genome, rng)
    rows = []
    for _ in range(BURN_IN_YEARS):                        # shared burn-in with phenotypic selection
        prog.advance_pipeline("PS")
        prog.select_parents("PS")
        rows.append(dict(prog.record("PS"), scenario="Burn-in"))

    for k, scen in enumerate(bs.SCENARIOS):
        p = copy.deepcopy(prog)
        p.rng = np.random.default_rng([SEED, rep, 100 + k])
        p.select_parents(scen)                            # start the strategy at the end of the burn-in
        for _ in range(FUTURE_YEARS):
            p.advance_pipeline(scen)
            p.select_parents(scen)
            rows.append(p.record(scen))
    out = pd.DataFrame(rows)
    out.insert(0, "rep", rep + 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    t0 = time.time()
    res = []
    for r in range(args.reps):
        res.append(run_replicate(r))
        print(f"replicate {r + 1}/{args.reps} done ({time.time() - t0:.0f} s)", flush=True)
    res = pd.concat(res, ignore_index=True)

    # Express everything relative to the end of the burn-in in each replicate
    base = res[(res.scenario == "Burn-in") & (res.year == BURN_IN_YEARS)].set_index("rep")
    res["gain_since_burn_in"] = res.dh_mean - res.rep.map(base.dh_mean)
    res["genetic_sd"] = np.sqrt(res.dh_genetic_var)
    num = res.select_dtypes("number").columns
    res[num] = res[num].round(5)
    res.to_csv("results/yearly_results.csv", index=False)

    # ---- Summary over the 20 years after the burn-in -------------------------------
    fut = res[res.scenario != "Burn-in"]
    last = fut[fut.year == BURN_IN_YEARS + FUTURE_YEARS]
    curves = fut.groupby(["scenario", "year"]).gain_since_burn_in.mean()
    ps_final = curves.loc["PS"].iloc[-1]
    rows = []
    for scen, label in bs.SCENARIOS.items():
        f = fut[fut.scenario == scen].pivot(index="rep", columns="year", values="dh_mean")
        l = last[last.scenario == scen].set_index("rep")
        mid = BURN_IN_YEARS + FUTURE_YEARS // 2
        c = curves.loc[scen]
        rows.append({
            "scenario": scen, "description": label,
            "gain_years_1_10": (f[mid] - base.dh_mean).mean(),
            "gain_years_11_20": (f[BURN_IN_YEARS + FUTURE_YEARS] - f[mid]).mean(),
            "gain_after_20_years": l.gain_since_burn_in.mean(),
            "gain_after_20_years_se": l.gain_since_burn_in.std() / np.sqrt(len(l)),
            "variety_gain_after_20_years": (l.variety_value - base.variety_value).mean(),
            "years_to_match_PS_20yr_gain": int(c.index[np.argmax(c.values >= ps_final)] - BURN_IN_YEARS)
                                           if (c.values >= ps_final).any() else np.nan,
            "genetic_variance_retained_pct": 100 * (l.dh_genetic_var / base.dh_genetic_var).mean(),
            "qtl_segregating_end_pct": l.qtl_segregating_pct.mean(),
            "dh_selection_accuracy_years_1_10": fut[(fut.scenario == scen) & (fut.year <= mid)].dh_selection_accuracy.mean(),
            "dh_selection_accuracy_years_11_20": fut[(fut.scenario == scen) & (fut.year > mid)].dh_selection_accuracy.mean(),
        })
    summ = pd.DataFrame(rows)
    num = summ.select_dtypes("number").columns
    summ[num] = summ[num].round(3)
    summ.to_csv("results/summary_by_scenario.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nSummary over 20 years (mean of", args.reps, "replicates; genetic SD units of the founders):")
    print(summ.drop(columns="description").to_string(index=False))

    # ---- Figures ----------------------------------------------------------------
    def band(ax, col, scale=1.0):
        burn = res[res.scenario == "Burn-in"].groupby("year")[col]
        m, se = burn.mean() * scale, burn.std() / np.sqrt(args.reps) * scale
        ax.plot(m.index, m, color="black", lw=1.5)
        for scen in bs.SCENARIOS:
            g = res[res.scenario == scen].groupby("year")[col]
            m2, se2 = g.mean() * scale, g.std() / np.sqrt(args.reps) * scale
            x = np.r_[BURN_IN_YEARS, m2.index]
            y = np.r_[m.iloc[-1], m2]
            e = np.r_[se.iloc[-1], se2]
            ax.plot(x, y, color=COLORS[scen], lw=2, label=bs.SCENARIOS[scen])
            ax.fill_between(x, y - 2 * e, y + 2 * e, color=COLORS[scen], alpha=0.15, lw=0)
        ax.axvspan(0.5, BURN_IN_YEARS, color="grey", alpha=0.08)
        ax.set_xlabel("Year")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    band(axes[0], "dh_mean")
    axes[0].set_ylabel("Mean genetic value of new DH lines\n(founder genetic SD units)")
    axes[0].set_title("Genetic gain")
    band(axes[1], "variety_value")
    axes[1].set_ylabel("Genetic value of released variety")
    axes[1].set_title("Released varieties (lag of ~4 years)")
    axes[0].text(1, axes[0].get_ylim()[1] * 0.92, "burn-in\n(phenotypic selection)", fontsize=9, color="grey", va="top")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.8))
    fig.suptitle(f"Breeding strategies compared (mean ± 2 SE of {args.reps} replicates)")
    fig.tight_layout()
    fig.savefig("figures/genetic_gain.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    band(axes[0], "dh_genetic_var")
    axes[0].set_ylabel("Genetic variance in new DH lines"); axes[0].set_title("Genetic variance")
    band(axes[1], "qtl_segregating_pct")
    axes[1].set_ylabel("QTL still segregating (%)"); axes[1].set_title("QTL lost to fixation")
    band(axes[2], "dh_selection_accuracy")
    axes[2].set_ylabel("cor(selection criterion, true value)")
    axes[2].set_title("Accuracy of DH-stage selection\n(headrow phenotype vs genomic prediction)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/variance_diversity_accuracy.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for scen in bs.SCENARIOS:
        g = res[res.scenario.isin(["Burn-in", scen]) & (res.year >= BURN_IN_YEARS)]
        g = g[~((g.scenario == "Burn-in") & (g.year > BURN_IN_YEARS))].groupby("year")[["genetic_sd", "gain_since_burn_in"]].mean()
        ax.plot(g.genetic_sd, g.gain_since_burn_in, "-o", ms=3, color=COLORS[scen], label=bs.SCENARIOS[scen])
    ax.invert_xaxis()
    ax.set_xlabel("Genetic SD in new DH lines (diversity left)  →  used up")
    ax.set_ylabel("Genetic gain since end of burn-in")
    ax.set_title("Turning genetic diversity into genetic gain")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/gain_vs_diversity.png", dpi=150)
    plt.close(fig)

    print(f"\nDone in {time.time() - t0:.0f} s. Results in results/, figures in figures/.")


if __name__ == "__main__":
    main()
