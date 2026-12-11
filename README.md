# Breeding Program Simulation: Phenotypic vs Genomic Selection (Python)

[![Run breeding program simulation](https://github.com/diribac/breeding-program-simulation/actions/workflows/run-simulation.yml/badge.svg)](https://github.com/diribac/breeding-program-simulation/actions/workflows/run-simulation.yml)

A **stochastic simulation of a sorghum inbred-line breeding program** that asks a question every breeding program faces: *what happens to genetic gain and genetic diversity over 20 years if we switch from phenotypic selection to genomic selection, or shorten the breeding cycle with rapid-cycle genomic selection?*

Everything is written from scratch in numpy (genome, meiosis, doubled haploids, field trials, rrBLUP by REML), so the whole model can be read in one file. It is a teaching model in the spirit of [AlphaSimR](https://github.com/gaynorr/AlphaSimR) and of the conventional vs genomic selection comparison of Gaynor et al. (2017).

> **Note:** everything here is **simulated**. Absolute gains are larger than in real programs, which select many traits at once and face G×E. The comparison *between* strategies is the point.

---

## 🧬 The simulated world

| | |
|---|---|
| Genome | 10 chromosomes × 1.5 Morgans, crossovers by the Haldane map |
| Founders | 50 inbred lines from a historical population (Ne = 100, 60 generations of random mating, so markers are in realistic LD with QTL) |
| Trait | Grain yield, additive, controlled by 1,000 QTL; founder genetic variance = 1 |
| Markers | 2,000 SNPs (MAF ≥ 0.05), separate from the QTL |
| Replicates | 10 independent simulations; each strategy starts from the same 10-year burn-in of phenotypic selection |

**The product pipeline (every year, all strategies)**

```
crossing block (40 parents, 60 crosses)
  → 900 DH lines (headrow, visual: h² = 0.1)
  → 300 lines: preliminary yield trial PYT (1 location: h² = 0.3)
  → 60 lines: advanced yield trial AYT (4 locations: h² = 0.5)
  → 15 lines: elite yield trial EYT (10 locations: h² = 0.7)
  → 1 variety released
```

Every trial also has a random trial effect, so phenotypes from different trials are not directly comparable.

## 🔀 Four strategies

| Strategy | How DH lines enter the PYT | Where next year's parents come from | Breeding cycle |
|---|---|---|---|
| **PS**: phenotypic selection | headrow phenotype | best AYT/EYT lines on phenotype | ~3 years |
| **GS**: genomic selection in the same pipeline | genomic prediction | best AYT/EYT lines on GEBV | ~3 years |
| **RCGS**: rapid-cycle GS | genomic prediction | best **DH lines** on GEBV, recycled immediately | **1 year** |
| **RCGS + family cap** | genomic prediction | as RCGS, but **at most 2 parents per family** | **1 year** |

The genomic model (rrBLUP, equivalent to GBLUP) is retrained every year by REML on all PYT, AYT and EYT data from the last 3 years. Records are weighted by the precision of their trial, with a fixed effect for each trial.

## 📊 Results (mean of 10 replicates, in founder genetic SD units)

| | PS | GS | RCGS | RCGS + cap |
|---|---|---|---|---|
| Gain, years 1–10 | 3.35 | 3.60 | 5.88 | **5.97** |
| Gain, years 11–20 | **2.60** | 2.57 | 1.26 | 1.97 |
| **Total gain after 20 years** (± SE) | 5.94 ± 0.33 | 6.16 ± 0.33 | 7.14 ± 0.52 | **7.94 ± 0.43** |
| Gain in released varieties | 5.62 | 5.65 | 5.84 | **6.80** |
| Years to match PS's 20-year gain | 20 | 19 | 11 | **10** |
| Genetic variance retained | **59%** | 43% | 2.0% | 5.5% |
| QTL still segregating at year 20 | **67%** | 54% | 2.8% | 7.4% |
| Accuracy of DH-stage selection (years 1–10) | 0.25 | 0.44 | 0.45 | 0.46 |

![Genetic gain](figures/genetic_gain.png)
![Variance, diversity and accuracy](figures/variance_diversity_accuracy.png)
![Gain vs diversity](figures/gain_vs_diversity.png)

**What the simulation shows**

- **Cycle time is the strongest lever.** Rapid-cycle GS nearly doubles genetic gain in the first decade (5.9 vs 3.3) and reaches the 20-year gain of phenotypic selection in about 10 years. This is the breeder's equation at work: R = i·r·σ / L, and L falls from about 3 years to 1.
- **GS inside the old pipeline helps only a little.** Genomic prediction is far more accurate than headrow selection (0.44 vs 0.25), but the breeding cycle stays at 3 years, so the extra gain is small (6.2 vs 5.9).
- **Speed costs diversity.** Rapid-cycle GS uses up almost all of the genetic variance in 20 years: only about 2% remains, and 97% of QTL are fixed. In the second decade its gain falls to half that of phenotypic selection, and prediction accuracy drops as the variance disappears.
- **A simple diversity rule pays off.** Allowing at most 2 parents per family keeps more variance, gives the highest long-term gain (7.9) and the best released varieties. Optimal cross selection (Gorjanc et al. 2018) manages this trade-off more formally.
- **Varieties lag the population by about 4 years.** The advantage of rapid cycling reaches farmers only after lines pass through the PYT, AYT and EYT stages.
- **Efficiency:** in the gain-vs-diversity plot, phenotypic selection converts genetic diversity into gain most efficiently (the steepest curve). Rapid-cycle GS gains fastest but spends diversity fastest.

## ▶️ How to run

```bash
pip install -r requirements.txt
python python/run_simulation.py              # 10 replicates, about 5 minutes
python python/run_simulation.py --reps 2     # quick test
```

Outputs:
- `results/yearly_results.csv`: every year × strategy × replicate (genetic mean and variance, selection accuracy, variety value, diversity)
- `results/summary_by_scenario.csv`: the table above

To try your own breeding scheme, change the program settings at the top of `python/breeding_sim.py`: number of parents, crosses, DH lines per cross, stage sizes, heritabilities and the training window.

### ⚙️ Automated with GitHub Actions

Every change to the code triggers [`.github/workflows/run-simulation.yml`](.github/workflows/run-simulation.yml). On GitHub's servers it runs all 40 simulations and commits the updated `results/` and `figures/` back to the repository.

## 📁 Repository structure

```
breeding-program-simulation/
├── .github/workflows/run-simulation.yml
├── python/
│   ├── breeding_sim.py      # genome, meiosis, DH lines, trials, rrBLUP, breeding program
│   └── run_simulation.py    # burn-in, 4 strategies x 10 replicates, summaries, figures
├── results/
├── figures/
└── requirements.txt         # pinned package versions for reproducible runs
```

## 🧠 Notes for learners

- **Why simulate?** Real breeding programs can't be run twice. Simulation lets you test a change, such as genotyping, shorter cycles or more crosses, over decades before spending money on it. Because the true genetic values are known, accuracy and diversity can be measured exactly.
- **Reproducibility:** the random seed and package versions are fixed. Tiny floating-point differences between computers can still flip a rare close selection decision, so a rerun elsewhere may differ in the last decimal places.
- **Burn-in:** all strategies start from the same 10 years of phenotypic selection, so differences come from the strategy, not from the starting population.
- **Limitations:** one additive trait; no G×E, dominance or epistasis; and the strategies are not cost-equalized (GS adds genotyping of 900 lines a year). A fair cost comparison would trade some field plots for genotyping.
- **Next steps:** optimal contribution selection, cost-equal scenarios, multiple traits with a selection index, or a hybrid program with two heterotic pools (see [line-tester-analysis](https://github.com/diribac/line-tester-analysis)).

## 📚 References

- Gaynor RC, Gorjanc G, Bentley AR, Ober ES, Howell P, Jackson R, Mackay IJ, Hickey JM (2017). A two-part strategy for using genomic selection to develop inbred lines. *Crop Science* 57: 2372–2386.
- Gorjanc G, Gaynor RC, Hickey JM (2018). Optimal cross selection for long-term genetic gain in two-part programs with rapid recurrent genomic selection. *Theoretical and Applied Genetics* 131.
- Gaynor RC, Gorjanc G, Hickey JM (2021). AlphaSimR: an R package for breeding program simulations. *G3* 11(2): jkaa017.

## 🔗 Related projects

- [genomic-selection-toolkit](https://github.com/diribac/genomic-selection-toolkit): the prediction models used here, compared in detail
- [gwas-pipeline](https://github.com/diribac/gwas-pipeline) · [gxe-stability-analysis](https://github.com/diribac/gxe-stability-analysis) · [line-tester-analysis](https://github.com/diribac/line-tester-analysis) · [sorghum-breeding-data-analysis](https://github.com/diribac/sorghum-breeding-data-analysis)

## 👤 Author

**Diriba Chere**, Plant Breeder & Quantitative Geneticist, Kansas State University
[GitHub profile](https://github.com/diribac) · [Google Scholar](https://scholar.google.com/citations?user=E4BavlcAAAAJ&hl=en) · [ORCID](https://orcid.org/0000-0002-3040-284X)
