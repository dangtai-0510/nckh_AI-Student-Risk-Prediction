# SAGE: A Capacity-Aware Ensemble Framework for Early Student Risk Prioritisation with Transferable Cluster Evidence

Code, configurations and anonymised survey data for the paper of the same title
(Duc-Tai Dang, Duy-Hai Nguyen, Thi-Linh Tran; Phenikaa University, Hanoi, Vietnam).

SAGE scores each student with six components (logistic regression, decision tree, random forest, XGBoost, XGBoost trained with
cluster features, and a calibrated cluster risk), aggregates them on a common rank scale with weights found by a genetic algorithm and
averaged over bootstrap samples, groups students into risk groups with GRK-Means++, and alerts the top-q* % of students within the
advisors' capacity. Every parameter is learned on training data only.

## Repository structure

```
SAGE/
├── README.md
├── requirements.txt
├── LICENSE
├── configs/                      settings of each configuration (seeds, features, hyperparameters, alert cap)
│   ├── oulad_all_features.yaml
│   ├── oulad_score_free.yaml
│   └── uci697.yaml
├── data_preprocessing/           data loading and features (only data dated before the cut-off)
│   ├── config.py                 paths and constants
│   ├── oulad.py                  OULAD tables and features at a cut-off day
│   ├── uci697.py                 UCI 697 features and the simulated academic-warning regulation
│   ├── features.py               feature table, correlation filter, splits, clustering matrix
│   └── build_features.py         builds the cached feature tables
├── models/
│   ├── baselines.py              the four base models and their pipeline
│   ├── grk_means.py              GRK-Means++ and the calibrated cluster risk (Equations 1-2)
│   ├── consensus_clustering.py   GRK-Means++ (consensus) of Section 5.2
│   ├── genetic_weighting.py      genetic algorithm on the simplex
│   ├── alert_rule.py             capacity-aware top-q% rule and metrics (Equation 4)
│   └── sage.py                   component scores and SAGE aggregation (Equations 3-4)
├── experiments/                  one script per analysis (see the table below)
├── survey/                       anonymised responses, students shown and analysis scripts of both advisor surveys
├── results/
│   └── paper/                    summary values behind the tables of the paper (JSON)
└── tests/                        unit tests and configuration checks (pytest)
```

## Data

Both datasets are public and are not redistributed here.

| Dataset | Source | Place the files in |
|---|---|---|
| OULAD (Kuzilek et al., 2017; CC BY 4.0) | https://analyse.kmi.open.ac.uk/open_dataset | `data/oulad/` (the 7 CSV files) |
| UCI 697, Predict Students' Dropout and Academic Success (Realinho et al., 2022) | https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success | `data/uci_697/data.csv` |

Another location can be given with the environment variable `SAGE_DATA`.

## Installation and checks

Python 3.13 with the package versions in `requirements.txt`. All timings in the paper use one CPU thread.

```bash
pip install -r requirements.txt
export OMP_NUM_THREADS=1
python data_preprocessing/build_features.py      # builds cache/data.pkl
python -m pytest -q tests                        # unit tests; feature lists are checked against configs/ when the data are present
```

## Seeds

Run `r` uses seed `100 + r` for the fold split, the random models, the genetic algorithms and the bootstrap samples. Feature selection and the
fixed OULAD clustering of the all-feature configuration use seed 42. The runs per analysis are listed in `configs/*.yaml` (`seeds`):
100 runs (seeds 100-199) for the base models and SAGE, 50 runs (100-149) for the stronger baselines, ablation, risk groups, calibration,
fairness, score-free and strict risk set, 20 runs for the milestones, 10 runs (100-109) for the ordering variants and the list overlap,
and 6 seeds (100-105) for the stability of the risk groups.

## Reproducing the tables and figures

Run every script from the repository root. Outputs are written under `results/` (runs are cached, so a script can be restarted).
Expected values are in `results/paper/`.

| Paper | Command(s) |
|---|---|
| Table 3 (leakage controls: strict risk set counts; in-fold filter on UCI 697) | `python experiments/leakage_counts.py`; `python experiments/leakage_uci_infold_filter.py 0 1` |
| Tables 4a, 5, 6, 16, 17 (base models and SAGE, regulation, alert rate for 80% recall) | `python experiments/baseline_comparison.py run --ds oulad --cutoff 28 --runs 0 100`; same with `--ds uci --cutoff HK1`; then `... summary ...` with the same arguments |
| Table 4b, Table 7 (strong baselines; ranking) | `python experiments/ablation_study.py oulad 0 50` and `uci 0 50` (full SAGE runs are reused), `python experiments/strong_baselines.py oulad 0 50` and `uci 0 50`, then `python experiments/summarise_baselines.py` |
| Table 7 (calibration), Table 24 (fairness), Table 19 (example students) | `python experiments/calibration_fairness.py oulad 0 50` and `uci 0 50` |
| Tables 8, 9 (risk groups) | `python experiments/risk_groups_profile.py` |
| Table 10 (risk groups and agreement against stacking with K-means) | `python experiments/risk_groups_vs_kmeans.py uci 0 50` and `oulad 0 50`, then `python experiments/summarise_risk_groups.py` |
| Table 11 (stability, consensus GRK-Means++) | `python experiments/stability_analysis.py oulad_noscore`; `python experiments/stability_analysis.py uci` |
| Table 12 (precision at k%; score-free; strict risk set) | `python experiments/capacity_analysis.py noscore 0 50`, `full 0 50`, `strict_noscore 0 50`; `python experiments/summarise_capacity.py noscore` (or `strict_noscore`) |
| Table 14 (components across cohorts) | `python experiments/component_diagnostics.py` |
| Table 15 (second temporal split: 2013B+2013J+2014B → 2014J) | `python experiments/second_temporal_split.py noscore 0 20` and `full 0 20`, then `python experiments/summarise_second_split.py` |
| Table 16, row with semester-1 results only (like-for-like comparison with the regulation) | `python experiments/academic_only_regulation.py 0 20`, then `python experiments/summarise_weighting_academic.py` |
| Table 13 (stability of the alert list) | `python experiments/list_stability.py noscore 0 10` and `full 0 10`, then `python experiments/summarise_list_stability.py` |
| Alternative orderings (Section 5.3) | `python experiments/ordering_variants.py 0 10` |
| Table 20, Figure 5 (first survey) | `python survey/survey1_analysis.py`; Figure 5 in `python experiments/figures.py` |
| Table 21 (second survey) | `python survey/survey2_analysis.py` |
| Table 22 (ablation) | `python experiments/ablation_study.py oulad 0 50` and `uci 0 50`, then `python experiments/summarise_baselines.py` |
| Table 23 (genetic algorithm vs random search, NNLS and equal weights) | `python experiments/capacity_analysis.py noscore 0 1` (creates `results/res_noscore/grk.pkl`), then `python experiments/weighting_baselines.py oulad_noscore 0 20`, `oulad_full 0 20`, `uci 0 10`, then `python experiments/summarise_weighting_academic.py` |
| Table 25, Figure 6 (runtime) | `python experiments/runtime.py oulad 0`; `python experiments/runtime.py uci 0`; `python experiments/runtime_scaling.py`; Figure 6 in `python experiments/figures.py` |
| Figure 2 (recall over alert rates) | `python experiments/summarise_baselines.py` |
| Figure 3 (milestones) | `python experiments/baseline_comparison.py curve --runs 0 20`; drawn by `python experiments/figures.py` |
| Figure 4 and the second-survey cards | `survey/materials/` (cards shown to respondents, in Vietnamese) |
| Component sensitivity check (not reported in the paper) | `python experiments/component_variants.py full 0 10` and `noscore 0 10`, then `python experiments/summarise_component_variants.py` |

Figure 1 (architecture) is a TikZ drawing in the manuscript source.

## Survey data

`survey/survey1_responses.csv` (10 respondents) and `survey/survey2_responses.csv` (10 respondents) contain the anonymous ratings and choices of
both advisor surveys. Submission times were removed; the first survey keeps only whether a response used the original or the revised item
wording, and its two free-text comments are given in English translation. No names, contact details or other personal data were collected.
`survey/survey2_students.csv` lists the six UCI 697 students of the second survey with their actual outcome, which was not shown to respondents.

## Notes

- The OULAD all-feature configuration assumes that scores of assessments submitted before the cut-off are known; OULAD does not record score
  release dates, so the score-free configuration is recommended for deployment.
- Some code comments are in Vietnamese.

## License

MIT (see `LICENSE`). Please cite the paper if you use this code.

## Contact

Duy-Hai Nguyen (corresponding author), hai.nguyenduy@phenikaa-uni.edu.vn
