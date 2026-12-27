# Credit risk validation lab
An educational simulation for aggregate validation only. No lending use. Python 3.12, fresh virtual environment.

    python -m pip install -r requirements.txt
    python -m unittest
    python risk.py

Optional extension using [OptBinning](https://github.com/guillermo-navas-palencia/optbinning) (Apache 2.0).
Install optbinning in the environment, then run python risk.py --woe to fit training-only
weight-of-evidence bins before both models. See woe.json for the tested run.
The SQL, simulation, evaluation and tests here are separate work.

Read features.sql first. Each application has exactly six historical months. Month m predicts
default in m+1. Use months 0–10 for training, 12–14 for sigmoid calibration, 16–17 for
threshold selection and 19–23 for testing. Gap months keep outcomes observable.
A false negative costs five arbitrary units, a false positive one. Change the ratio as
a sensitivity experiment and reselect on validation. Never optimize on test.

The saved simulation has 1,665 test examples. Logistic ROC AUC 0.821 vs boosted 0.799.
Logistic average precision 0.397 versus 0.102 prevalence. Calibration slightly improves
logistic Brier loss from 0.0761 to 0.0754. Each calibration pair shows mean predicted
and observed frequency. The tuned costs are close (0.3483 vs 0.3477). Repeat with more
seeds before choosing. PSI compares smoothed distributions using training quantiles.
Utilization has the largest shift by design. Permutation AUC drops indicate predictive
dependence, with no causal interpretation.

For a real study use a licensed anonymized dataset with observation dates and mature
labels. Replace sample(), validate ranges and timestamps, document missingness, check
subgroup errors and uncertainty. This simulation cannot establish fairness or business impact.

## Historical benchmark and monitoring
Run python benchmark.py to reproduce german.json and streamlit run dashboard.py to explore both reports. Run python risk.py --woe to reproduce woe.json. Separate the two tasks in any presentation.

[Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) via scorecardpy contains 1,000 historical risk labels. We compare four numeric financial inputs in five stratified folds. Every binning model and scaler is fit on its training fold only. Mean absolute SHAP values summarise held-out log odds and are not causal.

| Model | Pooled ROC AUC | Average precision | Brier loss |
|---|---:|---:|---:|
| Logistic regression | .628 | .415 | .201 |
| Weight of evidence logistic | .640 | .406 | .202 |
| XGBoost | .652 | .418 | .199 |

Differences are small. The historical data lack observation dates and cannot support time-based validation. The dashboard keeps simulated drift and calibration separate from the historical risk benchmark. No use for lending decisions.
