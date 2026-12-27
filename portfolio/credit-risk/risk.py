"""Aggregate validation lab. No individual decisions or scoring endpoint."""
import json
import sqlite3
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve

FEATURES = ['debt_ratio', 'utilization', 'late_count']


def sample(n=8000):
    rng = np.random.default_rng(42)
    months = np.arange(n) % 24
    debt = rng.beta(2, 5, n)
    usage = rng.beta(2, 3, n) + .07*(months >= 18)
    late = rng.binomial(1, .22*usage[:, None], (n, 6))
    logit = -5 + 3*debt + 2*usage + .65*late.sum(1) + 1.4*(usage > .72)
    apps = pd.DataFrame(dict(id=np.arange(n), month=months, debt_ratio=debt,
                             default_next_month=rng.binomial(1, expit(logit))))
    hist = pd.DataFrame(dict(id=np.repeat(apps.id.to_numpy(), 6),
                             month=(months[:, None]-np.arange(1, 7)).ravel(),
                             utilization=np.clip(rng.normal(usage[:, None], .06, (n, 6)), 0, 1).ravel(),
                             late=late.ravel()))
    return apps, hist


def features(apps, hist):
    if apps.id.duplicated().any() or hist.duplicated(['id', 'month']).any():
        raise ValueError('Duplicate application or history')
    db = sqlite3.connect(':memory:')
    try:
        apps.to_sql('applications', db, index=False)
        hist.to_sql('history', db, index=False)
        frame = pd.read_sql(Path(__file__).with_name('features.sql').read_text(), db)
    finally:
        db.close()
    if len(frame) != len(apps) or frame.isna().any().any():
        raise ValueError('Incomplete features')
    return frame


def psi(train, test):
    edges = np.unique(np.quantile(train, np.arange(1, 10)/10))
    def dist(x):
        counts = np.bincount(np.searchsorted(edges, x), minlength=len(edges)+1)+.5
        return counts/counts.sum()
    a, b = dist(train), dist(test)
    return float(((b-a)*np.log(b/a)).sum())


def cost(y, p, t):
    return float(np.mean(5*((y == 1) & (p < t)) + 1*((y == 0) & (p >= t))))


def run(woe=False):
    df = features(*sample())
    # Month m outcomes mature at end of m+1. Leave a gap between cohorts.
    def split(start, end):
        d = df[df.month.between(start, end)]
        return d[FEATURES].copy(), d.default_next_month.to_numpy()
    x, y = split(0, 10)
    cal, yc = split(12, 14)
    val, yv = split(16, 17)
    test, yt = split(19, 23)
    report = {'source': 'synthetic', 'sizes': list(map(len, (x, cal, val, test))),
              'test_prevalence': float(yt.mean()),
              'psi': {f: psi(x[f], test[f]) for f in FEATURES}}
    if woe:
        from optbinning import OptimalBinning
        for f in FEATURES:
            model = OptimalBinning(name=f, dtype='numerical').fit(x[f].to_numpy(), y)
            for part in (x, cal, val, test):
                part[f] = model.transform(part[f].to_numpy(), metric='woe')
    for name, model in [('logistic', make_pipeline(StandardScaler(), LogisticRegression())),
                        ('boosted', HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=8,
                                                                  random_state=42))]:
        model.fit(x, y)
        def score(data):
            return model.decision_function(data).reshape(-1, 1)
        scaler = LogisticRegression().fit(score(cal), yc)
        def prob(data):
            return scaler.predict_proba(score(data))[:, 1]
        pv = prob(val)
        threshold = min(np.linspace(0, 1, 101), key=lambda t: cost(yv, pv, t))
        pt = prob(test)
        observed, predicted = calibration_curve(yt, pt, n_bins=6, strategy='quantile')
        drops = permutation_importance(model, test, yt, scoring='roc_auc', random_state=42)
        report[name] = dict(auc=roc_auc_score(yt, pt), average_precision=average_precision_score(yt, pt),
                            brier_raw=brier_score_loss(yt, model.predict_proba(test)[:, 1]),
                            brier_calibrated=brier_score_loss(yt, pt),
                            threshold=threshold, test_cost=cost(yt, pt, threshold),
                            fixed_half_cost=cost(yt, pt, .5),
                            calibration=list(zip(predicted, observed)),
                            raw_auc_drop=dict(zip(FEATURES, drops.importances_mean)))
    return report


if __name__ == '__main__':
    print(json.dumps(run('--woe' in sys.argv), indent=2))
