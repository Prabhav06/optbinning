"""Aggregate, historical German Credit classification experiment."""
import json
from importlib.util import find_spec
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from optbinning import OptimalBinning
from xgboost import XGBClassifier
import shap


def run():
    path = Path(find_spec("scorecardpy").origin).parent / "data/germancredit.csv"
    df = pd.read_csv(path)
    fields = ['duration_in_month', 'credit_amount', 'number_of_existing_credits_at_this_bank',
              'installment_rate_in_percentage_of_disposable_income']
    x = df[fields].to_numpy(dtype=float)
    assert set(df.creditability) == {'good','bad'}
    y = df.creditability.eq('bad').to_numpy(dtype=int)
    scores = {k: np.zeros(len(y)) for k in ['logistic','woe_logistic','xgboost']}
    explanations = np.zeros_like(x)
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    for train, test in folds.split(x,y):
        a,b = x[train],x[test]
        bins = [OptimalBinning(name=f, solver='cp').fit(a[:,i],y[train])
                for i,f in enumerate(fields)]
        def encode(data):
            return np.column_stack([m.transform(data[:,i], metric='woe') for i,m in enumerate(bins)])
        for name, tr, te in [('logistic',a,b), ('woe_logistic',encode(a),encode(b))]:
            model = make_pipeline(StandardScaler(),LogisticRegression()).fit(tr,y[train])
            scores[name][test] = model.predict_proba(te)[:,1]
        model = XGBClassifier(n_jobs=1, n_estimators=60, learning_rate=.05,
                              max_depth=3, random_state=42).fit(a,y[train])
        scores['xgboost'][test] = model.predict_proba(b)[:,1]
        explanations[test] = shap.TreeExplainer(model).shap_values(b)
    return dict(rows=len(y), prevalence=y.mean(), folds=5,
                mean_abs_shap_log_odds=dict(zip(fields,abs(explanations).mean(0))),
                metrics={k:dict(roc_auc=roc_auc_score(y,p), ap=average_precision_score(y,p),
                                brier=brier_score_loss(y,p)) for k,p in scores.items()})


if __name__ == '__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
