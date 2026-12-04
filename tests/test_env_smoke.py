"""Environment smoke tests: core packages import and work together."""

import numpy as np
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

SEED = 42


def test_imblearn_pipeline_with_oversampling():
    """RandomOverSampler inside an imblearn Pipeline must run under sklearn CV."""
    X, y = make_classification(
        n_samples=400, n_features=8, weights=[0.9, 0.1], random_state=SEED
    )
    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("ros", RandomOverSampler(random_state=SEED)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="f1_macro")
    assert scores.shape == (5,)
    assert np.all(np.isfinite(scores))


def test_oversampler_balances_training_data_only():
    """The sampler changes the class counts it sees and nothing else."""
    X, y = make_classification(
        n_samples=300, n_features=5, weights=[0.85, 0.15], random_state=SEED
    )
    X_res, y_res = RandomOverSampler(random_state=SEED).fit_resample(X, y)
    counts = np.bincount(y_res)
    assert counts[0] == counts[1]
    assert len(y_res) > len(y)
