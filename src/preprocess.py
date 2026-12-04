# %% [markdown]
# # Leakage-safe preprocessing
#
# Every transformer here is fitted inside a scikit-learn Pipeline, so in
# cross-validation it only ever sees the training fold.
#
# kind="linear": LR, kNN, GaussianNB  -> median imputation + missing indicator,
#                                        standard scaling, one-hot encoding
# kind="nb":     BernoulliNB          -> median imputation, quantile binning
#                                        (one-hot bins), missing indicator,
#                                        one-hot encoding
# kind="tree":   DT, RF, AdaBoost, GB -> median imputation + missing indicator,
#                                        one-hot encoding (no scaling)

# %%
import warnings

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler

from src import config

KINDS = ("linear", "nb", "tree")

# Quantile binning of low-cardinality columns (e.g. previous, emp.var.rate) yields
# zero-width bins, which KBinsDiscretizer removes with a UserWarning. Expected; see D016.
warnings.filterwarnings("ignore", message="Bins whose width are too small")


def _categorical_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )


def make_preprocessor(
    kind: str,
    numeric: list | None = None,
    categorical: list | None = None,
    n_bins: int = 5,
) -> ColumnTransformer:
    """Return an unfitted ColumnTransformer for one model family."""
    numeric = list(config.BANK_NUMERIC if numeric is None else numeric)
    categorical = list(config.BANK_CATEGORICAL if categorical is None else categorical)

    if kind == "linear":
        num = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]
        )
        transformers = [("num", num, numeric), ("cat", _categorical_pipeline(), categorical)]
    elif kind == "tree":
        num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True))])
        transformers = [("num", num, numeric), ("cat", _categorical_pipeline(), categorical)]
    elif kind == "nb":
        bins = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "bins",
                    KBinsDiscretizer(
                        n_bins=n_bins,
                        encode="onehot-dense",
                        strategy="quantile",
                        subsample=None,
                    ),
                ),
            ]
        )
        missing = MissingIndicator(features="missing-only", error_on_new=False)
        transformers = [
            ("num", bins, numeric),
            ("missing", missing, numeric),
            ("cat", _categorical_pipeline(), categorical),
        ]
    else:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)


def steps_used(kind: str) -> dict:
    """Which transformations a preprocessor of this kind contains (by inspection)."""
    pre = make_preprocessor(kind)
    found = set()

    def visit(obj):
        if isinstance(obj, Pipeline):
            for _, step in obj.steps:
                visit(step)
        elif isinstance(obj, SimpleImputer):
            found.add(f"imputer_{obj.strategy}")
            if obj.add_indicator:
                found.add("missing_indicator")
        elif isinstance(obj, MissingIndicator):
            found.add("missing_indicator")
        else:
            found.add(type(obj).__name__)

    for _, trans, _ in pre.transformers:
        visit(trans)
    return {
        "Median imputation (numeric)": "imputer_median" in found,
        "Missing indicator (pdays)": "missing_indicator" in found,
        "Most-frequent imputation (categorical)": "imputer_most_frequent" in found,
        "Standard scaling": "StandardScaler" in found,
        "One-hot encoding, unknown categories ignored": "OneHotEncoder" in found,
        "Quantile discretization": "KBinsDiscretizer" in found,
    }


def transform_matrix() -> pd.DataFrame:
    """Model family x transformation table, derived from the actual preprocessors."""
    families = [
        ("Logistic Regression", "linear"),
        ("k-Nearest Neighbors", "linear"),
        ("Gaussian Naive Bayes", "linear"),
        ("Bernoulli Naive Bayes", "nb"),
        ("Decision Tree, Random Forest, AdaBoost, Gradient Boosting", "tree"),
    ]
    rows = []
    for name, kind in families:
        used = steps_used(kind)
        rows.append(
            {"Model family": name, "Preprocessor": kind}
            | {k: ("Yes" if v else "No") for k, v in used.items()}
        )
    return pd.DataFrame(rows)
