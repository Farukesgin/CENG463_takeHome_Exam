"""All hyperparameter search spaces in one place.

Keys are scikit-learn Pipeline parameter names. Each entry also records the
preprocessor kind, so the same table can be printed in the report.
Question 3 and Question 4 grids are added in their phases.
"""

Q2_GRIDS = {
    "Dummy": {
        "preprocessor": "linear",
        "grid": {"clf__strategy": ["most_frequent"]},
    },
    "Logistic Regression": {
        "preprocessor": "linear",
        "grid": {
            "clf__C": [1e-3, 1e-2, 1e-1, 1, 10, 100],
            "clf__class_weight": [None, "balanced"],
        },
    },
    "Bernoulli NB": {
        "preprocessor": "nb",
        "grid": {
            "clf__alpha": [0.01, 0.1, 0.5, 1, 2, 5],
            "pre__num__bins__n_bins": [3, 5, 10, 20, 30, 50],  # 30, 50 added (D025)
        },
    },
    "Gaussian NB": {
        "preprocessor": "linear",
        "grid": {"clf__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 1]},  # last 3 added (D025)
    },
    "kNN": {
        "preprocessor": "linear",
        "grid": {
            "clf__n_neighbors": [3, 5, 11, 21, 41, 81],
            "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2],
        },
    },
}

# Fixed (not tuned) settings, reported alongside the grids
Q2_FIXED = {
    "Dummy": "reference only: strategy='stratified' is also reported",
    "Logistic Regression": "solver='lbfgs', max_iter=5000",
    "Bernoulli NB": "quantile bins on numeric features; fit_prior=True",
    "Gaussian NB": "standardized numeric + one-hot categorical features",
    "kNN": "standardized numeric + one-hot categorical features",
}

Q3_GRIDS = {
    "Dummy": {"grid": {"model__strategy": ["mean"]}, "scaled": False},
    "OLS": {"grid": {}, "scaled": True},
    "Ridge": {"grid": {"model__alpha": "logspace(-3, 3, 25)"}, "scaled": True},
    "Lasso": {"grid": {"model__alpha": "logspace(-4, 0, 25)"}, "scaled": True},
    "Decision Tree": {
        "grid": {
            "model__max_depth": [2, 4, 6, 8, 10, 12, 15, 20, None],
            "model__min_samples_leaf": [1, 5, 20, 50],
        },
        "scaled": False,
    },
    "Random Forest": {
        "grid": {
            "model__max_depth": [None, 10, 20],
            "model__max_features": [1.0, 0.5, "sqrt"],
            "model__min_samples_leaf": [1, 5],
        },
        "scaled": False,
    },
}

Q3_FIXED = {
    "Dummy": "predicts the training mean",
    "OLS": "StandardScaler -> LinearRegression",
    "Ridge": "StandardScaler -> Ridge",
    "Lasso": "StandardScaler -> Lasso, max_iter=50000",
    "Decision Tree": "no scaling, random_state=42",
    "Random Forest": "n_estimators=300, no scaling, random_state=42",
}

Q4_GRIDS = {
    "Decision Tree": {
        "clf__criterion": ["gini", "entropy"],
        "clf__max_depth": [3, 5, 8, 12, 20, None],
        "clf__min_samples_leaf": [1, 5, 20, 50, 100],
        "clf__ccp_alpha": [0.0, 1e-4, 5e-4, 1e-3, 5e-3],
        "clf__class_weight": [None, "balanced"],
    },
    "Random Forest": {
        "clf__max_depth": [5, 7, 10, 20, None],  # 5, 7 added (D046)
        "clf__max_features": ["sqrt", 0.3, 0.6],
        "clf__class_weight": [None, "balanced_subsample"],
    },
    # Boosting: staged CV, every stage up to MAX_ESTIMATORS is evaluated
    "AdaBoost": {
        "base_max_depth": [1, 2],
        "learning_rate": [0.05, 0.1, 0.5, 1.0, 1.5, 2.0],  # 1.5, 2.0 added (D041)
        "class_weight": [None, "balanced"],  # added (D041), applied via sample_weight
    },
    "Gradient Boosting": {
        "learning_rate": [0.03, 0.1, 0.3],
        "max_depth": [2, 3, 4, 5, 6],  # 5, 6 added (D041)
        "class_weight": [None, "balanced"],  # added (D041), applied via sample_weight
    },
}
Q4_FIXED = {
    "Decision Tree": "tree preprocessor, random_state=42",
    "Random Forest": "n_estimators=300, random_state=42",
    "AdaBoost": "base estimator DecisionTreeClassifier, up to 1000 estimators (staged CV), SAMME; "
                "class weights as balanced sample weights from the training fold",
    "Gradient Boosting": "up to 1000 estimators (staged CV), random_state=42; class weights as "
                         "balanced sample weights from the training fold",
}
RF_N_ESTIMATORS = 300
BOOSTING_MAX_ESTIMATORS = 1000  # 500 before D041
