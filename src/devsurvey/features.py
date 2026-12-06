"""Feature families, nested feature sets and leakage-safe preprocessing pipelines.

All fitting (imputation, scaling, encoding) happens inside sklearn pipelines, so cross-validation only ever fits
on the training folds and cannot leak held-out information.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def family_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Map each feature family to the actual cleaned columns present in `df`."""
    by_prefix = lambda prefix: sorted(c for c in df.columns if c.startswith(prefix + "__"))  # noqa: E731
    families = {
        "context": [
            "age",
            "Country",
            "CodeMain",
            "Employment",
            "ICorPM",
            "Role",
            "years_code",
            "work_exp",
            "years_code_flagged",
            "work_exp_flagged",
            "org_size",
            "Industry",
            "WorkSetting",
            "job_sat",
        ],
        "usage": [*by_prefix("AISelect"), "ai_freq_1", "ai_freq_2", "ai_freq_3", "ai_freq_4", "ai_daily"],
        "org_policy": ["AIUse", "AITry"],
        "attitudes": [
            "AITrust",
            "ai_complex",
            "AIAvoid",
            "AIToolSwitch",
            "knowledge_source_ai",
            *by_prefix("Disruption"),
            *by_prefix("AIWorkNext"),
        ],
    }
    return {fam: [c for c in cols if c in df.columns] for fam, cols in families.items()}


def feature_set(name: str, df: pd.DataFrame) -> list[str]:
    """Columns of one nested feature set: context, +usage, +org_policy, +attitudes."""
    fam = family_columns(df)
    order = ["context", "usage", "org_policy", "attitudes"]
    last = {"context": 0, "+usage": 1, "+org_policy": 2, "+attitudes": 3}[name]
    cols: list[str] = []
    for f in order[: last + 1]:
        cols += fam[f]
    return cols


def split_types(df: pd.DataFrame, cols: list[str]) -> tuple[list[str], list[str]]:
    """Separate numeric from categorical columns by dtype."""
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in cols if c not in numeric]
    return numeric, categorical


def tree_preprocessor(df: pd.DataFrame, cols: list[str]) -> tuple[ColumnTransformer, list[int]]:
    """For gradient-boosted trees: numeric kept as-is (NaN allowed), categoricals ordinal-coded.

    Missing categoricals get their own code (-2) and unseen levels -1; trees treat negative codes as missing,
    which is exactly the behaviour we want. Returns the transformer and the output positions of the categoricals.
    """
    numeric, categorical = split_types(df, cols)
    pre = ColumnTransformer(
        [
            ("num", "passthrough", numeric),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )
    pre.set_output(transform="pandas")
    cat_positions = list(range(len(numeric), len(numeric) + len(categorical)))
    return pre, cat_positions


def linear_preprocessor(df: pd.DataFrame, cols: list[str]) -> ColumnTransformer:
    """For linear and neural models: median-impute numerics (with missing indicators), scale, one-hot categoricals."""
    numeric, categorical = split_types(df, cols)
    num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
    cat = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False)),
        ]
    )
    pre = ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)], verbose_feature_names_out=False)
    pre.set_output(transform="pandas")
    return pre


def design_matrix(df: pd.DataFrame, cols: list[str], kind: str = "tree") -> pd.DataFrame:
    """Fit-on-everything design matrix, for *descriptive* work only (EDA, clustering). Models must use pipelines."""
    if kind == "tree":
        pre, _ = tree_preprocessor(df, cols)
    else:
        pre = linear_preprocessor(df, cols)
    return pre.fit_transform(df[cols])
