"""Stage orchestration helpers: the prepare stage, artifact IO and the sealed train/test split.

The held-out test set is carved off exactly once, here, and is stratified on the 5-level target. Every later stage
(cross-validation, tuning, model selection) works on the training portion only. The test set is opened once, in the
final evaluation stage.
"""

from __future__ import annotations

import json

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from . import data as D

CLEAN = C.ARTIFACTS / "clean.parquet"
SPLIT = C.ARTIFACTS / "split.json"
REPORT = C.ARTIFACTS / "cleaning_report.json"
AUDIT = C.ARTIFACTS / "raw_audit.csv"
TEST_SIZE = 0.20


def prepare() -> dict:
    """Raw CSV -> clean parquet + audit trail + sealed split. Returns a short summary."""
    C.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    raw = D.load_raw()
    clean, report = D.clean(raw)
    clean.to_parquet(CLEAN, index=False)
    REPORT.write_text(json.dumps(report.as_dict(), indent=2, default=str))
    D.audit_table(raw).to_csv(AUDIT, index=False)

    model_df = D.modeling_frame(clean)
    train, test = train_test_split(
        model_df[C.ID_COL], test_size=TEST_SIZE, random_state=C.SEED, stratify=model_df[C.TARGET_ORDINAL]
    )
    SPLIT.write_text(
        json.dumps(
            {"train": sorted(train.tolist()), "test": sorted(test.tolist()), "seed": C.SEED, "test_size": TEST_SIZE}
        )
    )
    return {"rows": len(clean), "modeling_rows": len(model_df), "train": len(train), "test": len(test)}


def load_clean() -> pd.DataFrame:
    return pd.read_parquet(CLEAN)


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test) modeling frames. Call `test` only in the final evaluation stage."""
    model_df = D.modeling_frame(load_clean())
    split = json.loads(SPLIT.read_text())
    train_ids, test_ids = set(split["train"]), set(split["test"])
    return (
        model_df[model_df[C.ID_COL].isin(train_ids)].reset_index(drop=True),
        model_df[model_df[C.ID_COL].isin(test_ids)].reset_index(drop=True),
    )


def load_train() -> pd.DataFrame:
    """Training portion only. Use this everywhere except the final evaluation."""
    return load_split()[0]


if __name__ == "__main__":
    print(prepare())
