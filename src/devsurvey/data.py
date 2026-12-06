"""Loading, auditing and cleaning the Stack Overflow 2026 survey extract.

Key ideas
---------
* The literal string ``"NA"`` is the survey export's missing marker. It means two different things:
  *structural* missing (the respondent never reached that part of the survey) and *item* missing (reached it,
  skipped the question). The cleaning step keeps both visible: ``in_ai_branch`` marks who reached the AI section.
* Nothing here looks at the target to make a decision, so cleaning cannot leak label information.
* Every change that touches a value is counted in a :class:`CleaningReport` so it can be audited and plotted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class CleaningReport:
    """Counts of everything the cleaning step changed, for the audit trail."""

    n_rows: int = 0
    n_cols_raw: int = 0
    duplicate_ids: int = 0
    invalid_years_code: int = 0
    invalid_work_exp: int = 0
    implausible_years_code: int = 0
    implausible_work_exp: int = 0
    unmapped_labels: dict[str, list[str]] = field(default_factory=dict)
    atoms: dict[str, list[str]] = field(default_factory=dict)
    collapsed_categories: dict[str, int] = field(default_factory=dict)
    sentiment_not_sure: int = 0
    n_in_ai_branch: int = 0
    n_sentiment_answered: int = 0

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def load_raw(path: Path | str = C.RAW_CSV) -> pd.DataFrame:
    """Read the CSV without letting pandas guess what ``NA`` means."""
    return pd.read_csv(path, keep_default_na=False, dtype=str)


def slug(text: str) -> str:
    """Column-safe name for a multi-select answer: 'Plausible but wrong code' -> plausible_but_wrong_code."""
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", text.lower())).strip("_")


def _na(series: pd.Series) -> pd.Series:
    """Replace the export's missing marker and blanks with real NaN."""
    return series.str.strip().replace({"NA": np.nan, "": np.nan})


def _map(series: pd.Series, mapping: dict[str, int], report: CleaningReport, name: str) -> pd.Series:
    """Map labels to numbers; remember (not hide) any label that has no mapping."""
    out = series.map(mapping)
    unmapped = sorted(set(series.dropna()) - set(mapping))
    if unmapped:
        report.unmapped_labels[name] = unmapped
    return out


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _collapse_top_k(series: pd.Series, k: int) -> tuple[pd.Series, int]:
    """Keep the k most frequent categories, fold the rest into 'Other'. Returns the series and how many were folded."""
    keep = series.value_counts().head(k).index
    folded = series.notna() & ~series.isin(keep)
    return series.where(~folded, "Other"), int(series[folded].nunique())


def _atoms(series: pd.Series, min_support: float) -> list[str]:
    """Distinct answers of a ';'-separated multi-select column that at least `min_support` of answerers chose."""
    answered = series.dropna()
    counts: dict[str, int] = {}
    for value in answered:
        for atom in {a.strip() for a in value.split(";") if a.strip()}:
            counts[atom] = counts.get(atom, 0) + 1
    return sorted(a for a, n in counts.items() if n / max(len(answered), 1) >= min_support)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Turn the raw string table into a typed analysis table plus an audit report."""
    report = CleaningReport(n_rows=len(raw), n_cols_raw=raw.shape[1])
    report.duplicate_ids = int(raw[C.ID_COL].duplicated().sum())
    df = raw.drop_duplicates(C.ID_COL).copy()
    df = df.apply(_na)  # every column: "NA"/"" -> NaN

    out = pd.DataFrame({C.ID_COL: df[C.ID_COL].astype(int)})

    # --- demographics and work context -------------------------------------------------------
    out["age"] = _map(df["Age"], C.AGE_MAP, report, "Age")  # 'Prefer not to say' stays missing on purpose
    years = _numeric(df["YearsCode"])
    work = _numeric(df["WorkExp"])
    age_upper = out["age"].map(C.AGE_UPPER)

    bad_years = years > C.MAX_YEARS
    bad_work = work > C.MAX_YEARS
    report.invalid_years_code = int(bad_years.sum())
    report.invalid_work_exp = int(bad_work.sum())
    years = years.mask(bad_years)
    work = work.mask(bad_work)
    # Plausibility: you cannot have coded for longer than you have been alive (minus a small start age).
    impl_years = years > (age_upper - 5)
    impl_work = work > (age_upper - 14)
    report.implausible_years_code = int(impl_years.sum())
    report.implausible_work_exp = int(impl_work.sum())
    out["years_code"] = years.mask(impl_years)
    out["work_exp"] = work.mask(impl_work)
    out["years_code_flagged"] = (bad_years | impl_years).astype(int)
    out["work_exp_flagged"] = (bad_work | impl_work).astype(int)
    out["job_sat"] = _numeric(df["JobSat"])
    out["org_size"] = _map(df["OrgSize"], C.ORG_SIZE_MAP, report, "OrgSize")

    # --- categorical (collapsed to a manageable number of levels) ------------------------------
    for col in C.CAT_SINGLE:
        series = df[col]
        if col in C.TOP_K:
            series, folded = _collapse_top_k(series, C.TOP_K[col])
            report.collapsed_categories[col] = folded
        out[col] = series

    # --- AI usage (ordinal) ---------------------------------------------------------------------
    out["ai_daily"] = _map(df["AIDaily"], C.AI_DAILY_MAP, report, "AIDaily")
    for i in range(1, 5):
        out[f"ai_freq_{i}"] = _map(df[f"AIFreq_{i}"], C.AI_FREQ_MAP, report, f"AIFreq_{i}")
    out["ai_complex"] = _map(df["AIComplex"], C.AI_COMPLEX_MAP, report, "AIComplex")
    out["knowledge_source_ai"] = _map(df["KnowledgeSourceAI"], C.KNOWLEDGE_MAP, report, "KnowledgeSourceAI")

    # --- multi-select answers -> binary atoms -------------------------------------------------------------
    for col in C.MULTI_SELECT:
        atoms = _atoms(df[col], C.MIN_ATOM_SUPPORT)
        report.atoms[col] = atoms
        answered = df[col].notna()
        for atom in atoms:
            hit = df[col].fillna("").map(lambda v, a=atom: a in {x.strip() for x in v.split(";")})
            # NaN where the respondent never saw the question, 0/1 where they did
            out[f"{col}__{slug(atom)}"] = hit.astype(float).where(answered)

    # --- target and structural flags --------------------------------------------------------------------
    sentiment_raw = df["AISentiment"]
    report.sentiment_not_sure = int((sentiment_raw == "Not sure").sum())
    out["sentiment_label"] = sentiment_raw
    out[C.TARGET_ORDINAL] = sentiment_raw.map(C.SENTIMENT_MAP)  # 'Not sure' -> NaN (excluded, counted above)
    out[C.TARGET_BINARY] = (out[C.TARGET_ORDINAL] >= 4).astype(float).where(out[C.TARGET_ORDINAL].notna())
    out["in_ai_branch"] = df["AISelect"].notna().astype(int)
    out["answered_sentiment"] = sentiment_raw.notna().astype(int)
    report.n_in_ai_branch = int(out["in_ai_branch"].sum())
    report.n_sentiment_answered = int(out["answered_sentiment"].sum())

    return out, report


def modeling_frame(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Rows that have a usable sentiment label (answered, and not 'Not sure')."""
    return clean_df[clean_df[C.TARGET_ORDINAL].notna()].reset_index(drop=True)


def audit_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Per-column audit of the raw file: fill rate, number of distinct values, and the share of the 'NA' marker."""
    rows = []
    for col in raw.columns:
        s = raw[col]
        rows.append(
            {
                "column": col,
                "na_share": float((s == "NA").mean()),
                "n_unique": int(s.nunique()),
                "top_value": s.value_counts().index[0],
            }
        )
    return pd.DataFrame(rows).sort_values("na_share", ascending=False).reset_index(drop=True)
