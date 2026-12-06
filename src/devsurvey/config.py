"""Central configuration: paths, seeds, ordinal encodings and feature families.

Everything that defines *what the analysis means* lives here so the rest of the code stays mechanical.
"""

from __future__ import annotations

from pathlib import Path

SEED = 20260206

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "work" / "data" / "stack-overflow-survey-2026-ai.csv"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "reports" / "figures"

# ---------------------------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------------------------
SENTIMENT_ORDER = [
    "Very unfavorable",
    "Somewhat unfavorable",
    "Neutral",
    "Somewhat favorable",
    "Very favorable",
]
SENTIMENT_MAP = {label: i + 1 for i, label in enumerate(SENTIMENT_ORDER)}  # "Not sure" is left out on purpose
TARGET_ORDINAL = "sentiment_5"
TARGET_BINARY = "favorable"  # 1 when Somewhat/Very favorable

# ---------------------------------------------------------------------------------------------
# Ordinal encodings (fixed, documented orderings)
# ---------------------------------------------------------------------------------------------
AGE_MAP = {
    "Under 18 years old": 1,
    "18-24 years old": 2,
    "25-34 years old": 3,
    "35-44 years old": 4,
    "45-54 years old": 5,
    "55-64 years old": 6,
    "65 years or older": 7,
}
AGE_MIDPOINT = {1: 16, 2: 21, 3: 29.5, 4: 39.5, 5: 49.5, 6: 59.5, 7: 70}

AI_DAILY_MAP = {
    "None": 0,
    "<1 hour and not every day": 1,
    "<1 hour every day": 2,
    "1-2 hours/day": 3,
    "2-4 hours/day": 4,
    "4+ hours/day": 5,
}
AI_FREQ_MAP = {"Monthly or Infrequent": 1, "Weekly": 2, "Daily": 3}
AI_COMPLEX_MAP = {
    "Very poor at handling complex tasks": 1,
    "Bad at handling complex tasks": 2,
    "Neither good or bad at handling complex tasks": 3,
    "Good, but not great at handling complex tasks": 4,
    "Very well at handling complex tasks": 5,
}
KNOWLEDGE_MAP = {
    "Least important": 1,
    "Not very important": 2,
    "Somewhat important": 3,
    "Important": 4,
    "Very important": 5,
}
ORG_SIZE_MAP = {
    "Just me - I am a freelancer, sole proprietor, etc.": 1,
    "Less than 20 employees": 2,
    "20 to 99 employees": 3,
    "100 to 499 employees": 4,
    "500 to 999 employees": 5,
    "1,000 to 4,999 employees": 6,
    "5,000 to 9,999 employees": 7,
    "10,000 or more employees": 8,
}  # "I don’t know" is left unmapped (missing)
AGE_UPPER = {1: 17, 2: 24, 3: 34, 4: 44, 5: 54, 6: 64, 7: 100}  # oldest age inside each bucket, for plausibility checks

# ---------------------------------------------------------------------------------------------
# Column roles
# ---------------------------------------------------------------------------------------------
ID_COL = "ResponseId"
ALWAYS_ASKED = [
    "Age",
    "Country",
    "CodeMain",
    "Employment",
]  # asked of (almost) every respondent: used for selection model

MULTI_SELECT = ["AISelect", "Disruption", "AIWorkNext"]
CAT_SINGLE = [
    "Country",
    "CodeMain",
    "Employment",
    "ICorPM",
    "Role",
    "OrgSize",
    "Industry",
    "WorkSetting",
    "AITrust",
    "AIAvoid",
    "AIToolSwitch",
    "AIUse",
    "AITry",
]
# Cardinality caps for categorical collapsing (top-k kept, rest -> "Other")
TOP_K = {"Country": 20, "Role": 14, "Industry": 12, "AIToolSwitch": 8}

# Feature families: used for the nested feature-set study and grouped importances.
FAMILIES = {
    "context": [
        "Age",
        "Country",
        "CodeMain",
        "Employment",
        "ICorPM",
        "Role",
        "YearsCode",
        "WorkExp",
        "OrgSize",
        "Industry",
        "WorkSetting",
        "JobSat",
    ],
    "usage": ["AISelect", "AIFreq_1", "AIFreq_2", "AIFreq_3", "AIFreq_4", "AIDaily"],
    "org_policy": ["AIUse", "AITry"],
    "attitudes": ["AITrust", "AIComplex", "AIAvoid", "AIToolSwitch", "KnowledgeSourceAI", "Disruption", "AIWorkNext"],
}
# Nested sets for the "how much does each layer add" study.
FEATURE_SETS = {
    "context": FAMILIES["context"],
    "+usage": FAMILIES["context"] + FAMILIES["usage"],
    "+org_policy": FAMILIES["context"] + FAMILIES["usage"] + FAMILIES["org_policy"],
    "+attitudes": FAMILIES["context"] + FAMILIES["usage"] + FAMILIES["org_policy"] + FAMILIES["attitudes"],
}

# Plausibility limits used by the cleaning step
MAX_YEARS = 60  # more than this is treated as an invalid entry
MIN_ATOM_SUPPORT = 0.01  # multi-select atoms must appear in at least 1% of AI-branch respondents
