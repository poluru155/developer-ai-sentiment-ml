# Data dictionary and cleaning audit

**Source.** Stack Overflow Developer Survey 2026, as an extract prepared by the Handshake AI Skills Studio mission
"Developer Attitudes Toward AI Tools": 30,903 respondents and 29 of the survey's 212 questions. The file is not
redistributed in this repository (see the licence note at the end); `work/data/` is git-ignored.

## What one row is

One survey respondent. `ResponseId` is unique (0 duplicates found). Every column is a string in the export. The literal
text `NA` marks a missing answer, and it means two different things:

| Kind | Meaning | Example |
|---|---|---|
| **Structural** missing | The respondent never reached that part of the survey, so the question was never shown | All AI questions for the 13,439 people who did not enter the AI section |
| **Item** missing | The question was shown and skipped | `Country` is `NA` for 9,533 respondents |

The cleaning step keeps the two apart: `in_ai_branch` is 1 for the 17,464 respondents who reached the AI section.
`AISentiment` was then answered by 14,428 of them (46.7% of all respondents). That gap is the selection problem the
[`selection`](../src/devsurvey/selection.py) module measures.

## Target

| Column | Definition |
|---|---|
| `sentiment_5` | 1 Very unfavorable, 2 Somewhat unfavorable, 3 Neutral, 4 Somewhat favorable, 5 Very favorable |
| `favorable` | 1 when `sentiment_5` is 4 or 5, else 0 (62.8% of modelled respondents) |
| `Not sure` (170) | Excluded from modelling and reported, because it is not a point on the scale |

Modelling frame: 14,258 respondents, split 80/20 into **11,406 train** and **2,852 test**, stratified on the 5-level
target with a fixed seed. The test split is created once, in `pipeline.prepare()`, and opened once, in `final.run()`.

## Columns and how they are encoded

| Family | Raw columns | Encoding |
|---|---|---|
| Context | `Age`, `Country`, `CodeMain`, `Employment`, `ICorPM`, `Role`, `YearsCode`, `WorkExp`, `OrgSize`, `Industry`, `WorkSetting`, `JobSat` | `Age` and `OrgSize` ordinal; years and `JobSat` numeric; the rest categorical, rare levels folded into `Other` (Country top 20, Role top 14, Industry top 12) |
| Usage | `AISelect` (multi-select), `AIFreq_1` to `AIFreq_4`, `AIDaily` | Multi-select answers split into binary atoms; frequencies and hours ordinal |
| Organisation policy | `AIUse`, `AITry` | Categorical |
| Attitudes | `AITrust`, `AIComplex`, `AIAvoid`, `AIToolSwitch`, `KnowledgeSourceAI`, `Disruption` (multi-select), `AIWorkNext` (multi-select) | `AIComplex` and `KnowledgeSourceAI` ordinal 1 to 5; multi-selects split into binary atoms |

Multi-select columns hold `;`-separated answers. They are expanded to one 0/1 column per answer chosen by at least 1% of
the people who saw the question (5 + 10 + 8 = 23 atoms), and are missing (not 0) for people who never saw it.
The full model has **49 features**: 14 context, 10 usage, 2 organisation policy and 23 attitudes.

## Cleaning audit (counts from `artifacts/cleaning_report.json`)

| Check | Result | Action |
|---|---|---|
| Duplicate `ResponseId` | 0 | none needed (the step drops duplicates if they ever appear) |
| `YearsCode` above 60 | 48 | set to missing and flagged. These are entries such as 90, 96, 99 and 100 |
| `WorkExp` above 60 | 55 | set to missing and flagged |
| `YearsCode` longer than the respondent's age allows | 24 | set to missing and flagged |
| `WorkExp` that would have started before age 14 | 75 | set to missing and flagged |
| Labels with no place on their scale | `Age`: "Prefer not to say"; `OrgSize`: "I don't know"; `AIComplex`: "I don't use AI tools for complex tasks / I don't know" | left missing on purpose; a test lists them so a new unexpected label fails loudly |
| High-cardinality categoricals | `Country` 149 levels folded, `Role` 27, `Industry` 11, `AIToolSwitch` 4 | folded into `Other` |
| "Not sure" sentiment | 170 | excluded from modelling and reported |

Nothing in the cleaning step looks at the target, so cleaning cannot leak label information.

## Licence note

The Stack Overflow survey data is published by Stack Overflow under the Open Database Licence (ODbL), and this extract
was obtained through the Handshake mission page. The raw CSV is therefore **not** committed here. To reproduce the
results, download the mission's CSV and place it at `work/data/stack-overflow-survey-2026-ai.csv`. All figures and
tables in this repository are aggregates computed from that file.
