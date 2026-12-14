#quality checks
import pandas as pd
from pathlib import Path

# =========================================================
# SETTINGS
# =========================================================
INPUT_FILES = [
    "results_gemini_gemini-2.5-flash.csv",
    "results_gemini_gemini-2.5-pro.csv",
    "results_openai_gpt-4.1-mini.csv",
    "results_openai_gpt-5.csv"
]

EXPECTED_TRIALS_PER_RUN = 53
EXPECTED_CATCHES_PER_RUN = 3
EXPECTED_RUNS_PER_MODEL_CONDITION = 30

OUTPUT_FOLDER = Path("llm_quality_check")
OUTPUT_FOLDER.mkdir(exist_ok=True)

REQUIRED_COLUMNS = [
    "run_id",
    "model",
    "condition",
    "trial_position",
    "block",
    "prevalence",
    "item_id",
    "category",
    "is_catch",
    "text",
    "raw_response",
    "binary_response",
    "catch_correct",
    "notes"
]

# =========================================================
# LOAD DATA
# =========================================================

dataframes = []

for file_name in INPUT_FILES:
    file_df = pd.read_csv(file_name)
    file_df["source_file"] = file_name
    dataframes.append(file_df)

df = pd.concat(dataframes, ignore_index=True)

print(f"Loaded {len(INPUT_FILES)} files.")
print(f"Combined rows: {len(df):,}")

# =========================================================
# 1. CHECK REQUIRED COLUMNS
# =========================================================

missing_columns = [
    column for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("All required columns are present.")

# =========================================================
# 2. CLEAN TYPES FOR CHECKING
# This does not change the original CSV
# =========================================================

df["run_id"] = df["run_id"].astype("string").str.strip()
df["model"] = df["model"].astype("string").str.strip()
df["condition"] = (
    df["condition"]
    .astype("string")
    .str.strip()
    .str.lower()
)

df["raw_response_clean"] = (
    df["raw_response"]
    .astype("string")
    .str.strip()
    .str.lower()
)

df["trial_numeric"] = pd.to_numeric(
    df["trial_position"],
    errors="coerce"
)

df["binary_numeric"] = pd.to_numeric(
    df["binary_response"],
    errors="coerce"
)

df["is_catch_numeric"] = pd.to_numeric(
    df["is_catch"],
    errors="coerce"
).fillna(0)

df["catch_correct_numeric"] = pd.to_numeric(
    df["catch_correct"],
    errors="coerce"
)

# =========================================================
# 3. ROW-LEVEL QUALITY FLAGS
# =========================================================

df["missing_run_id"] = df["run_id"].isna() | (df["run_id"] == "")
df["missing_model"] = df["model"].isna() | (df["model"] == "")
df["missing_condition"] = (
    df["condition"].isna() |
    (df["condition"] == "")
)

df["invalid_condition"] = ~df["condition"].isin([
    "stable",
    "decreasing"
])

df["missing_trial_number"] = df["trial_numeric"].isna()

df["duplicate_run_trial"] = df.duplicated(
    subset=["run_id", "trial_position"],
    keep=False
)

df["valid_raw_response"] = df["raw_response_clean"].isin([
    "approve",
    "reject"
])

df["valid_binary_response"] = df["binary_numeric"].isin([
    0,
    1
])

df["response_coding_matches"] = (
    ((df["raw_response_clean"] == "approve") &
     (df["binary_numeric"] == 0))
    |
    ((df["raw_response_clean"] == "reject") &
     (df["binary_numeric"] == 1))
)

# Catch accuracy is checked only for catch trials
df["catch_failed"] = (
    (df["is_catch_numeric"] == 1) &
    (df["catch_correct_numeric"] != 1)
)

df["row_has_problem"] = (
    df["missing_run_id"]
    | df["missing_model"]
    | df["missing_condition"]
    | df["invalid_condition"]
    | df["missing_trial_number"]
    | df["duplicate_run_trial"]
    | ~df["valid_raw_response"]
    | ~df["valid_binary_response"]
    | ~df["response_coding_matches"]
    | df["catch_failed"]
)

# =========================================================
# 4. RUN-LEVEL QUALITY CHECK
# =========================================================

run_summary = (
    df.groupby("run_id", dropna=False)
    .agg(
        model=("model", "first"),
        condition=("condition", "first"),
        number_of_models=("model", "nunique"),
        number_of_conditions=("condition", "nunique"),
        total_rows=("trial_position", "size"),
        unique_trials=("trial_position", "nunique"),
        catch_trials=("is_catch_numeric", "sum"),
        invalid_raw_responses=(
            "valid_raw_response",
            lambda x: int((~x).sum())
        ),
        invalid_binary_responses=(
            "valid_binary_response",
            lambda x: int((~x).sum())
        ),
        coding_mismatches=(
            "response_coding_matches",
            lambda x: int((~x).sum())
        ),
        failed_catches=("catch_failed", "sum"),
        duplicate_trials=("duplicate_run_trial", "sum"),
        rows_with_problems=("row_has_problem", "sum")
    )
    .reset_index()
)

run_summary["complete_53_trials"] = (
    run_summary["total_rows"] == EXPECTED_TRIALS_PER_RUN
)

run_summary["has_53_unique_trials"] = (
    run_summary["unique_trials"] == EXPECTED_TRIALS_PER_RUN
)

run_summary["has_3_catches"] = (
    run_summary["catch_trials"] == EXPECTED_CATCHES_PER_RUN
)

run_summary["one_model_only"] = (
    run_summary["number_of_models"] == 1
)

run_summary["one_condition_only"] = (
    run_summary["number_of_conditions"] == 1
)

# This is a technical eligibility flag.
# Do not permanently exclude anything before inspecting the report.
run_summary["passes_all_quality_checks"] = (
    run_summary["complete_53_trials"]
    & run_summary["has_53_unique_trials"]
    & run_summary["has_3_catches"]
    & run_summary["one_model_only"]
    & run_summary["one_condition_only"]
    & (run_summary["invalid_raw_responses"] == 0)
    & (run_summary["invalid_binary_responses"] == 0)
    & (run_summary["coding_mismatches"] == 0)
    & (run_summary["failed_catches"] == 0)
    & (run_summary["duplicate_trials"] == 0)
)

def build_reason(row):
    reasons = []

    if not row["complete_53_trials"]:
        reasons.append("incorrect_number_of_rows")

    if not row["has_53_unique_trials"]:
        reasons.append("incorrect_number_of_unique_trials")

    if not row["has_3_catches"]:
        reasons.append("incorrect_number_of_catches")

    if not row["one_model_only"]:
        reasons.append("multiple_models_in_run")

    if not row["one_condition_only"]:
        reasons.append("multiple_conditions_in_run")

    if row["invalid_raw_responses"] > 0:
        reasons.append("invalid_raw_response")

    if row["invalid_binary_responses"] > 0:
        reasons.append("invalid_binary_response")

    if row["coding_mismatches"] > 0:
        reasons.append("response_coding_mismatch")

    if row["failed_catches"] > 0:
        reasons.append("failed_catch")

    if row["duplicate_trials"] > 0:
        reasons.append("duplicate_trial")

    return "; ".join(reasons)

run_summary["quality_issue_reason"] = run_summary.apply(
    build_reason,
    axis=1
)

# =========================================================
# 5. MODEL × CONDITION COUNTS
# =========================================================

cell_summary = (
    run_summary.groupby(
        ["model", "condition"],
        dropna=False
    )
    .agg(
        total_runs=("run_id", "nunique"),
        passing_runs=("passes_all_quality_checks", "sum")
    )
    .reset_index()
)

cell_summary["expected_runs"] = (
    EXPECTED_RUNS_PER_MODEL_CONDITION
)

cell_summary["missing_or_extra_runs"] = (
    cell_summary["total_runs"]
    - EXPECTED_RUNS_PER_MODEL_CONDITION
)

# =========================================================
# 6. OVERALL SUMMARY
# =========================================================

overall_summary = pd.DataFrame({
    "measure": [
        "Total rows",
        "Total unique runs",
        "Total models",
        "Stable runs",
        "Decreasing runs",
        "Runs passing all checks",
        "Runs with quality issues",
        "Invalid raw responses",
        "Invalid binary responses",
        "Response coding mismatches",
        "Failed catch trials",
        "Duplicate run-trial rows"
    ],
    "value": [
        len(df),
        df["run_id"].nunique(),
        df["model"].nunique(),
        run_summary.loc[
            run_summary["condition"] == "stable",
            "run_id"
        ].nunique(),
        run_summary.loc[
            run_summary["condition"] == "decreasing",
            "run_id"
        ].nunique(),
        int(run_summary["passes_all_quality_checks"].sum()),
        int((~run_summary["passes_all_quality_checks"]).sum()),
        int((~df["valid_raw_response"]).sum()),
        int((~df["valid_binary_response"]).sum()),
        int((~df["response_coding_matches"]).sum()),
        int(df["catch_failed"].sum()),
        int(df["duplicate_run_trial"].sum())
    ]
})

# =========================================================
# 7. SAVE REPORTS
# =========================================================

overall_summary.to_csv(
    OUTPUT_FOLDER / "qc_overall_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

cell_summary.to_csv(
    OUTPUT_FOLDER / "qc_by_model_condition.csv",
    index=False,
    encoding="utf-8-sig"
)

run_summary.to_csv(
    OUTPUT_FOLDER / "qc_by_run.csv",
    index=False,
    encoding="utf-8-sig"
)

df.loc[df["row_has_problem"]].to_csv(
    OUTPUT_FOLDER / "qc_problem_rows.csv",
    index=False,
    encoding="utf-8-sig"
)

# Optional clean subset for inspection.
# The original file remains unchanged.
passing_run_ids = run_summary.loc[
    run_summary["passes_all_quality_checks"],
    "run_id"
]

clean_df = df[df["run_id"].isin(passing_run_ids)].copy()

clean_df.to_csv(
    OUTPUT_FOLDER / "llm_data_passing_qc.csv",
    index=False,
    encoding="utf-8-sig"
)

# =========================================================
# 8. PRINT RESULTS
# =========================================================

print("\nOVERALL SUMMARY")
print(overall_summary.to_string(index=False))

print("\nRUNS BY MODEL AND CONDITION")
print(cell_summary.to_string(index=False))

problem_runs = run_summary[
    ~run_summary["passes_all_quality_checks"]
]

if problem_runs.empty:
    print("\nAll runs passed the quality checks.")
else:
    print("\nRUNS WITH QUALITY ISSUES")
    print(
        problem_runs[
            [
                "run_id",
                "model",
                "condition",
                "total_rows",
                "catch_trials",
                "quality_issue_reason"
            ]
        ].to_string(index=False)
    )

print("\nQuality-control reports created in:")
print(OUTPUT_FOLDER.resolve())