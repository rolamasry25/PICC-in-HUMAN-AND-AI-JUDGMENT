import pandas as pd
import firebase_admin
from firebase_admin import credentials, firestore


# Connect to Firebase
cred = credentials.Certificate(
    r"C:\Users\pc\Desktop\VUB\Firebase\firebase_key.json"
)

firebase_admin.initialize_app(cred)
db = firestore.client()


# Read all documents from the "runs" collection
runs_ref = db.collection("runs")
docs = runs_ref.stream()


# Lists for storing the exported data
runs_rows = []
trials_rows = []


for document in docs:
    run = document.to_dict() or {}
    run_id = run.get("run_id", document.id)

    # Run-level data: one row per participant/run
    runs_rows.append({
        "run_id": run_id,
        "condition": run.get("condition"),
        "response_format": run.get("response_format"),
        "duration_ms": run.get("duration_ms"),
        "qualityFlags": ",".join(run.get("qualityFlags") or [])
    })

    # Trial-level data: one row per response
    for trial in run.get("trials") or []:
        row = dict(trial)
        row["run_id"] = run_id
        trials_rows.append(row)


# Convert the lists to DataFrames
runs_df = pd.DataFrame(runs_rows)
trials_df = pd.DataFrame(trials_rows)


# Save using new filenames, without overwriting the old files
runs_df.to_csv(
    "human_runs_final_2026.csv",
    index=False,
    encoding="utf-8-sig"
)

trials_df.to_csv(
    "human_trials_final_2026.csv",
    index=False,
    encoding="utf-8-sig"
)


# Confirmation and row counts
print("Export finished successfully.")
print(f"Number of runs exported: {len(runs_df)}")
print(f"Number of trials exported: {len(trials_df)}")
print("Created files:")
print("- human_runs_final_2026.csv")
print("- human_trials_final_2026.csv")