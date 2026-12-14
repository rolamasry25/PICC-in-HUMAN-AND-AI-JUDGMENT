"""Two Shapiro-Wilk tests on participant rejection rates across all 50 proposals."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
from scipy.stats import shapiro


def participant_rates(path):
    data = pd.read_csv(path)
    if "model" not in data and {"run_id", "participant", "type", "trial", "response"}.issubset(data.columns):
        audit_path = path.with_name("run_inclusion_audit.csv")
        primary_path = path.with_name("standardized_human_primary.csv")
        if audit_path.is_file():
            audit = pd.read_csv(audit_path, usecols=["run_id", "in_primary"])
            flags = audit.in_primary.astype(str).str.strip().str.lower()
            if not flags.isin(["true", "false", "1", "0"]).all() or audit.run_id.duplicated().any():
                raise ValueError("Invalid inclusion decisions in run_inclusion_audit.csv.")
            retained = set(audit.loc[flags.isin(["true", "1"]), "run_id"])
        elif primary_path.is_file():
            retained = set(pd.read_csv(primary_path, usecols=["run_id"]).run_id)
        else:
            raise ValueError("Place run_inclusion_audit.csv or standardized_human_primary.csv beside the raw export.")
        data = data.loc[data.run_id.isin(retained) & data.type.eq("stim")].copy()
        if set(data.run_id) != retained or data.trial.isna().any() or data.duplicated(["run_id", "trial"]).any():
            raise ValueError("The export must contain the retained runs with distinct trial positions.")
        data = data.sort_values(["run_id", "trial"])
        data["logical_trial"] = data.groupby("run_id").cumcount() + 1
        data["unit_id"] = data.participant
        data["reject"] = pd.to_numeric(data.response)
        data["model"] = "human"
    if not data["model"].str.lower().eq("human").all():
        raise ValueError("Select the human primary sample.")
    ids = ["condition", "unit_id"]
    if data[ids].isna().any().any():
        raise ValueError("Missing condition or participant ID.")
    if "logical_trial" in data:
        if (not data.logical_trial.isin(range(1, 51)).all()
                or data.duplicated(["unit_id", "logical_trial"]).any()
                or not data.reject.isin([0, 1]).all()):
            raise ValueError("Expected distinct experimental trials with binary judgments.")
        totals = data.groupby(ids).reject.agg(rejections="sum", judgments="size")
    else:
        windows = {f"{start}–{start + 9}" for start in range(1, 51, 10)}
        if (not data.window.isin(windows).all() or data.duplicated(["unit_id", "window"]).any()
                or not data.judgments.eq(10).all() or not data.rejections.isin(range(11)).all()):
            raise ValueError("Select trial_windows_all_unit_rates.csv for all proposals.")
        totals = data.groupby(ids)[["rejections", "judgments"]].sum()

    if (not totals.judgments.eq(50).all() or totals.index.get_level_values("unit_id").has_duplicates
            or totals.groupby(level="condition").size().to_dict() != {"stable": 44, "decreasing": 51}):
        raise ValueError("Expected 44 stable and 51 decreasing participants with 50 trials each.")
    return 100 * totals.rejections / totals.judgments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", help="Path to the primary trials or all-proposals unit rates.")
    path = parser.parse_args().csv
    if path is None:
        folder = Path(__file__).resolve().parent
        names = ["human_trials_final_2026.csv", "standardized_human_primary.csv"]
        path = next((folder / name for name in names if (folder / name).is_file()), None)
        if path is None:
            parser.error("Place human_trials_final_2026.csv or standardized_human_primary.csv beside this script.")
    rates = participant_rates(path)
    results = []
    for condition in ["stable", "decreasing"]:
        values = rates.xs(condition, level="condition")
        w, p = shapiro(values)
        results.append(dict(condition=condition, participants=len(values), shapiro_W=w, p_unadjusted=p))
    table = pd.DataFrame(results)
    print(table.to_string(index=False))
    output = Path(__file__).resolve().with_name("shapiro_human_by_condition.csv")
    table.to_csv(output, index=False)
    print(f"Saved {output}")
    fig, axes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(9, 6), layout="constrained")
    for ax, row, color in zip(axes, results, ["#286286", "#ad5429"]):
        values = rates.xs(row["condition"], level="condition")
        counts = values.round().astype(int).value_counts().reindex(range(0, 101, 2), fill_value=0)
        ax.bar(counts.index, counts, width=1.7, color=color)
        ax.set_title(f"{row['condition'].capitalize()} (n={len(values)})   W={row['shapiro_W']:.3f}, p={row['p_unadjusted']:.3f}", loc="left")
        ax.set_ylabel("Participants")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[-1].set_xticks(range(0, 101, 10))
    axes[-1].set_xlabel("Proposals rejected per participant (% of 50)")
    image = output.with_suffix(".png")
    fig.savefig(image, dpi=180)
    print(f"Saved {image}")
    plt.show()


if __name__ == "__main__":
    main()
