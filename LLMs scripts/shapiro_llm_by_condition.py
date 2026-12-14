"""Place beside rebuilt_valid_218_normed.csv and run with Python."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
from scipy.stats import shapiro


def main():
    folder = Path(__file__).resolve().parent
    cols = ["model", "run_id", "condition", "logical_trial", "reject", "is_catch_numeric"]
    data = pd.read_csv(folder / "rebuilt_valid_218_normed.csv", usecols=cols)
    if data.isna().any().any() or not data.is_catch_numeric.isin([0, 1]).all():
        raise ValueError("Missing or invalid trial data.")
    trials = data.loc[data.is_catch_numeric.eq(0)]
    keys = ["model", "run_id"]
    groups = trials.groupby(keys)
    if (not trials.reject.isin([0, 1]).all() or not trials.logical_trial.isin(range(1, 51)).all()
            or trials.duplicated(keys + ["logical_trial"]).any() or not groups.size().eq(50).all()
            or not groups.condition.nunique().eq(1).all()):
        raise ValueError("Each run must have 50 unique binary experimental judgments in one condition.")
    rates = trials.groupby(["model", "condition", "run_id"]).reject.sum().mul(2).rename("rate_pct").reset_index()
    models = sorted(rates.model.unique())
    conditions = ["stable", "decreasing"]
    if (len(rates) != 218 or len(models) != 4
            or set(zip(rates.model, rates.condition)) != {(m, c) for m in models for c in conditions}):
        raise ValueError("Expected the retained sample of 218 runs across four models and two conditions.")

    fig, panels = plt.subplots(2, len(models), figsize=(15, 6), sharex=True, sharey=True, layout="constrained")
    results = []
    for col, model in enumerate(models):
        for row, condition in enumerate(conditions):
            values = rates.loc[(rates.model == model) & (rates.condition == condition), "rate_pct"]
            w, p = shapiro(values) if len(values) >= 3 and values.nunique() > 1 else (float("nan"), float("nan"))
            results.append(dict(model=model, condition=condition, runs=len(values), shapiro_W=w, p_unadjusted=p))
            counts = values.value_counts().reindex(range(0, 101, 2), fill_value=0)
            ax = panels[row, col]
            ax.bar(counts.index, counts, width=1.8, color=["#286286", "#ad5429"][row])
            ax.set_title(f"{model} | {condition}\nn={len(values)}, W={w:.3f}, p={p:.3g}", fontsize=10)
            ax.set_xticks(range(0, 101, 20))
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            if col == 0:
                ax.set_ylabel("Number of runs")
    fig.supxlabel("Proposals rejected per run (% of 50)")
    fig.suptitle("Distribution of LLM rejection rates across all proposals")
    table = pd.DataFrame(results)
    table.to_csv(folder / "shapiro_llm_by_condition.csv", index=False)
    fig.savefig(folder / "shapiro_llm_by_condition.png", dpi=180)
    print(table.to_string(index=False))
    plt.show()


if __name__ == "__main__":
    main()
