import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

MODELS = {
    "gemini-2.5-flash": ("Gemini 2.5 Flash", "o", 30, 30),
    "gemini-2.5-pro": ("Gemini 2.5 Pro", "^", 30, 30),
    "gpt-4.1-mini": ("GPT-4.1 mini", "s", 20, 26),
    "gpt-5": ("GPT-5", "*", 27, 25),
}
CONDITIONS = {"stable": ("#226BA2", "-", -.14), "decreasing": ("#AA7A00", "--", .14)}
WINDOWS = ["1–10", "11–20", "21–30", "31–40", "41–50"]


def load_runs(path):
    trials = pd.read_csv(path, usecols=["model", "condition", "run_id", "logical_trial",
                                       "binary_numeric", "is_catch_numeric"])
    assert trials.is_catch_numeric.isin([0, 1]).all(), "Invalid catch indicator"
    trials = trials.loc[trials.is_catch_numeric.eq(0)].copy()
    keys = ["model", "condition", "run_id"]
    assert not trials.isna().any().any(), "Missing trial data"
    assert trials.binary_numeric.isin([0, 1]).all(), "Expected binary rejection scores"
    assert trials.logical_trial.isin(range(1, 51)).all(), "Unexpected trial position"
    assert not trials.duplicated(keys + ["logical_trial"]).any(), "Duplicate trial"
    assert trials.groupby(keys).size().eq(50).all(), "Incomplete run"
    expected = {(m, c): n for m, (_, _, stable, decreasing) in MODELS.items()
                for c, n in zip(CONDITIONS, [stable, decreasing])}
    assert trials.groupby(keys[:2]).run_id.nunique().to_dict() == expected, "Check primary sample"
    trials["window"] = (trials.logical_trial.astype(int) - 1) // 10
    return trials.groupby(keys + ["window"]).binary_numeric.mean().unstack("window") * 100


def summarise(values):
    q1, q3 = values.quantile([.25, .75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flags = (values < lower) | (values > upper)
    return dict(runs=len(values), mean_pct=values.mean(), sd_pp=values.std(ddof=1),
                q1_pct=q1, q3_pct=q3, lower_fence_pct=lower, upper_fence_pct=upper,
                outlier_count=int(flags.sum())), flags


def create_outputs(path, output):
    rates = load_runs(path)
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex=True, sharey=True)
    stats, flagged = [], []
    rng = np.random.default_rng(20261130)
    jitter = np.random.default_rng(824)
    for col, (model, (name, marker, _, _)) in enumerate(MODELS.items()):
        top, bottom = axes[:, col]
        top.set_title(name)
        for condition, (color, line, offset) in CONDITIONS.items():
            group = rates.loc[(model, condition)]
            x = np.arange(5) + offset
            # One draw resamples whole runs across all five windows.
            counts = rng.multinomial(len(group), np.full(len(group), 1 / len(group)), size=10000)
            ci = np.percentile(counts @ group.to_numpy() / len(group), [2.5, 97.5], axis=0)
            top.plot(x, group.mean(), color=color, linestyle=line, marker=marker)
            top.vlines(x, *ci, color=color)
            for i, window in enumerate(WINDOWS + ["1–50"]):
                # Equal-size windows give each of the 50 trials equal weight.
                vals = group[i] if i < 5 else group.mean(axis=1)
                row, flags = summarise(vals)
                stats.append(dict(model=name, condition=condition, trials=window, **row))
                flagged.extend(dict(model=name, condition=condition, trials=window,
                                    run_id=run, rate_pct=value) for run, value in vals[flags].items())
                if i == 5:
                    continue
                bottom.boxplot(vals, positions=[x[i]], widths=.2, manage_ticks=False,
                               showfliers=False, patch_artist=True,
                               boxprops=dict(facecolor=color, alpha=.22),
                               medianprops=dict(color=color), whiskerprops=dict(color=color),
                               capprops=dict(color=color))
                xx = x[i] + jitter.uniform(-.08, .08, len(vals))
                bottom.scatter(xx[~flags], vals[~flags], marker=marker, s=12, color=color, alpha=.5)
                bottom.scatter(xx[flags], vals[flags], marker="D", s=24, facecolors="white",
                               edgecolors="#252525", linewidths=.9, zorder=4)
        bottom.set_xticks(range(5), WINDOWS)
        for ax in (top, bottom):
            ax.set_ylim(-5, 105)
            ax.grid(axis="y", alpha=.16)
            ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].set_ylabel("Pooled rejection rate (%)\n95% bootstrap CI")
    axes[1, 0].set_ylabel("Rejection rate per run (%)")
    handles = [Line2D([], [], color=c, linestyle=line, label=name.title())
               for name, (c, line, _) in CONDITIONS.items()]
    handles.append(Line2D([], [], color="#252525", marker="D", markerfacecolor="white",
                          linestyle="none", label="Outliers"))
    fig.suptitle("All proposals | Observed rejection")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .94), ncol=3, frameon=False)
    fig.supxlabel("Experimental trials")
    fig.subplots_adjust(left=.065, right=.985, bottom=.13, top=.80, hspace=.12)
    fig.savefig(output / "LLM_boxplots.png", dpi=300)
    plt.close(fig)
    pd.DataFrame(stats).to_csv(output / "LLM_SD_summary.csv", index=False)
    pd.DataFrame(flagged, columns=["model", "condition", "trials", "run_id", "rate_pct"]).to_csv(
        output / "LLM_outliers.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("rebuilt_valid_218_normed.csv"))
    parser.add_argument("--output", type=Path, default=Path("llm_boxplot_results"))
    args = parser.parse_args()
    create_outputs(args.csv, args.output)
