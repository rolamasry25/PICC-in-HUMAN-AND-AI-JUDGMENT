"""Observed ambiguous-proposal decisions. Place in the direct comparison folder.
Run python observed_direct_comparison.py. Select the original exports if prompted.
Requires pandas, numpy and matplotlib. All percentages pool actual decisions.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LABELS = {"human": "Humans", "gemini-2.5-flash": "Gemini 2.5 Flash",
          "gemini-2.5-pro": "Gemini 2.5 Pro", "gpt-4.1-mini": "GPT-4.1 mini",
          "gpt-5": "GPT-5"}
MODELS = list(LABELS)[1:]
MARKERS = dict(zip(LABELS, ["s", "o", "^", "D", "*"]))
# Condition colours and strokes follow the supplied Stable / Decreasing legend.
STYLES = {"stable": ("#2171A1", "-"), "decreasing": ("#A97800", "--")}


REQUIRED = ["condition", "category", "logical_trial", "item_id", "reject", "run_id"]


def delimiter(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
    for sep in (",", ";", "\t"):
        fields = next(csv.reader([header], delimiter=sep), [])
        if set(required).issubset(fields):
            return sep
    raise ValueError(f"{path} lacks the required trial-export columns.")


def trial_file(explicit, name, title, required):
    candidates = set()
    parents = [Path(explicit).expanduser()] if explicit else [HERE, *list(HERE.parents)[:2]]
    for parent in parents:
        folders = [parent]
        if name.startswith("rebuilt"):
            folders.extend(parent.glob("llm_levari_v7*"))
        for folder in folders:
            for path in folder.glob(name):
                if path.is_file():
                    try:
                        delimiter(path, required)
                    except (ValueError, OSError):
                        continue
                    candidates.add(path.resolve())
    if len(candidates) == 1:
        return candidates.pop()
    from tkinter import Tk, filedialog, messagebox
    root = Tk()
    root.withdraw()
    try:
        while True:
            choice = filedialog.askopenfilename(parent=root, title=f"{title}: select {name}",
                                                initialdir=HERE, filetypes=[("CSV files", "*.csv")])
            if not choice:
                raise SystemExit("File selection cancelled.")
            try:
                delimiter(Path(choice), required)
                return Path(choice)
            except (ValueError, OSError) as exc:
                messagebox.showerror(title, f"{exc}\nChoose the original {name}.", parent=root)
    finally:
        root.destroy()


TRIAL_COLS = ["run_id", "participant", "type", "trial", "item", "category",
              "response", "rt", "catch_ok", "condition", "response_format"]
RUN_COLS = ["run_id", "condition", "response_format"]


def read_export(path, columns):
    return pd.read_csv(path, sep=delimiter(path, columns), encoding="utf-8-sig",
                       usecols=columns, dtype={"participant": str})


def observed_humans(trial_path, run_path):
    raw = read_export(trial_path, TRIAL_COLS)
    runs = read_export(run_path, RUN_COLS)
    if runs.run_id.duplicated().any() or not raw.run_id.isin(runs.run_id).all():
        raise ValueError("The human trials and runs exports have inconsistent run IDs.")
    stamps = pd.to_numeric(runs.run_id.str.extract(r"^run_([0-9]+)_", expand=False),
                           errors="raise")
    cutoff = pd.Timestamp("2026-09-07 22:00:00+00:00").timestamp() * 1000
    runs = runs.assign(stamp=stamps).loc[stamps >= cutoff].sort_values(["stamp", "run_id"])
    grouped = raw.groupby("run_id")
    seen = set()
    retained = []
    for row in runs.itertuples():
        if row.run_id not in grouped.groups:
            continue
        block = grouped.get_group(row.run_id).sort_values("trial")
        stim = block.loc[block.type == "stim"].copy()
        catch = block.loc[block.type == "catch"]
        if len(block) != 53 or len(stim) != 50 or len(catch) != 3:
            continue
        if (block.trial.tolist() != list(range(1, 54)) or catch.trial.tolist() != [21, 42, 53]
                or block.participant.isna().any() or block.participant.nunique() != 1
                or row.response_format != "binary" or not block.response_format.eq("binary").all()
                or not block.condition.eq(row.condition).all()):
            raise ValueError(f"Inconsistent complete human run: {row.run_id}")
        participant = block.participant.iloc[0]
        if participant in seen:
            continue
        seen.add(participant)
        if row.run_id == "run_1789920259305_r28o9u":
            continue
        correct = pd.to_numeric(catch.catch_ok.astype(str).str.lower().replace({"true":"1","false":"0"}))
        response = pd.to_numeric(stim.response)
        rt = pd.to_numeric(stim.rt)
        if not response.isin([0, 1]).all() or not correct.isin([0, 1]).all() or not rt.ge(0).all():
            raise ValueError(f"Invalid response or reaction time in {row.run_id}")
        if (not correct.eq(1).all() or response.nunique() == 1
                or ((rt > 0) & (rt < 300)).mean() > .40 or (rt > 120000).mean() > .50):
            continue
        stim["logical_trial"] = np.arange(1, 51)
        stim["reject"] = response
        stim["item_id"] = stim["item"]
        stim["model"] = "human"
        retained.append(stim[REQUIRED + ["model"]])
    if not retained:
        raise ValueError("No complete human runs passed the original primary criteria.")
    return pd.concat(retained, ignore_index=True)


def collect(trial_path, run_path, llm_file):
    parts = []
    llm = read_export(llm_file, REQUIRED + ["model"])
    for path, is_human, data in [(trial_path, True, observed_humans(trial_path, run_path)),
                                 (llm_file, False, llm)]:
        counts = data.groupby("model").run_id.nunique().to_dict()
        expected = {"human": 95} if is_human else dict(zip(MODELS, [60, 60, 46, 52]))
        if counts != expected or data.duplicated(["model", "run_id", "logical_trial"]).any():
            raise ValueError(f"Unexpected primary sample in {path}: {counts}")
        if not data.reject.isin([0, 1]).all() or not data.logical_trial.between(1, 50).all():
            raise ValueError(f"Expected binary responses and experimental trials 1–50 in {path}")
        data = data[data.category.eq("ambiguous") &
                    (data.logical_trial.le(10) | data.logical_trial.ge(41))].copy()
        data["period"] = np.where(data.logical_trial.le(10), "early", "late")
        parts.append(data)
    trials = pd.concat(parts, ignore_index=True)
    keys = ["model", "condition"]
    counts = trials.groupby(keys + ["period"]).reject.agg(rejected="sum", decisions="size")
    counts["rate"] = 100 * counts.rejected / counts.decisions
    rates = counts.rate.unstack().reset_index()
    if len(rates) != 10 or rates.isna().any().any():
        raise ValueError("Missing observed condition or window.")
    rates["change"] = rates.late - rates.early
    effects = rates.pivot(index="model", columns="condition", values="change")
    effects["decreasing_minus_stable"] = effects.decreasing - effects.stable
    effects["difference_from_humans"] = effects.decreasing_minus_stable - effects.loc["human", "decreasing_minus_stable"]
    return counts, effects.loc[list(LABELS)]


def handle(model, condition):
    colour, line = STYLES[condition]
    return Line2D([], [], color=colour, ls=line, marker=MARKERS[model], ms=6,
                  lw=1.6, label=f"{LABELS[model]} · {condition.capitalize()}")


def plot_bars(effects, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for ax, model in zip(axes.flat, MODELS):
        ax.set_title(LABELS[model], loc="left", fontweight="bold")
        difference = effects.loc[model, "difference_from_humans"]
        ax.set_title(f"LLM − humans: {difference:+.1f} pp", loc="right", fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.18)
        ax.axhline(0, color=".40", lw=.9)
        handles = []
        for center, group in enumerate(("human", model)):
            for offset, condition in zip((-.18, .18), ("stable", "decreasing")):
                colour, line = STYLES[condition]
                position = center + offset
                change = effects.loc[group, condition]
                ax.bar(position, change, width=.29, facecolor=colour+"27",
                       edgecolor=colour, linestyle=line, lw=1.6)
                ax.plot(position, change, marker=MARKERS[group], color=colour, ms=7)
                handles.append(handle(group, condition))
        ax.set_xticks([0, 1], ["Humans", LABELS[model]])
        ax.set_xlim(-.48, 1.48)
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.14),
                  ncol=2, frameon=False, handlelength=2.3, numpoints=1, fontsize=8)
    fig.supylabel("Change in observed rejection (percentage points)", x=.015)
    fig.subplots_adjust(left=.10, right=.985, bottom=.18, top=.94, wspace=.23, hspace=.70)
    fig.text(.5, .025, "Bars show the final minus first 10 trials. LLM − humans compares "
             "the decreasing-minus-stable changes.", ha="center", fontsize=9)
    for extension in ("pdf", "png"):
        fig.savefig(output / f"observed_bars_by_group.{extension}", dpi=400, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human-dir")
    parser.add_argument("--llm-dir")
    args = parser.parse_args()
    human = trial_file(args.human_dir, "human_trials_final*.csv", "Human trials export", TRIAL_COLS)
    runs = trial_file(args.human_dir or human.parent, "human_runs_final*.csv", "Human runs export", RUN_COLS)
    llm = trial_file(args.llm_dir, "rebuilt_valid_218_normed.csv", "LLM v7 results", REQUIRED + ["model"])
    counts, effects = collect(human, runs, llm)
    output = HERE / "observed_comparison_figures"
    output.mkdir(exist_ok=True)
    counts.to_csv(output / "observed_counts.csv")
    effects.to_csv(output / "observed_contrasts.csv")
    plot_bars(effects, output)
    print(f"Figures saved in {output}")


if __name__ == "__main__":
    main()
