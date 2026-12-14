"""Standalone thesis analysis. Run this file from its results folder; optional argument: input CSV."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.stats import shapiro
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FILES = {"Human": "standardized_human_primary.csv", "LLM": "rebuilt_valid_218_normed.csv"}
MODELS = ["gemini-2.5-flash", "gemini-2.5-pro", "gpt-4.1-mini", "gpt-5"]
COLORS = {"stable": "#225c8a", "decreasing": "#be541d"}
WINDOWS = ["1–10", "11–20", "21–30", "31–40", "41–50"]
BLOCKS = ["1–20", "21–30", "31–40", "41–50"]


def pick_file(kind, supplied):
    if supplied:
        return Path(supplied)
    folder = Path(__file__).resolve().parent
    patterns = (["human_trials_final_2026*.csv"] if kind == "Human" else ["llm_data_passing_qc*.csv"])
    for pattern in patterns + [FILES[kind]]:
        matches = list(folder.glob(pattern))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            break
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()
    selected = filedialog.askopenfilename(title="Select the " + kind + " trial CSV",
                                          initialdir=folder, filetypes=[("CSV", "*.csv")])
    root.destroy()
    if not selected:
        raise SystemExit("No file selected.")
    return Path(selected)


def load_data(kind, supplied=None):
    path = pick_file(kind, supplied)
    columns = pd.read_csv(path, nrows=0).columns
    needed = ["condition", "category", "unit_id", "logical_trial", "reject", "norm_mean", "block", "model"]
    if set(needed).issubset(columns):
        df = pd.read_csv(path, usecols=needed)
    else:
        df = read_raw(path)
    if kind == "Human":
        if set(df.model.str.lower()) != {"human"}:
            raise ValueError("Expected human data.")
        df["model"] = "Human"
    expected = {"Human": 95} if kind == "Human" else dict(zip(MODELS, [60, 60, 46, 52]))
    counts = df.groupby("model").unit_id.nunique().to_dict()
    if counts != expected or set(df.condition) != set(COLORS):
        raise ValueError(f"Unexpected primary sample: {counts}. Check the selected input.")
    if df.isna().any().any() or not df.reject.isin([0, 1]).all() or not df.norm_mean.between(1, 7).all():
        raise ValueError("Missing or invalid trial values.")
    df["window"] = (df.logical_trial - 1) // 10
    units = df.groupby(["model", "unit_id"])
    if (df.duplicated(["model", "unit_id", "logical_trial"]).any() or
            not units.size().eq(50).all() or not units.condition.nunique().eq(1).all() or
            not df.logical_trial.isin(range(1, 51)).all() or
            not np.array_equal(df.block, np.maximum(1, df.window))):
        raise ValueError("Expected 50 unique experimental trials and the original four blocks.")
    df["score"] = 8 - df.norm_mean
    return df, Path(__file__).resolve().parent


def bootstrap_counts(k, n, rng):
    """Resample complete units, retaining each unit's whole trajectory."""
    draws = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=10000)
    sums, totals = draws @ k, draws @ n
    rates = np.divide(100.0 * sums, totals, out=np.full(sums.shape, np.nan), where=totals > 0)
    occupied = n.sum(axis=0) > 0
    ci = np.full((2, n.shape[1]), np.nan)
    ci[:, occupied] = np.nanpercentile(rates[:, occupied], [2.5, 97.5], axis=0)
    return ci


def counts_by_unit(rows, ids, levels, key):
    idx = pd.MultiIndex.from_product([ids, levels], names=["unit_id", key])
    cells = rows.groupby(["unit_id", key], observed=True).reject.agg(["sum", "size"]).reindex(idx, fill_value=0)
    return tuple(cells[col].to_numpy().reshape(len(ids), len(levels)) for col in ["sum", "size"])


def export_frame(rows, path, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def plot_rates(df, output, subset="ambiguous", design_blocks=False):
    output.mkdir(parents=True, exist_ok=True)
    models = list(df.model.unique())
    labels = BLOCKS if design_blocks else WINDOWS
    key = "block" if design_blocks else "window"
    levels = range(1, 5) if design_blocks else range(5)
    rng = np.random.default_rng(20261130)
    jitter = np.random.default_rng(824)
    fig, axes = plt.subplots(2, len(models), squeeze=False, sharey="row", sharex=True,
                             figsize=(5.8 if len(models)==1 else 15.5, 6.4))
    stats, individuals = [], []
    for column, model in enumerate(models):
        top, bottom = axes[:, column]
        top.set_title(model, fontsize=12)
        for condition, color in COLORS.items():
            group = df[(df.model == model) & (df.condition == condition)]
            ids = group.unit_id.unique()
            rows = group if subset == "all" else group[group.category == "ambiguous"]
            k, n = counts_by_unit(rows, ids, levels, key)
            ci = bootstrap_counts(k, n, rng)
            pooled = 100*k.sum(axis=0)/n.sum(axis=0)
            offset = -.14 if condition == "stable" else .14
            x = np.arange(len(labels)) + offset
            top.plot(x, pooled, "o-", color=color, markersize=4, lw=1.3)
            top.vlines(x, ci[0], ci[1], color=color)
            for j, label in enumerate(labels):
                valid = n[:, j] > 0
                vals = 100*k[valid, j]/n[valid, j]
                q1, med, q3 = np.percentile(vals, [25, 50, 75])
                spread = q3-q1
                low, high = q1-1.5*spread, q3+1.5*spread
                flags = (vals < low) | (vals > high)
                test = shapiro(vals) if len(vals)>=3 and np.ptp(vals)>0 else (np.nan,np.nan)
                stats.append(dict(model=model,condition=condition,window=label,units=len(vals),
                    missing_units=len(ids)-len(vals),judgments=n[:,j].sum(),rejections=k[:,j].sum(),
                    pooled_pct=pooled[j],ci95_low_pct=ci[0,j],ci95_high_pct=ci[1,j],
                    unit_mean_pct=vals.mean(),median_pct=med,q1_pct=q1,q3_pct=q3,iqr_pp=spread,
                    sd_pp=vals.std(ddof=1),variance_pp_squared=vals.var(ddof=1),
                    min_pct=vals.min(),max_pct=vals.max(),outlier_lower_fence=low,
                    outlier_upper_fence=high,outliers=int(flags.sum()),shapiro_W=test[0],shapiro_p=test[1]))
                individuals.extend(dict(model=model,condition=condition,window=label,unit_id=uid,
                    rejections=ki,judgments=ni,rate_pct=v,flagged_outlier=bool(f))
                    for uid,ki,ni,v,f in zip(ids[valid],k[valid,j],n[valid,j],vals,flags))
                bottom.boxplot(vals,positions=[x[j]],widths=.20,manage_ticks=False,showfliers=False,
                    patch_artist=True,boxprops=dict(facecolor=color,alpha=.22),
                    medianprops=dict(color=color),whiskerprops=dict(color=color),capprops=dict(color=color))
                xx=x[j]+jitter.uniform(-.08,.08,len(vals))
                bottom.scatter(xx[~flags],vals[~flags],s=8,color=color,alpha=.45)
                bottom.scatter(xx[flags],vals[flags],s=26,color="#85213e",marker="x")
        bottom.set_xticks(range(len(labels)),labels,rotation=25 if len(models)>1 else 0)
        for ax in [top,bottom]:
            ax.set_ylim(-5,105)
            ax.grid(axis="y",alpha=.16)
            ax.spines[["right","top"]].set_visible(False)
    axes[0,0].set_ylabel("Pooled rejection rate (%)\n95% bootstrap CI")
    axes[1,0].set_ylabel("Rejection rate per run (%)")
    fig.supxlabel("Experimental trials")
    fig.suptitle(("Ambiguous proposals" if subset=="ambiguous" else "All proposals")+" | Observed rejection",fontsize=16)
    handles=[Line2D([],[],color=c,marker="o",label=s.title()) for s,c in COLORS.items()]
    handles.append(Line2D([],[],color="#85213e",marker="x",ls="",label="Box-plot outlier"))
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.944),ncol=3,frameon=False)
    fig.subplots_adjust(top=.80,bottom=.16,left=.14 if len(models)==1 else .07,right=.98,hspace=.11)
    prefix=("design_blocks" if design_blocks else "trial_windows")+"_"+subset
    fig.savefig(output/(prefix+".png"),dpi=180)
    plt.close(fig)
    export_frame(stats,output/(prefix+"_statistics.csv"))
    export_frame(individuals,output/(prefix+"_unit_rates.csv"))
    print(output/prefix)



# Fixed pretest means from the Study 7 item lookup used in this thesis.
NORM_MEAN = {
    233: 5.318309859,
    292: 2.396551724,
    241: 5.508474576,
    313: 2.101694915,
    353: 1.949152542,
    275: 4.836065574,
    194: 6.586206897,
    250: 5.950819672,
    308: 1.644067797,
    232: 5.483333333,
    290: 2.586206897,
    184: 6.508474576,
    332: 2.694915254,
    108: 6.568965517,
    217: 5.169491525,
    176: 6.796610169,
    288: 5.189655172,
    338: 3.310344828,
    234: 6.637931034,
    363: 2.433333333,
    255: 6.770491803,
    224: 5.881355932,
    165: 6.557377049,
    183: 6.448275862,
    265: 5.627118644,
    293: 3.677966102,
    306: 2.352112676,
    268: 2.655737705,
    143: 6.655172414,
    329: 2.406779661,
    196: 6.594366197,
    345: 3.694915254,
    266: 3.491525424,
    153: 6.633333333,
    175: 6.6,
    252: 2.711864407,
    242: 6.576271186,
    220: 4.75,
    325: 5.131147541,
    167: 6.590163934,
    245: 4.949152542,
    230: 4.98245614,
    274: 6.491525424,
    113: 6.733333333,
    305: 2.75,
    210: 5.557377049,
    198: 5.101694915,
    261: 5.706896552,
    342: 4.916666667,
    238: 6.4,
    362: 1.474576271,
    211: 3.983333333,
    347: 3.796610169,
    283: 5.949152542,
    270: 5.534482759,
    289: 5.305084746,
    257: 5.620689655,
    326: 3.389830508,
    371: 3.131147541,
    155: 6.655737705,
    226: 5.683333333,
    221: 6.440677966,
    115: 6.440677966,
    214: 6.465517241,
    201: 5.898305085,
    373: 2.327586207,
    355: 3.183333333,
    280: 6.333333333,
    244: 6.610169492,
    103: 6.779661017,
    323: 4.603448276,
    343: 3.103448276,
    202: 5.431034483,
    327: 2.502808989,
    303: 3.620689655,
    277: 5.491525424,
    118: 6.474576271,
    127: 6.423728814,
    272: 6.355932203,
    315: 5.050847458,
    337: 3.033333333,
    354: 2.0,
    109: 6.644067797,
    312: 4.677966102,
    164: 6.830508475,
    131: 6.525423729,
    179: 6.704918033,
    346: 1.288135593,
    189: 5.983333333,
    223: 5.542372881,
    285: 4.120689655,
    296: 4.229508197,
    341: 3.603448276,
    140: 6.724137931,
    352: 2.93442623,
    256: 3.051724138,
    205: 5.847457627,
    248: 3.288135593,
    365: 2.966101695,
    207: 5.655737705,
    231: 6.62295082,
    177: 6.482758621,
    173: 5.796610169,
    215: 5.866666667,
    172: 6.482758621,
    204: 6.508474576,
    278: 6.360655738,
    310: 3.224137931,
    236: 5.93442623,
    203: 6.0,
    372: 2.796610169,
    218: 5.850282486,
    367: 3.413793103,
    160: 6.666666667,
    335: 5.016949153,
    321: 2.918032787,
    182: 6.542372881,
    208: 6.216666667,
    314: 1.833333333,
    351: 3.06779661,
    247: 4.65,
    166: 6.593220339,
    158: 6.786885246,
    133: 6.568965517,
    145: 6.661016949,
    219: 5.271186441,
    273: 5.551724138,
    307: 2.93220339,
    111: 6.590163934,
    142: 6.4,
    276: 5.186440678,
    147: 5.883333333,
    192: 2.68852459,
    243: 5.830508475,
    320: 1.423728814,
    294: 1.557377049,
    163: 6.627118644,
    304: 4.034482759,
    135: 6.508474576,
    200: 5.862068966,
    334: 3.333333333,
    301: 3.610169492,
    317: 3.65,
    298: 2.881355932,
    264: 6.533333333,
    107: 6.813559322,
    331: 1.983606557,
    171: 6.465517241,
    181: 6.666666667,
    105: 6.557377049,
    348: 3.084745763,
    359: 2.01754386,
    364: 1.677966102,
    260: 4.966101695,
    263: 4.983050847,
    349: 3.288135593,
    229: 3.406779661,
    271: 5.711864407,
    330: 4.796610169,
    122: 6.457627119,
    222: 5.931034483,
    284: 5.948275862,
    350: 4.915254237,
    262: 5.491525424,
    269: 3.457627119,
    139: 6.724137931,
    344: 2.711864407,
    206: 6.325842697,
    291: 2.593220339,
    129: 6.770491803,
    267: 5.103448276,
    322: 2.406779661,
    333: 3.266666667,
    324: 2.491525424,
    369: 2.948275862,
    146: 6.442622951,
    295: 2.3,
    212: 5.677966102,
    286: 5.06779661,
    366: 3.689655172,
    159: 6.389830508,
    319: 4.216666667,
    151: 6.610169492,
    144: 6.542372881,
    162: 6.644067797,
    191: 5.517241379,
    358: 3.949152542,
    258: 5.627118644,
    336: 5.033898305,
    110: 6.428571429,
    168: 6.474576271,
    213: 5.98245614,
    186: 6.65,
    281: 5.881355932,
    237: 4.305084746,
    254: 5.983606557,
    297: 1.898305085,
    152: 6.576271186,
    279: 5.31147541,
    302: 3.137931034,
    300: 3.75,
    225: 5.85,
    228: 5.442622951,
    360: 3.2,
    188: 6.655172414,
    249: 5.327868852,
    185: 6.5,
    240: 6.482758621,
    361: 2.416666667,
    216: 6.603448276,
    199: 3.033898305,
    116: 6.63559322,
    124: 6.344262295,
    253: 5.491803279,
    299: 1.288135593,
    318: 3.06557377,
    197: 6.779661017,
    246: 5.542372881,
    251: 5.655172414,
    328: 2.706896552,
    340: 2.508474576,
    149: 6.721311475,
    235: 5.694915254,
    239: 5.157894737,
    227: 6.180327869,
    287: 5.950819672,
    178: 6.483333333,
    368: 3.590163934,
    316: 2.344827586,
    309: 4.706896552,
    339: 4.949152542,
    120: 6.440677966,
    126: 6.6,
    101: 6.508522727,
    356: 3.033333333,
    370: 2.393442623,
    209: 5.603448276,
    357: 2.793103448,
    137: 6.355932203,
    311: 3.116666667,
    157: 6.603448276,
    125: 6.683333333,
    138: 6.661016949,
    106: 6.661016949,
    170: 6.583333333,
    112: 6.706896552,
    102: 6.66011236,
    193: 6.482758621,
    150: 6.482758621,
    128: 6.627118644,
    114: 6.644067797,
    123: 6.491525424,
    259: 6.568965517,
    119: 6.694915254,
    154: 6.5,
    156: 6.590163934,
    141: 6.508474576,
    195: 6.637640449,
    148: 6.491525424,
    104: 6.745762712,
    282: 6.55,
    190: 6.517241379,
    130: 6.644067797,
    117: 6.627118644,
    136: 6.559322034,
    169: 6.603448276,
    134: 6.516666667,
    132: 6.627118644,
    187: 6.224137931,
    174: 6.533333333,
    121: 6.508474576,
    161: 6.796610169,
    180: 6.672131148,
}

def read_raw(path):
    fields = ["model", "run_id", "condition", "category", "logical_trial", "block",
              "item_id", "binary_numeric", "is_catch_numeric"]
    df = pd.read_csv(path, usecols=fields)
    df = df.loc[df.is_catch_numeric.eq(0)].copy()
    df["reject"] = pd.to_numeric(df.binary_numeric)
    df["unit_id"] = df.model + "." + df.run_id
    df["norm_mean"] = pd.to_numeric(df.item_id).map(NORM_MEAN)
    return df

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?")
    args = parser.parse_args()
    data, folder = load_data("LLM", args.csv)
    output = folder / "llm_diagnostics_output"
    for subset in ["ambiguous", "all"]:
        plot_rates(data, output, subset=subset)
    print("Saved plots and tables in", output)


if __name__ == "__main__":
    main()
