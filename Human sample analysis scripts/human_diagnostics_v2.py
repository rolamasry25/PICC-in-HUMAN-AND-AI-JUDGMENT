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

COLORS = {"stable": "#225c8a", "decreasing": "#be541d"}
WINDOWS = ["1–10", "11–20", "21–30", "31–40", "41–50"]
BLOCKS = ["1–20", "21–30", "31–40", "41–50"]


RAW_FIELDS = ["run_id", "condition", "category", "trial", "type", "item", "response", "block", "participant"]
PRIMARY_FIELDS = ["condition", "category", "unit_id", "logical_trial", "reject", "norm_mean", "block", "model"]


def inspect_file(path):
    import csv
    with path.open("rb") as stream:
        bom = stream.read(2)
    encoding = "utf-16" if bom in (bytes.fromhex("fffe"), bytes.fromhex("feff")) else "utf-8-sig"
    with path.open(encoding=encoding, newline="") as stream:
        report = stream.readline()
        skip = int(report.strip().lower().startswith("sep="))
        if skip:
            report = stream.readline()
    for separator in [",", ";", "\t"]:
        names = next(csv.reader([report], delimiter=separator), [])
        mapping = {n: n.strip().lower() for n in names}
        for fields in [PRIMARY_FIELDS, RAW_FIELDS]:
            if set(fields).issubset(mapping.values()):
                options = dict(sep=separator, encoding=encoding, skiprows=skip,
                               usecols=[n for n in names if mapping[n] in fields])
                return fields, options, mapping
    raise ValueError(f"{path.name}: expected standardized_human_primary.csv or human_trials_final_2026*.csv. "
                     f"Found header: {report.strip()[:220]}")


def load_data(supplied=None):
    folder = Path(__file__).resolve().parent
    path = Path(supplied) if supplied else folder / "human_trials_final_2026.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Place human_trials_final_2026.csv beside this script. Expected: {path}")
    fields, options, mapping = inspect_file(path)
    print("Reading human trials from", path)
    df = pd.read_csv(path, **options).rename(columns=mapping)
    if fields == RAW_FIELDS:
        df = prepare_raw(df)
    df = df.loc[:, PRIMARY_FIELDS].copy()
    if set(df.model.str.lower()) != {"human"}:
        raise ValueError("Expected human participant data.")
    df["model"] = "Human"
    counts = df.groupby("condition").unit_id.nunique().to_dict()
    if counts != {"stable": 44, "decreasing": 51}:
        raise ValueError(f"Unexpected human primary sample: {counts}. Check the selected input.")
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
    axes[1,0].set_ylabel("Rejection rate per participant (%)")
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

# Frozen inclusion decisions for the final human primary sample, from the run audit.
INCLUDED = {
    'run_1789909119750_tskaho',
    'run_1789999495958_oe3shm',
    'run_1790008437821_rww8c8',
    'run_1790008865656_w93k70',
    'run_1790013169329_6a3q4g',
    'run_1790014421791_x1d3bp',
    'run_1790016672501_nruijl',
    'run_1790021774149_17i3q5',
    'run_1790022505776_iuqgvl',
    'run_1790026825093_kxyjj6',
    'run_1790057566054_8oagsp',
    'run_1790072064645_ck8bmc',
    'run_1790085256352_fnem92',
    'run_1790219949455_s4zd3n',
    'run_1790239738897_wt8prn',
    'run_1790241763210_7vhlt5',
    'run_1790243640613_edt3tj',
    'run_1790245544467_bsmdw8',
    'run_1790261734185_pwukv7',
    'run_1790272441725_flkbzs',
    'run_1790337052043_9ffzxt',
    'run_1790680221984_b78hk7',
    'run_1790728257840_bjyzqw',
    'run_1790734651278_tek452',
    'run_1790751596567_thm6ew',
    'run_1790760343464_cv84t4',
    'run_1790779112632_ceunwz',
    'run_1790795031725_mmi13i',
    'run_1790812299539_q9a20i',
    'run_1790835469908_2fldpd',
    'run_1790842639337_ugs819',
    'run_1790889725588_b9gezc',
    'run_1790897273131_e3iu16',
    'run_1790933743344_uql0mh',
    'run_1790951635635_6p0yy0',
    'run_1791270061332_cdo113',
    'run_1791288379009_5gxm5p',
    'run_1791314510175_v1azy1',
    'run_1791492582237_p5qdvl',
    'run_1791549307858_71n3d6',
    'run_1791575905475_170fiq',
    'run_1791668017495_rr0jmq',
    'run_1791747369178_5osy56',
    'run_1791762746847_ldi2lm',
    'run_1791865527123_wfajy7',
    'run_1792133961472_ylv66a',
    'run_1792136844218_yjhoe7',
    'run_1792139923712_qd3rq0',
    'run_1792140581816_iro63z',
    'run_1792142863877_qdrjly',
    'run_1792143597009_xmcprq',
    'run_1792144401143_gz60yp',
    'run_1792150200390_r4np5v',
    'run_1792151119789_ilj5au',
    'run_1792157578075_bt6ulu',
    'run_1792164430534_rf5gji',
    'run_1792314629257_1ywrco',
    'run_1792338989060_gay625',
    'run_1792408078683_yk24nn',
    'run_1792429840092_pjfbic',
    'run_1792512473994_dq2f9y',
    'run_1792512526272_7pcrar',
    'run_1792512678010_119yq5',
    'run_1792517131529_5fyhyk',
    'run_1792522547305_bfo7kd',
    'run_1792550143835_478um1',
    'run_1792555636332_no03jg',
    'run_1792559557304_a62xqt',
    'run_1792563880446_5njhvu',
    'run_1792574394512_9ypzzu',
    'run_1792575930854_gwk6gq',
    'run_1792581317162_fhxqjs',
    'run_1792593169342_zwfzxk',
    'run_1792594677455_hu2qav',
    'run_1792595500538_9ky6ty',
    'run_1792598099126_bk13ui',
    'run_1792606885905_0ony7o',
    'run_1792607418464_x95nvq',
    'run_1792612591549_22hxe8',
    'run_1792617727067_c03wkp',
    'run_1792627330108_xyzizg',
    'run_1792627343593_0bd3v9',
    'run_1792628929873_n8qmka',
    'run_1792645851156_bgntak',
    'run_1792654003471_fv0lb3',
    'run_1792660932337_7fdgxc',
    'run_1792665381126_wkbsbn',
    'run_1792668429454_irk5s4',
    'run_1792672114247_ztp1o0',
    'run_1792681246448_1rtyoc',
    'run_1792706824078_k7qw0t',
    'run_1792786758974_yu8b39',
    'run_1792854116568_fxzzlh',
    'run_1792885735809_xbkesf',
    'run_1792902926508_3363px',
}

def prepare_raw(df):
    df = df.loc[df.run_id.isin(INCLUDED) & df.type.eq("stim")].copy()
    if set(df.run_id) != INCLUDED:
        raise ValueError("Some retained study runs are missing. Select the final export with 261 runs.")
    if df.duplicated(["run_id", "trial"]).any():
        raise ValueError("Duplicate human trial position.")
    df = df.sort_values(["run_id", "trial"])
    df["logical_trial"] = df.groupby("run_id").cumcount()+1
    df["reject"] = pd.to_numeric(df.response)
    df["unit_id"] = df.participant
    df["model"] = "Human"
    df["norm_mean"] = pd.to_numeric(df["item"]).map(NORM_MEAN)
    return df

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?")
    args = parser.parse_args()
    data, folder = load_data(args.csv)
    output = folder / "human_diagnostics_v2_output"
    for subset in ["ambiguous", "all"]:
        plot_rates(data, output, subset=subset)
    print("Saved plots and tables in", output)


if __name__ == "__main__":
    main()
