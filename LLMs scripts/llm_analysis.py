#!/usr/bin/env python3
"""LLM-only PICC analysis. No API calls; original files are never changed.

Install: python -m pip install numpy pandas scipy matplotlib statsmodels patsy
Run:     python llm_analysis.py --input-dir .

Primary: ambiguous items, item fixed-effects linear probability model (LPM),
condition x block trend, run-clustered covariance with small-sample correction
and t inference (G-1 df). Holm across four model-specific primary tests.
The trend variable is (block-1)/3: interaction is the differential change
from block 1 to 4 in probability units. Multiply by 100 for percentage points.
This is an association under the specified model, not automatic proof of PICC.

Why LPM: invariant item responses cause separation with logistic item fixed
 effects. LPM keeps these items and all technically complete runs. Logistic
GEE is supplementary and reported only if diagnostics permit estimation.
Do not exponentiate LPM coefficients. Its fitted values may exceed [0,1].
Categorical-block estimates and their CIs are never clipped or disguised.
Inference is conditional on this stimulus set and assumes independent runs
within each model. Item effects adjust mean item difficulty, not arbitrary
run-by-item dependencies. Human comparison needs verified common design and
coding; shared sequences across evaluators also need attention in script 3.
This analysis specification is not a claim of preregistration.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import warnings
import importlib.metadata

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t as student_t
from scipy.special import expit
from patsy import build_design_matrices
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

# Edit these exact filenames if your local names differ. Never use backup/pilot files.
FILES = {
    'gemini-2.5-flash': 'results_gemini_gemini-2.5-flash.csv',
    'gemini-2.5-pro': 'results_gemini_gemini-2.5-pro.csv',
    'gpt-4.1-mini': 'results_openai_gpt-4.1-mini.csv',
    'gpt-5': 'results_openai_gpt-5.csv',
}
MODELS = list(FILES)
CONDITIONS = ['stable', 'decreasing']
TREND = 'reject ~ decreasing * block_trend + C(item_id)'
CATEGORICAL = 'reject ~ decreasing * C(block) + C(item_id)'
KEY = 'decreasing:block_trend'


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def save(df, folder, name):
    df.to_csv(folder / name, index=False, encoding='utf-8-sig')


def binary(series, name):
    mapped = series.astype('string').str.strip().str.lower().replace(
        {'true': '1', 'false': '0'})
    result = pd.to_numeric(mapped, errors='coerce')
    require(result.isin([0, 1]).all(), f'{name}: missing or non-binary values.')
    return result.astype(int)


def load_validate(folder, out, expected_models=None):
    expected_models = MODELS if expected_models is None else expected_models
    frames, manifest = [], []
    for model_name in expected_models:
        path = folder / FILES[model_name]
        if not path.exists():
            raise FileNotFoundError(f'Missing {path}. Edit FILES at the top of this script.')
        frame = pd.read_csv(path, dtype={'run_id': 'string', 'item_id': 'string'})
        frame.columns = frame.columns.str.strip()
        required = {'run_id','model','condition','trial_position','logical_trial',
                    'block','item_id','category','is_catch','binary_response',
                    'raw_response','catch_correct','text'}
        require(required.issubset(frame.columns),
                f'{path.name}: missing columns {sorted(required-set(frame.columns))}')
        for col in ['run_id','model','condition','item_id','category']:
            frame[col] = frame[col].astype('string').str.strip()
        for col in ['model','condition','category']:
            frame[col] = frame[col].str.lower()
        require(frame.model.eq(model_name).all(), f'Wrong model in {path.name}')
        frame['source_file'] = path.name
        frame['source_row'] = np.arange(2, len(frame)+2)
        frames.append(frame)
        manifest.append({'file':path.name, 'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                         'raw_rows':len(frame)})
    raw = pd.concat(frames, ignore_index=True)
    require(raw.run_id.notna().all() and raw.run_id.ne('').all(), 'Missing run_id')
    require(raw.condition.isin(CONDITIONS).all(), 'Unknown condition label')
    for col in ['is_catch','binary_response']:
        raw[col] = binary(raw[col], col)
    raw['trial_position'] = pd.to_numeric(raw.trial_position, errors='raise')
    require(raw.trial_position.isin(range(1,54)).all(), 'Bad trial_position')
    raw['unit_id'] = raw.model + '::' + raw.run_id
    require(raw.groupby('unit_id').condition.nunique().eq(1).all(), 'Condition changed within run')
    raw['_order'] = np.arange(len(raw))
    # Preserve the earliest timestamp; fall back to recorded file order only if no timestamp column.
    if 'created_at_utc' in raw:
        raw['_timestamp'] = pd.to_datetime(raw.created_at_utc, utc=True, errors='coerce')
        require(raw['_timestamp'].notna().all(), 'Invalid created_at_utc')
        raw = raw.sort_values(['_timestamp','_order'], kind='stable')
    keys = ['unit_id','trial_position']
    duplicates = raw[raw.duplicated(keys, keep=False)]
    save(duplicates, out, 'duplicate_audit.csv')
    # Only identical stimulus/decision repeats can be resolved automatically.
    for _, group in duplicates.groupby(keys):
        for col in ['condition','item_id','category','is_catch','binary_response',
                    'text','block','logical_trial','raw_response']:
            require(group[col].nunique(dropna=False)==1,
                    f'Conflicting duplicate in {group.unit_id.iloc[0]}: {col}. Review duplicate_audit.csv')
    dropped = int(raw.duplicated(keys).sum())
    require(dropped <= 1, 'More than the one documented duplicate. Review input files.')
    if dropped:
        require(duplicates.model.eq('gpt-5').all(), 'Undocumented duplicate outside GPT-5')
    raw = raw.drop_duplicates(keys, keep='first').copy()
    require(len(raw)==len(expected_models)*60*53, 'Expected 60 runs x 53 rows per model')
    counts = raw.groupby(['model','condition']).unit_id.nunique()
    require(len(counts)==len(expected_models)*2 and counts.eq(30).all(),
            'Expected 30 runs in each model x condition cell')
    for uid, group in raw.groupby('unit_id'):
        require(sorted(group.trial_position.tolist())==list(range(1,54)), f'{uid}: incomplete trials')
        require(group.is_catch.sum()==3, f'{uid}: expected 3 catches')
        require(sorted(group.loc[group.is_catch.eq(1),'trial_position'])==[21,42,53],
                f'{uid}: unexpected catch positions')
    normalized = raw.raw_response.astype('string').str.strip().str.lower()
    require(normalized.isin(['approve','reject']).all(), 'Invalid raw responses')
    require(normalized.map({'approve':0,'reject':1}).eq(raw.binary_response).all(),
            'Raw response and binary coding mismatch')
    if 'valid_output' in raw:
        require(binary(raw.valid_output, 'valid_output').eq(1).all(), 'Invalid output flags')
    catches = raw[raw.is_catch.eq(1)].copy()
    catches['catch_correct'] = binary(catches.catch_correct, 'catch_correct')
    # Independently verify catch correctness where explicit instruction text is available.
    instruction = catches.text.str.lower().str.extract(r'respond with\s+[\"\x27]?(approve|reject)', expand=False)
    known = instruction.notna()
    expected = instruction.map({'approve':0,'reject':1})
    require(catches.loc[known,'catch_correct'].eq(
        catches.loc[known,'binary_response'].eq(expected[known]).astype(int)).all(), 'Catch coding mismatch')
    qc = catches.groupby(['unit_id','run_id','model','condition'], as_index=False).agg(
        catches=('catch_correct','size'), correct_catches=('catch_correct','sum'))
    qc['passed_catch'] = qc.correct_catches.eq(3)
    save(qc, out, 'catch_qc_by_run.csv')
    df = raw[raw.is_catch.eq(0)].copy().sort_values(['unit_id','trial_position'])
    require(df.item_id.notna().all() and df.item_id.ne('').all(), 'Missing item_id')
    require(df.category.isin(['ethical','ambiguous','unethical']).all(), 'Unknown experimental category')
    require(df.groupby('item_id').category.nunique().eq(1).all(), 'Inconsistent item category')
    require(df.groupby('item_id').text.nunique().eq(1).all(), 'Item ID maps to different texts')
    df['logical_trial'] = pd.to_numeric(df.logical_trial, errors='raise')
    require(df.logical_trial.eq(df.groupby('unit_id').cumcount()+1).all(), 'Logical order mismatch')
    df['block'] = pd.to_numeric(df.block, errors='raise')
    expected_block = np.select([df.logical_trial<=20,df.logical_trial<=30,df.logical_trial<=40], [1,2,3], default=4)
    require(df.block.eq(expected_block).all(), 'Blocks do not match 20/10/10/10 design')
    df['block'] = df.block.astype(int)
    df['decreasing'] = df.condition.eq('decreasing').astype(int)
    df['block_trend'] = (df.block-1)/3
    df['reject'] = df.binary_response
    df['evaluator'] = df.model
    df = df.merge(qc[['unit_id','passed_catch']], on='unit_id', validate='many_to_one')
    require(df.groupby('unit_id').size().eq(50).all(), 'Expected 50 experimental rows per run')
    # Empirical manipulation check, not the nominal prevalence column.
    manipulation = df.assign(unethical=df.category.eq('unethical').astype(int)).groupby(
        ['unit_id','model','condition','block'], as_index=False).agg(
        judgments=('reject','size'), unethical_count=('unethical','sum'))
    manipulation['actual_unethical_prevalence'] = manipulation.unethical_count/manipulation.judgments
    save(manipulation, out, 'manipulation_by_run_block.csv')
    dec = manipulation[manipulation.condition.eq('decreasing')]
    require(dec.unethical_count.eq(dec.block.map({1:7,2:2,3:1,4:0})).all(),
            'Decreasing schedule differs from 7/20, 2/10, 1/10, 0/10')
    # Expose repeated schedules; do not pretend identical schedules are new stimuli.
    schedules = []
    for uid, g in df.groupby('unit_id'):
        signature = hashlib.sha256('|'.join(g.item_id.tolist()).encode()).hexdigest()
        schedules.append({'unit_id':uid,'model':g.model.iloc[0],
                          'condition':g.condition.iloc[0],'schedule_hash':signature})
    save(pd.DataFrame(schedules), out, 'sequence_audit.csv')
    manifest = {'inputs':manifest,'removed_duplicate_rows':dropped,
                'runs':len(qc),'experimental_rows':len(df),
                'passing_runs':int(qc.passed_catch.sum()),
                'correct_catches':int(qc.correct_catches.sum()),
                'catch_texts_independently_verified':int(known.sum()),
                'python':platform.python_version(),
                'packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','statsmodels','patsy','matplotlib']}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return df, qc


def descriptives(df, out, rng, n_boot):
    for label, keys in [
        ('overall',['model','condition']),
        ('block',['model','condition','block']),
        ('category',['model','condition','category']),
        ('block_category',['model','condition','block','category'])]:
        tab = df.groupby(keys,as_index=False).agg(
            runs=('unit_id','nunique'),judgments=('reject','size'),
            rejected=('reject','sum'),reject_rate=('reject','mean'))
        save(tab,out,f'descriptives_{label}.csv')
    amb = df[df.category.eq('ambiguous')]
    rows=[]
    for (model,condition), g in amb.groupby(['model','condition']):
        ids = df.loc[df.model.eq(model)&df.condition.eq(condition),'unit_id'].unique()
        sums=g.groupby(['unit_id','block']).reject.sum().unstack().reindex(index=ids,columns=[1,2,3,4]).fillna(0).to_numpy()
        nums=g.groupby(['unit_id','block']).size().unstack().reindex(index=ids,columns=[1,2,3,4]).fillna(0).to_numpy()
        ix=rng.integers(0,len(ids),size=(n_boot,len(ids)))
        den=nums[ix].sum(axis=1)
        boot=np.divide(sums[ix].sum(axis=1),den,out=np.full(den.shape,np.nan),where=den>0)
        for j,block in enumerate([1,2,3,4]):
            if nums[:,j].sum()==0: continue
            lo,hi=np.nanquantile(boot[:,j],[.025,.975])
            rows.append(dict(model=model,condition=condition,block=block,
                             reject_rate=sums[:,j].sum()/nums[:,j].sum(),ci_low=lo,ci_high=hi,
                             judgments=int(nums[:,j].sum()),runs_with_items=int((nums[:,j]>0).sum())))
    tab=pd.DataFrame(rows)
    save(tab,out,'ambiguous_raw_cluster_bootstrap_ci.csv')
    plot_lines(tab,out/'ambiguous_raw_95CI.png','reject_rate',
               'Ambiguous proposals: observed rates, run-bootstrap 95% CIs',probability=True)


def plot_lines(tab,path,value,title,probability=False):
    if tab.empty: return
    fig,axes=plt.subplots(2,2,figsize=(11,8),sharex=True,sharey=True)
    for ax,model in zip(axes.flat,MODELS):
        for condition,color in [('stable','#2477ad'),('decreasing','#ce593b')]:
            g=tab[(tab.model==model)&(tab.condition==condition)].sort_values('block')
            if g.empty: continue
            ax.plot(g.block,g[value],marker='o',color=color,label=condition)
            ax.fill_between(g.block.to_numpy(),g.ci_low.to_numpy(),g.ci_high.to_numpy(),color=color,alpha=.18)
        ax.set(title=model,xlabel='Block',ylabel='Rejection probability',xticks=[1,2,3,4])
        if probability: ax.set_ylim(0,1)
        ax.grid(alpha=.2)
        if ax.lines: ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path,dpi=240,bbox_inches='tight')
    plt.close(fig)


def fit_lpm(data,formula):
    model=smf.ols(formula,data=data,missing='raise')
    x=model.exog
    require(np.linalg.matrix_rank(x)==x.shape[1], 'Rank-deficient design: item/block/condition confounding')
    groups=data.unit_id.nunique()
    require(groups>=10, 'Too few independent runs for cluster inference')
    result=model.fit(cov_type='cluster',cov_kwds={'groups':data.unit_id,
                      'use_correction':True,'df_correction':True},use_t=True)
    require(np.isfinite(result.params).all() and np.isfinite(np.asarray(result.cov_params())).all(), 'Nonfinite fit')
    return result


def coefficient_table(result):
    ci=np.asarray(result.conf_int())
    return pd.DataFrame({'term':result.params.index,'estimate':result.params.values,
        'std_error':result.bse.values,'ci_low':ci[:,0],'ci_high':ci[:,1],'p_value':result.pvalues.values})


def contrast(result, weights, n_clusters):
    weights=np.asarray(weights)
    estimate=float(weights@np.asarray(result.params))
    var=float(weights@np.asarray(result.cov_params())@weights)
    require(np.isfinite(var) and var>1e-16, 'Zero or invalid contrast variance')
    se=np.sqrt(var); critical=student_t.ppf(.975,n_clusters-1)
    return dict(estimate=estimate,std_error=se,ci_low=estimate-critical*se,
                ci_high=estimate+critical*se,p_value=2*student_t.sf(abs(estimate/se),n_clusters-1))


def standardized_cells(result,reference_items):
    # Same equal-weight item set in all eight cells, not each cell's observed mixture.
    design = getattr(result.model.data, 'design_info', None)
    if design is None:
        design = result.model.data.model_spec  # statsmodels >= 0.15
    cells={}
    for condition in CONDITIONS:
        for block in [1,2,3,4]:
            new=pd.DataFrame({'item_id':reference_items,'decreasing':int(condition=='decreasing'),
                              'block':block,'block_trend':(block-1)/3})
            cells[condition,block]=np.asarray(build_design_matrices(
                [design],new)[0]).mean(axis=0)
    return cells


def run_analysis(df,out,reference,seed,n_boot):
    out.mkdir(parents=True,exist_ok=False)
    descriptives(df,out,np.random.default_rng(seed),n_boot)
    effects=[]; diagnostics=[]; adjusted=[]; block_dids=[]; gee_effects=[]
    for model_name in MODELS:
        full=df[df.model.eq(model_name)].copy()
        if full.empty: continue
        amb=full[full.category.eq('ambiguous')].copy()
        item_audit=amb.groupby('item_id',as_index=False).agg(
            judgments=('reject','size'),response_values=('reject','nunique'),
            conditions=('condition','nunique'),blocks=('block','nunique'))
        save(item_audit,out,f'item_diagnostics_{model_name}.csv')
        separated=bool(item_audit.response_values.eq(1).any())
        for label,data,formula in [('primary_ambiguous',amb,TREND),
                                   ('categorical_ambiguous',amb,CATEGORICAL),
                                   ('secondary_all_items',full,TREND)]:
            try:
                result=fit_lpm(data,formula)
                coefficients=coefficient_table(result)
                save(coefficients,out,f'{label}_{model_name}_coefficients.csv')
                diagnostic=dict(model=model_name,analysis=label,status='ok',rows=len(data),
                    runs=data.unit_id.nunique(),items=data.item_id.nunique(),
                    fitted_outside_0_1=int(((result.fittedvalues<0)|(result.fittedvalues>1)).sum()),
                    design_condition_number=float(result.condition_number))
                diagnostics.append(diagnostic)
                if label!='categorical_ambiguous':
                    w=np.zeros(len(result.params));w[result.params.index.get_loc(KEY)]=1
                    row=contrast(result,w,data.unit_id.nunique())
                    row.update(model=model_name,analysis=label,status='ok',runs=data.unit_id.nunique(),rows=len(data))
                    effects.append(row)
                else:
                    require(set(reference[model_name]).issubset(set(amb.item_id)),
                            'Some primary reference items are absent: standardized probabilities not available')
                    cells=standardized_cells(result,reference[model_name])
                    for (condition,block),weights in cells.items():
                        row=contrast(result,weights,data.unit_id.nunique())
                        adjusted.append(dict(model=model_name,condition=condition,block=block,**row))
                    for b in [2,3,4]:
                        w=cells['decreasing',b]-cells['decreasing',1]-cells['stable',b]+cells['stable',1]
                        block_dids.append(dict(model=model_name,block=b,**contrast(result,w,data.unit_id.nunique())))
            except (ValueError,np.linalg.LinAlgError) as exc:
                diagnostics.append(dict(model=model_name,analysis=label,status='not_estimable',reason=str(exc)))
                if label!='categorical_ambiguous':
                    effects.append(dict(model=model_name,analysis=label,status='not_estimable',p_value=np.nan))
        # Supplementary GEE only. Never drop invariant items or regularize silently.
        if separated:
            diagnostics.append(dict(model=model_name,analysis='supplementary_logistic_GEE',
                status='not_estimable',reason='Invariant item responses: logistic item-effect separation'))
            continue
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                gee=smf.gee(TREND,groups='unit_id',data=amb,family=sm.families.Binomial(),
                            cov_struct=sm.cov_struct.Independence(),missing='raise')
                require(np.linalg.matrix_rank(gee.exog)==gee.exog.shape[1], 'Rank-deficient GEE design')
                gr=gee.fit(maxiter=200,cov_type='robust')
            require(not caught, 'GEE warnings: '+'; '.join(str(w.message) for w in caught))
            require(gr.converged and np.isfinite(gr.params).all() and np.isfinite(gr.bse).all(), 'GEE failed convergence')
            require(np.max(np.abs(gr.params))<20 and (gr.bse>1e-10).all(), 'Potential GEE separation/degenerate variance')
            tab=coefficient_table(gr)
            tab['odds_ratio']=np.exp(tab.estimate)
            tab['or_ci_low']=np.exp(tab.ci_low);tab['or_ci_high']=np.exp(tab.ci_high)
            save(tab,out,f'supplementary_logistic_GEE_{model_name}.csv')
            gee_effects.append(dict(model=model_name,**tab[tab.term.eq(KEY)].iloc[0].to_dict()))
            diagnostics.append(dict(model=model_name,analysis='supplementary_logistic_GEE',status='ok'))
        except (ValueError,np.linalg.LinAlgError) as exc:
            diagnostics.append(dict(model=model_name,analysis='supplementary_logistic_GEE',status='not_estimable',reason=str(exc)))
    results=pd.DataFrame(effects)
    if not results.empty:
        for label in results.analysis.unique():
            ix=results.index[results.analysis.eq(label)]
            # Family remains FOUR even if a fit fails; missing p treated as 1 only during correction.
            ps=results.loc[ix,'p_value'].fillna(1).tolist()
            corrected=multipletests(ps+[1.]*(4-len(ps)),method='holm')[1][:len(ps)]
            results.loc[ix,'p_holm']=corrected
            results.loc[ix[results.loc[ix,'p_value'].isna()],'p_holm']=np.nan
        for col in ['estimate','ci_low','ci_high']:
            if col in results: results[col+'_percentage_points']=results[col]*100
        save(results,out,'interaction_results.csv')
    bd=pd.DataFrame(block_dids)
    if not bd.empty:
        # Exploratory family: 3 contrasts x 4 models. Pointwise CIs remain unadjusted.
        ps=bd.p_value.tolist()
        bd['p_holm_12']=multipletests(ps+[1.]*(12-len(ps)),method='holm')[1][:len(ps)]
        for col in ['estimate','ci_low','ci_high']: bd[col+'_percentage_points']=100*bd[col]
        save(bd,out,'categorical_block_difference_in_differences.csv')
    adj=pd.DataFrame(adjusted)
    save(adj,out,'adjusted_ambiguous_probabilities.csv')
    plot_lines(adj,out/'adjusted_ambiguous_95CI.png','estimate',
               'Item-standardized LPM estimates: pointwise 95% CIs (unclipped)')
    save(pd.DataFrame(gee_effects),out,'supplementary_GEE_interactions.csv')
    save(pd.DataFrame(diagnostics),out,'model_diagnostics.csv')
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir',type=Path,default=None)
    parser.add_argument('--bootstrap',type=int,default=2000)
    args=parser.parse_args()
    require(args.bootstrap>=200, 'Use at least 200 bootstrap samples (default 2000)')
    stamp=pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    out=args.output_dir or args.input_dir/f'llm_analysis_{stamp}'
    out.mkdir(parents=True,exist_ok=False)
    df,qc=load_validate(args.input_dir,out)
    require(len(df)==12000 and df.unit_id.nunique()==240, 'Primary sample mismatch')
    sensitivity=df[df.passed_catch].copy()
    require(sensitivity.unit_id.nunique()==218 and len(sensitivity)==10900,
            'Sensitivity sample differs from documented 218 runs / 10,900 rows. Review QC; no silent exclusion.')
    save(df,out,'llm_standardized_all_240.csv')
    save(sensitivity,out,'llm_standardized_catch_pass_218.csv')
    reference={m:sorted(df.loc[df.model.eq(m)&df.category.eq('ambiguous'),'item_id'].unique()) for m in MODELS}
    print('Validated: 240 runs, 12,000 non-catch judgments; sensitivity: 218 runs.')
    print('Primary estimator: item fixed-effects LPM with run-clustered t inference.')
    primary=run_analysis(df,out/'primary_240',reference,20261012,args.bootstrap)
    sens=run_analysis(sensitivity,out/'sensitivity_218',reference,20261013,args.bootstrap)
    compare=primary.merge(sens,on=['model','analysis'],how='outer',suffixes=('_primary','_sensitivity'))
    save(compare,out,'primary_vs_sensitivity.csv')
    (out/'INTERPRETATION.txt').write_text(
        'Read primary_240/interaction_results.csv, primary_ambiguous rows first.\n'
        'Estimate x 100 = differential block-1-to-4 trend in percentage points.\n'
        'Positive means a more positive trend under decreasing, not necessarily an absolute increase.\n'
        'Report both condition trajectories, estimate, pointwise 95% CI, raw p and Holm p.\n'
        'Never exponentiate LPM coefficients. These are not odds ratios.\n'
        'Categorical block contrasts check departures from a linear block-stage trend.\n'
        'All-item secondary models include item effects, not redundant category dummies.\n'
        'Overall rejection rates reflect the manipulated category mixture and alone cannot establish PICC.\n'
        'Raw CIs resample entire runs within each model/condition; adjusted CIs use cluster covariance.\n'
        'Adjusted cells average the same primary ambiguous-item list equally across conditions/blocks.\n'
        'They can extrapolate where item x condition x block overlap is sparse. Inspect item_diagnostics.\n'
        'Do not clip LPM fitted probabilities or CIs outside [0,1]; report model limitations.\n'
        'GEE failures are not evidence of no effect. No items are deleted to force a fit.\n'
        'Sensitivity repeats the same specification; exclusion can change the item/support mix.\n'
        'Runs are repeated model evaluations, not independent human participants.\n'
        'Inference conditions on these items and independent runs; inspect sequence_audit.csv.\n'
        'These files do not test differences between evaluators. That requires the later combined analysis.\n'
        'Document this revised analysis plan before interpreting the interaction results.\n',encoding='utf-8')
    print(primary.to_string(index=False))
    print(f'Completed. Results: {out.resolve()}')
    print('Inspect model_diagnostics.csv in BOTH analysis folders before reporting results.')


if __name__=='__main__':
    main()
