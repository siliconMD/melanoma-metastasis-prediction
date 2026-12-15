"""Fail-closed independent reconciliation of the four aligned sensitivities.

This module never writes into an analysis run.  It validates completed private
runs and, only after every check succeeds, writes aggregate tables and a
machine-readable manifest into a new private finalizer-bundle directory.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config,metrics,reporting,validation
from .storage import PACKAGE,atomic,digest,read_json,write_json


EXPECTED={
    'race':dict(n=56_420,events=694,sets=('primary_with_race',),jobs=35),
    'known-race':dict(n=53_186,events=694,sets=('known_race_with_race',),jobs=35),
    'c449':dict(n=57_336,events=1_218,sets=('c449_with_site','c449_without_site'),jobs=70),
    'no-year':dict(n=56_420,events=694,sets=('primary_without_year',),jobs=35),
}
TUNED={'spline_lr','random_forest','mlp','catboost','tabicl'}
CRITICAL_RELEASE_SOURCES=('config.py','validation.py','metrics.py','models.py','pipeline.py','ensembles.py','reporting.py','scheduler.py','storage.py','raw_cohort.py','cohort.py','eligibility.py')


def require(root,name):
    path=root/name
    if not path.is_file():raise ValueError(f'Incomplete run {root.name}: missing {name}')
    return path


def same(actual,expected,tolerance=1e-12,label='values'):
    try:np.testing.assert_allclose(actual,expected,rtol=0,atol=tolerance,equal_nan=True)
    except AssertionError as exc:raise ValueError('Reconciliation mismatch: '+label) from exc


def identical(actual,expected,label='values'):
    try:np.testing.assert_array_equal(np.asarray(actual),np.asarray(expected))
    except AssertionError as exc:raise ValueError('Reconciliation mismatch: '+label) from exc


def read_table(path,allow_empty=False):
    try:return pd.read_csv(path,float_precision='round_trip')
    except pd.errors.EmptyDataError:
        if allow_empty:return pd.DataFrame()
        raise


def validate_primary(path):
    root=Path(path).expanduser().resolve()
    manifest=read_json(require(root,'manifest.json'));assembly=read_json(require(root,'assembly.json'));verified=read_json(require(root,'independent_verification.json'))
    if verified.get('status')!='verified':raise ValueError('Primary run is not independently verified')
    if (manifest.get('n'),manifest.get('events'),manifest.get('outer_folds'))!=(56_420,694,5):raise ValueError('Unexpected primary dimensions')
    checks=((require(root,'cohort.csv.gz'),manifest.get('cohort_sha256')),(require(root,'folds.csv.gz'),manifest.get('folds_sha256')),(require(root,'predictions.csv.gz'),assembly.get('predictions_sha256')),(root/'manifest.json',verified.get('manifest_sha256')))
    for file,expected in checks:
        if not expected or digest(file)!=expected:raise ValueError('Primary artifact hash mismatch: '+file.name)
    if verified.get('cohort_sha256')!=manifest['cohort_sha256'] or verified.get('predictions_sha256')!=assembly['predictions_sha256']:
        raise ValueError('Primary verification record does not match artifacts')
    cohort=read_table(root/'cohort.csv.gz');folds=read_table(root/'folds.csv.gz');pred=read_table(root/'predictions.csv.gz')
    keys=['source_row_index',validation.GROUP,'outcome_m1','outer_fold']
    if len(cohort)!=56_420 or not cohort.source_row_index.is_unique or not folds.source_row_index.is_unique:raise ValueError('Invalid primary row identity')
    for key in keys:identical(pred[key].astype(str),folds[key].astype(str),label='primary prediction/fold '+key)
    if folds.groupby(validation.GROUP).outer_fold.nunique().max()!=1:raise ValueError('Primary exact-record group crosses outer folds')
    return dict(root=root,manifest=manifest,assembly=assembly,cohort=cohort,folds=folds,pred=pred)


def validate_source_provenance(manifest):
    recorded=manifest.get('source_hashes')
    if not isinstance(recorded,dict) or not recorded:raise ValueError('Missing training-source hash manifest')
    for name in CRITICAL_RELEASE_SOURCES:
        if name not in recorded:raise ValueError('Training manifest lacks critical source: '+name)
        if digest(PACKAGE/name)!=recorded[name]:raise ValueError('Release/training critical source mismatch: '+name)


def metric_vector(frame,column):
    return metrics.weighted_metrics(metrics.plan(frame.outcome_m1.to_numpy(int),frame[column].to_numpy(float),frame.source_row_index.to_numpy()),np.ones(len(frame)))


def validate_jobs(root,manifest,cohort,folds,pred):
    if len(manifest['jobs'])!=EXPECTED[manifest['analysis']]['jobs']:raise ValueError('Unexpected job count')
    if len({job['id'] for job in manifest['jobs']})!=len(manifest['jobs']):raise ValueError('Duplicate job identifier')
    for job in manifest['jobs']:
        ident=job['id'];record=read_json(require(root,ident+'.json'))
        if record.get('status')!='complete' or record.get('job')!=job:raise ValueError('Incomplete/mismatched job record: '+ident)
        for suffix,key in (('.npz','prediction_sha256'),('.pkl.gz','model_sha256')):
            if digest(require(root,ident+suffix))!=record.get(key):raise ValueError('Changed job artifact: '+ident+suffix)
        train=np.flatnonzero(folds.outer_fold.to_numpy(int)!=job['fold']);query=np.flatnonzero(folds.outer_fold.to_numpy(int)==job['fold'])
        if set(cohort.iloc[train][validation.GROUP])&set(cohort.iloc[query][validation.GROUP]):raise ValueError('Outer group leakage: '+ident)
        with np.load(root/(ident+'.npz')) as saved:
            same(saved['source_rows'],cohort.iloc[query].source_row_index,label=ident+' outer rows')
            probability=saved['probabilities']
            if probability.shape!=(len(query),) or not np.isfinite(probability).all() or np.any((probability<0)|(probability>1)):raise ValueError('Invalid OOF probability: '+ident)
            assembled=pred.loc[query,job['set_id']+' | '+job['family']].to_numpy(float)
            same(probability,assembled,label=ident+' assembled OOF prediction')
            if job['family'] in TUNED:
                same(saved['inner_source_rows'],cohort.iloc[train].source_row_index,label=ident+' inner rows')
                inner=validation.splits(cohort.iloc[train],3,config.SEED+100+job['fold']);candidates=config.candidates(job['family'])
                if len(record.get('candidates',()))!=len(candidates):raise ValueError('Candidate count changed: '+ident)
                for index,(logged,parameters) in enumerate(zip(record['candidates'],candidates)):
                    if logged.get('parameters')!=parameters:raise ValueError('Candidate parameters changed: '+ident)
                    cache=require(root,ident+f'.candidate{index}.npz')
                    if digest(cache)!=logged.get('prediction_sha256'):raise ValueError('Candidate cache changed: '+ident)
                    with np.load(cache) as candidate:
                        same(candidate['source_rows'],cohort.iloc[train].source_row_index,label=ident+' candidate rows')
                        values=candidate['probabilities'];scores=[metrics.weighted_metrics(metrics.plan(cohort.iloc[train].iloc[b].outcome_m1.to_numpy(int),values[b],cohort.iloc[train].iloc[b].source_row_index.to_numpy()),np.ones(len(b)))[0] for _,b in inner]
                        same(scores,logged['inner_ap'],label=ident+' inner AP')
                        same(np.mean(scores),logged['mean_inner_ap'],label=ident+' mean inner AP')
                        if index==record['selected_candidate']:same(saved['inner_oof'],values,label=ident+' selected inner OOF')
                if job['family']!='tabicl':
                    expected=max(range(len(candidates)),key=lambda i:record['candidates'][i]['mean_inner_ap'])
                    if record['selected_candidate']!=expected or record['selected_parameters']!=candidates[expected]:raise ValueError('Selection used information outside training criterion: '+ident)
            elif record.get('selected_candidate')!=0 or record.get('selected_parameters')!=config.candidates(job['family'])[0]:raise ValueError('Fixed model configuration changed: '+ident)


def validate_reports(root,manifest,pred):
    report=read_json(require(root,'report_status.json'))
    if report.get('status')!='main_report_complete' or report.get('draws')!=config.BOOTSTRAP_DRAWS:raise ValueError('Report is incomplete')
    for name,expected in report.get('outputs',{}).items():
        if digest(require(root,name))!=expected:raise ValueError('Changed report artifact: '+name)
    main=read_table(require(root,'main_results.csv'));fold=read_table(require(root,'fold_results.csv'));paired=read_table(require(root,'paired_comparisons.csv'))
    contrast_path=root/'sensitivity_comparisons.csv'
    if contrast_path.is_file():contrasts=read_table(contrast_path,allow_empty=True)
    elif manifest.get('analysis') in EXPECTED:raise ValueError('Incomplete sensitivity run: missing sensitivity_comparisons.csv')
    else:contrasts=pd.DataFrame()
    active=tuple(manifest['active_sets']);expected_rows=len(active)*len(config.MAIN_MODELS)
    if len(main)!=expected_rows or len(fold)!=expected_rows*5:raise ValueError('Unexpected report row count')
    boots={};points={}
    for sid in active:
        for model in config.MAIN_MODELS:
            column=sid+' | '+model;vectors=[]
            for k in range(5):
                subset=pred.loc[pred.outer_fold.eq(k)];value=metric_vector(subset,column);vectors.append(value)
                row=fold.loc[fold.set_id.eq(sid)&fold.model.eq(config.DISPLAY[model])&fold.fold.eq(k)]
                if len(row)!=1:raise ValueError('Missing/duplicate fold metric row')
                same(row[metrics.METRICS].iloc[0].to_numpy(float),value,label=column+' fold metrics')
            point=np.mean(vectors,axis=0);points[column]=point;pooled=metric_vector(pred,column)
            cache=require(root,sid+'__'+model+'.bootstrap.npz')
            with np.load(cache) as stored:
                if str(stored['predictions_sha256'])!=read_json(root/'assembly.json')['predictions_sha256']:raise ValueError('Stale bootstrap cache')
                samples=stored['values'].copy()
            if samples.shape!=(config.BOOTSTRAP_DRAWS,len(metrics.METRICS)) or not np.isfinite(samples).all():raise ValueError('Invalid bootstrap cache')
            boots[column]=samples;ci=np.quantile(samples,[.025,.975],axis=0)
            row=main.loc[main.set_id.eq(sid)&main.model.eq(config.DISPLAY[model])]
            if len(row)!=1:raise ValueError('Missing/duplicate main metric row')
            for j,metric in enumerate(metrics.METRICS):same(row[[f'mean_fold_{metric}',f'mean_fold_{metric}_lower95',f'mean_fold_{metric}_upper95',f'pooled_{metric}']].iloc[0].to_numpy(float),[point[j],ci[0,j],ci[1,j],pooled[j]],label=column+' '+metric)
            same(row.pooled_expected_observed.iloc[0],pred[column].sum()/pred.outcome_m1.sum(),label=column+' E:O')
            calibration=metrics.calibration(pred.outcome_m1.to_numpy(int),pred[column].to_numpy(float))
            if row.calibration_status.iloc[0]!=calibration['calibration_status']:raise ValueError('Calibration status mismatch')
            for key in ('calibration_intercept','calibration_slope','calibration_logit_clipped_n'):same(row[key].iloc[0],calibration[key],tolerance=1e-9,label=column+' '+key)
    for sid in active:
        ap_indices=[];ap_nominal=[]
        for model in ('ebm','mlp','ensemble'):
            name=sid+' | '+model;reference=sid+' | lr';delta=boots[name]-boots[reference];estimate=points[name]-points[reference];ci=np.quantile(delta,[.025,.975],axis=0)
            for j,metric in enumerate(metrics.METRICS):
                row=paired.loc[paired.set_id.eq(sid)&paired.model.eq(config.DISPLAY[model])&paired.metric.eq('mean_fold_'+metric)]
                if len(row)!=1:raise ValueError('Missing/duplicate paired row')
                pvalue=float((1+np.sum(np.abs(delta[:,j]-estimate[j])>=abs(estimate[j])))/(len(delta)+1))
                same(row[['difference','lower95','upper95','nominal_p']].iloc[0].to_numpy(float),[estimate[j],ci[0,j],ci[1,j],pvalue],label=name+' paired '+metric)
                if metric=='ap':ap_indices.append(row.index[0]);ap_nominal.append(pvalue)
        same(paired.loc[ap_indices,'holm_p'].to_numpy(float),reporting.holm_adjust(ap_nominal),label=sid+' Holm AP')
    return dict(main=main,fold=fold,paired=paired,contrasts=contrasts,points=points)


def validate_run(path,analysis):
    root=Path(path).expanduser().resolve();manifest=read_json(require(root,'manifest.json'));contract=EXPECTED[analysis]
    if manifest.get('analysis')!=analysis or tuple(manifest.get('active_sets',()))!=contract['sets']:raise ValueError('Sensitivity identity mismatch: '+analysis)
    if (manifest.get('n'),manifest.get('events'),manifest.get('outer_folds'),manifest.get('inner_folds'),manifest.get('seed'))!=(contract['n'],contract['events'],5,3,config.SEED):raise ValueError('Sensitivity dimensions/configuration mismatch: '+analysis)
    if manifest.get('checkpoint_sha256')!=config.CHECKPOINT_SHA256:raise ValueError('Checkpoint mismatch: '+analysis)
    validate_source_provenance(manifest)
    for name,key in (('cohort.csv.gz','cohort_sha256'),('folds.csv.gz','folds_sha256')):
        if digest(require(root,name))!=manifest.get(key):raise ValueError('Prepared artifact hash mismatch: '+analysis+'/'+name)
    assembly=read_json(require(root,'assembly.json'))
    if assembly.get('status')!='assembled':raise ValueError('Assembly incomplete: '+analysis)
    for name,key in (('predictions.csv.gz','predictions_sha256'),('weights.json','weights_sha256')):
        if digest(require(root,name))!=assembly.get(key):raise ValueError('Assembly artifact mismatch: '+analysis+'/'+name)
    saved=read_json(require(root,'independent_verification.json'))
    if saved.get('status')!='verified' or saved.get('manifest_sha256')!=digest(root/'manifest.json') or saved.get('predictions_sha256')!=assembly['predictions_sha256']:raise ValueError('Saved independent verification is absent/stale: '+analysis)
    cohort=read_table(root/'cohort.csv.gz');folds=read_table(root/'folds.csv.gz');pred=read_table(root/'predictions.csv.gz')
    if len(cohort)!=contract['n'] or int(cohort.outcome_m1.sum())!=contract['events'] or not cohort.source_row_index.is_unique:raise ValueError('Cohort mismatch: '+analysis)
    keys=['source_row_index',validation.GROUP,'outcome_m1','component_complete','outer_fold']
    for key in keys:identical(pred[key].astype(str),folds[key].astype(str),label=analysis+' prediction/fold '+key)
    if folds.groupby(validation.GROUP).outer_fold.nunique().max()!=1:raise ValueError('Exact-record group crosses folds: '+analysis)
    expected_columns={sid+' | '+model for sid in contract['sets'] for model in config.BASE_MODELS+('ensemble',)}
    if not expected_columns.issubset(pred.columns) or not np.isfinite(pred[list(expected_columns)].to_numpy(float)).all():raise ValueError('Missing/nonfinite assembled prediction columns: '+analysis)
    validate_jobs(root,manifest,cohort,folds,pred)
    weights=read_json(root/'weights.json')
    if len(weights)!=len(contract['sets'])*5:raise ValueError('Ensemble-weight count mismatch: '+analysis)
    for entry in weights:
        if entry['members']!=['mlp','catboost','tabicl'] or (entry['set_id'],entry['outer_fold']) not in {(s,k) for s in contract['sets'] for k in range(5)}:raise ValueError('Ensemble provenance mismatch')
        w=np.asarray(entry['weights'],float)
        if w.shape!=(3,) or (w<-1e-12).any():raise ValueError('Invalid ensemble weights')
        same(w.sum(),1.,label='ensemble weight sum')
        mask=pred.outer_fold.eq(entry['outer_fold']);matrix=pred.loc[mask,[entry['set_id']+' | '+x for x in entry['members']]].to_numpy(float)
        same(matrix@w,pred.loc[mask,entry['set_id']+' | ensemble'],label='ensemble reconstruction')
    reports=validate_reports(root,manifest,pred)
    return dict(root=root,manifest=manifest,assembly=assembly,cohort=cohort,folds=folds,pred=pred,reports=reports)


def cross_run_checks(primary,runs):
    manifests=[run['manifest'] for run in runs.values()]
    for field,expected in (('primary_manifest_sha256',digest(primary['root']/'manifest.json')),('primary_folds_sha256',digest(primary['root']/'folds.csv.gz')),('primary_predictions_sha256',digest(primary['root']/'predictions.csv.gz'))):
        if any(manifest.get(field)!=expected for manifest in manifests):raise ValueError('Cross-run primary provenance mismatch: '+field)
    for field in ('raw_sha256','checkpoint_sha256','seed'):
        if len({manifest.get(field) for manifest in manifests})!=1:raise ValueError('Cross-run invariant mismatch: '+field)
    if len({tuple(sorted(manifest['source_hashes'].items())) for manifest in manifests})!=1:raise ValueError('Aligned sensitivities were not created from one source snapshot')
    primary_meta=primary['folds'].set_index('source_row_index')
    primary_predictions=primary['pred'].set_index('source_row_index')
    for analysis in ('race','no-year'):
        frame=runs[analysis]['folds'].set_index('source_row_index')
        pd.testing.assert_frame_equal(frame[primary_meta.columns],primary_meta,check_exact=True)
    known=runs['known-race']['folds'].set_index('source_row_index')
    expected=primary_meta.loc[known.index]
    pd.testing.assert_frame_equal(known[expected.columns],expected,check_exact=True)
    c449=runs['c449'];common=c449['folds'].loc[c449['folds'].source_row_index.isin(primary_meta.index)].set_index('source_row_index')
    pd.testing.assert_frame_equal(common[primary_meta.columns],primary_meta.loc[common.index],check_exact=True)
    extra=c449['cohort'].loc[~c449['cohort'].source_row_index.isin(primary_meta.index)]
    if len(extra)!=916 or not extra.site_group.eq('Unspecified skin site').all():raise ValueError('C44.9 extension does not match its declared population')
    for analysis in ('race','known-race','no-year'):
        run=runs[analysis];reference=read_table(require(run['root'],'reference_primary_predictions.csv.gz')).set_index('source_row_index')
        if digest(run['root']/'reference_primary_predictions.csv.gz')!=run['manifest']['reference_predictions_sha256']:raise ValueError('Reference prediction hash mismatch')
        expected=primary_predictions.loc[run['folds'].source_row_index]
        pd.testing.assert_frame_equal(reference[expected.columns],expected,check_exact=True)


def c449_subgroup_results(run):
    """Recompute patient-free C44.9 subgroup summaries from verified OOF predictions.

    Both anatomical-site models were fit once in the full C44.9-inclusive
    cohort.  The specified-site and C44.9 rows below are evaluation subgroups,
    never subgroup refits.  Bootstrap resampling remains grouped within each
    outer fold and conditional on the already fitted predictions.
    """
    pred=run['pred'].copy();cohort=run['cohort'][['source_row_index','site_group']]
    frame=pred.merge(cohort,on='source_row_index',how='left',validate='one_to_one')
    if frame.site_group.isna().any():raise ValueError('C44.9 subgroup labels are missing after aligned merge')
    masks={
        'overall':np.ones(len(frame),dtype=bool),
        'specified_site':frame.site_group.ne('Unspecified skin site').to_numpy(),
        'c449':frame.site_group.eq('Unspecified skin site').to_numpy(),
    }
    if np.any(masks['specified_site']&masks['c449']) or not np.all(masks['specified_site']|masks['c449']):
        raise ValueError('C44.9 subgroup partition is not exhaustive and disjoint')
    rows=[]
    for subgroup,mask in masks.items():
        data=frame.loc[mask].copy()
        if len(data)==0 or data.outcome_m1.nunique()!=2:raise ValueError('C44.9 subgroup is empty or single-class: '+subgroup)
        for sid,label in (('c449_with_site','with_site'),('c449_without_site','without_site')):
            for model in config.MAIN_MODELS:
                column=sid+' | '+model
                point=reporting.mean_fold_point(data,column)
                samples=reporting.bootstrap(data,column)
                if samples.shape!=(config.BOOTSTRAP_DRAWS,len(metrics.METRICS)) or not np.isfinite(samples).all():
                    raise ValueError('Invalid C44.9 subgroup bootstrap: '+subgroup+'/'+column)
                ci=np.quantile(samples,[.025,.975],axis=0)
                row=dict(subgroup=subgroup,representation=label,model=config.DISPLAY[model],n=len(data),events=int(data.outcome_m1.sum()),pooled_expected_observed=float(data[column].sum()/data.outcome_m1.sum()))
                for j,metric in enumerate(metrics.METRICS):
                    row.update({f'mean_fold_{metric}':point[j],f'mean_fold_{metric}_lower95':ci[0,j],f'mean_fold_{metric}_upper95':ci[1,j]})
                rows.append(row)
    return pd.DataFrame(rows)


def reconcile(primary_run,race_run,known_race_run,c449_run,no_year_run,output):
    primary=validate_primary(primary_run)
    paths={'race':race_run,'known-race':known_race_run,'c449':c449_run,'no-year':no_year_run}
    runs={name:validate_run(path,name) for name,path in paths.items()}
    cross_run_checks(primary,runs)
    aggregates=[];folds=[];paired=[];contrasts=[];audits=[]
    for analysis,run in runs.items():
        for name,target in (('main',aggregates),('fold',folds),('paired',paired),('contrasts',contrasts)):
            table=run['reports'][name].copy()
            if len(table):
                if 'analysis' in table.columns:
                    if not table['analysis'].eq(analysis).all():
                        raise ValueError('Report analysis label mismatch: '+analysis+'/'+name)
                else:
                    table.insert(0,'analysis',analysis)
                target.append(table)
        audits.append(dict(analysis=analysis,n=len(run['cohort']),events=int(run['cohort'].outcome_m1.sum()),sets=';'.join(run['manifest']['active_sets']),jobs=len(run['manifest']['jobs']),manifest_sha256=digest(run['root']/'manifest.json'),predictions_sha256=run['assembly']['predictions_sha256'],verification_sha256=digest(run['root']/'independent_verification.json')))
    out=Path(output).expanduser().resolve()
    roots=[primary['root'],*(run['root'] for run in runs.values())]
    if out.exists() or any(out==root or root in out.parents or out in root.parents for root in roots) or PACKAGE in out.parents or out in PACKAGE.parents:raise ValueError('Bundle must be a new directory outside source and run trees')
    out.mkdir(mode=0o700,parents=True)
    tables={'aligned_main_results.csv':pd.concat(aggregates,ignore_index=True),'aligned_fold_results.csv':pd.concat(folds,ignore_index=True),'aligned_paired_comparisons.csv':pd.concat(paired,ignore_index=True),'aligned_sensitivity_comparisons.csv':pd.concat(contrasts,ignore_index=True) if contrasts else pd.DataFrame(),'c449_subgroup_results.csv':c449_subgroup_results(runs['c449']),'run_audit.csv':pd.DataFrame(audits)}
    for name,table in tables.items():atomic(out/name,lambda f,t=table:t.to_csv(f,index=False))
    record=dict(status='verified_reconciled',schema_version=2,contains_patient_level_data=False,primary_manifest_sha256=digest(primary['root']/'manifest.json'),primary_predictions_sha256=primary['assembly']['predictions_sha256'],analyses={row['analysis']:{k:row[k] for k in ('n','events','sets','jobs','manifest_sha256','predictions_sha256','verification_sha256')} for row in audits},checks=['complete independent verification for every run','artifact and source provenance hashes','one OOF prediction per unique record','outer and inner exact-record-group separation','training-only candidate selection','ensemble reconstruction','fold, aggregate, calibration and paired metric recomputation','shared primary ancestry and aligned folds','declared cohort/subset/extension relationships','C44.9 overall/specified/unspecified subgroup metrics from the same overall fits without subgroup refitting'],outputs={name:digest(out/name) for name in tables})
    write_json(out/'finalizer_bundle.json',record)
    print('Verified and reconciled all four aligned sensitivity runs:',out)
    return record


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--primary-run',required=True);parser.add_argument('--race-run',required=True);parser.add_argument('--known-race-run',required=True);parser.add_argument('--c449-run',required=True);parser.add_argument('--no-year-run',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();reconcile(args.primary_run,args.race_run,args.known_race_run,args.c449_run,args.no_year_run,args.output)


if __name__=='__main__':main()
