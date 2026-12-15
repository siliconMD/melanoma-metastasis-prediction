"""Build the schema-version-2 manuscript results bundle from verified artifacts.

This utility validates completed analyses and passes the results bundle to
the configured manuscript finalizer. It reads aggregate values from verified
out-of-fold artifacts and writes the bundle to a separate output directory.
"""
from __future__ import annotations

import argparse, copy, gzip, hashlib, json, os, re, shutil, subprocess, sys, tempfile, types
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from aligned_sensitivities import config,metrics,reporting,reconcile as aligned_reconcile
from primary_analysis import config as primary_config

MODELS=('lr','ebm','mlp','ensemble')
SETS=('minimal','expanded','clinical_year')
DISPLAY={key:config.DISPLAY[key] for key in MODELS}
# The private manuscript finalizer still expects its original revision-specific keys.
SUBMISSION_REVISION = 3
SOURCE_DOCS = {
    role: f'{stem}_V{SUBMISSION_REVISION}.docx'
    for role, stem in {
        'letter': 'JID_Letter',
        'response': 'Response_Letter',
        'methods': 'Supplementary_Methods',
        'tables': 'Supplementary_Tables',
        'figures': 'Supplementary_Figures',
        'main_figure': 'Figures',
        'tripod': 'TRIPOD_AI_Checklist',
    }.items()
}
METRICS=('ap','auroc','brier','top5_sensitivity','top5_ppv')


class BundleError(RuntimeError):pass


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    p=Path(path)
    if not p.is_file():raise BundleError('Missing required JSON artifact: '+str(p))
    try:return json.loads(p.read_text(encoding='utf-8'))
    except Exception as exc:raise BundleError('Unreadable JSON artifact: '+str(p)) from exc


def require(root,name):
    path=Path(root)/name
    if not path.is_file():raise BundleError(f'Missing required artifact: {path}')
    return path


def check_hash(path,expected,label):
    actual=sha256(path)
    if not expected or actual!=expected:raise BundleError(f'{label} hash mismatch: {path}')
    return actual


def same(a,b,label,tolerance=1e-12):
    try:np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),rtol=0,atol=tolerance,equal_nan=True)
    except AssertionError as exc:raise BundleError('Recomputation mismatch: '+label) from exc


def metric_block(row):
    result={}
    for metric in METRICS:
        result[metric]={k:float(row[f'mean_fold_{metric}_{suffix}'] if suffix else row[f'mean_fold_{metric}']) for k,suffix in (('mean',''),('lower','lower95'),('upper','upper95'))}
    result['eo']=float(row['pooled_expected_observed'])
    return result


def model_collection(table,set_id=None,filters=None):
    frame=table.copy()
    if set_id is not None:frame=frame.loc[frame.set_id.eq(set_id)]
    for key,value in (filters or {}).items():frame=frame.loc[frame[key].eq(value)]
    output={}
    for model in MODELS:
        row=frame.loc[frame.model.eq(DISPLAY[model])]
        if len(row)!=1:raise BundleError(f'Expected one aggregate row for {set_id or filters}/{model}; found {len(row)}')
        output[model]=metric_block(row.iloc[0])
    return output


def paired_collection(table,set_id):
    frame=table.loc[table.set_id.eq(set_id)&table.metric.eq('mean_fold_ap')]
    output={}
    for model in ('ebm','mlp','ensemble'):
        row=frame.loc[frame.model.eq(DISPLAY[model])]
        if len(row)!=1:raise BundleError(f'Expected one AP comparison for {set_id}/{model}')
        r=row.iloc[0]
        output[model]={'delta_ap':{'mean':float(r.difference),'lower':float(r.lower95),'upper':float(r.upper95)},'nominal_p':float(r.nominal_p),'holm_p':float(r.holm_p)}
    return output


def same_model_collection(actual, expected, label, tolerance=1e-12):
    """Compare reported model metrics without mistaking CSV float formatting for a result change."""
    if set(actual) != set(expected):
        raise BundleError(f'{label} model inventory differs')
    for model in MODELS:
        for metric in (*METRICS, 'eo'):
            left = actual[model][metric]
            right = expected[model][metric]
            if metric == 'eo':
                same(left, right, f'{label} {model}/{metric}', tolerance)
            else:
                for bound in ('mean', 'lower', 'upper'):
                    same(left[bound], right[bound], f'{label} {model}/{metric}/{bound}', tolerance)


def validate_primary(root):
    try:primary=aligned_reconcile.validate_primary(root)
    except Exception as exc:raise BundleError('Primary verification failed: '+str(exc)) from exc
    manifest=primary['manifest']
    active=tuple(manifest.get('active_sets',())) or tuple(sorted({job.get('set_id') for job in manifest.get('jobs',())}))
    if set(active)!=set(SETS):raise BundleError('Primary run does not contain exactly the three required predictor sets')
    # The saved independent verifier attests every completed model artifact;
    # this second pass independently recomputes all report rows and intervals.
    verified=read_json(require(root,'independent_verification.json'))
    if verified.get('status')!='verified' or verified.get('completed_jobs')!=verified.get('expected_jobs'):
        raise BundleError('Primary independent verification is incomplete')
    if verified.get('predictions_sha256')!=primary['assembly']['predictions_sha256']:
        raise BundleError('Primary verifier is stale relative to assembled predictions')
    report_manifest=dict(manifest);report_manifest['active_sets']=list(SETS)
    try:reports=aligned_reconcile.validate_reports(primary['root'],report_manifest,primary['pred'])
    except Exception as exc:raise BundleError('Primary metric recomputation failed: '+str(exc)) from exc
    primary['reports']=reports
    audit=read_json(require(root,'record_identity_audit_LOCAL_ONLY.json'))
    if audit.get('raw_sha256')!=manifest.get('raw_sha256'):raise BundleError('Record-identity audit does not match the primary raw export')
    return primary,audit


def cohort_block(primary,audit):
    cohort=primary['cohort']
    def counts(frame):
        return {'n':int(len(frame)),'m0':int(frame.outcome_m1.eq(0).sum()),'m1':int(frame.outcome_m1.eq(1).sum()),'unknown_m':int(frame.outcome_m1.isna().sum())}
    analytical=counts(cohort);complete=counts(cohort.loc[cohort.component_complete]);incomplete=counts(cohort.loc[~cohort.component_complete])
    by={row['group']:row for row in audit.get('cohort_accounting',[])}
    names={'excluded':'Known M; excluded by primary-tumor/site criteria','unknown_m':'M stage unavailable','failed_validation':'Known M; failed eligibility or required-field validation'}
    result={'raw_export':{'n':int(audit['export_rows'])},'analytical':analytical,'complete':complete,'incomplete':incomplete}
    for key,name in names.items():
        if name not in by:raise BundleError('Record-identity audit lacks cohort group: '+name)
        row=by[name];result[key]={'n':int(row['n']),'m0':int(row['m0']),'m1':int(row['m1']),'unknown_m':int(row['unknown_m'])}
    if result['raw_export']['n']!=sum(result[x]['n'] for x in ('analytical','excluded','unknown_m','failed_validation')):raise BundleError('Cohort accounting does not reconcile to raw export')
    return result


def validate_aligned(path,primary):
    root=Path(path).resolve();record=read_json(require(root,'finalizer_bundle.json'))
    if record.get('status')!='verified_reconciled' or record.get('schema_version')!=2 or record.get('contains_patient_level_data') is not False:
        raise BundleError('Aligned reconciliation is absent, incomplete, or pre-schema-2')
    required={'aligned_main_results.csv','aligned_fold_results.csv','aligned_paired_comparisons.csv','aligned_sensitivity_comparisons.csv','c449_subgroup_results.csv','run_audit.csv'}
    if set(record.get('outputs',{}))!=required:raise BundleError('Aligned reconciliation output inventory is incomplete')
    for name,expected in record['outputs'].items():check_hash(require(root,name),expected,'Aligned reconciliation '+name)
    if record.get('primary_manifest_sha256')!=sha256(primary['root']/'manifest.json') or record.get('primary_predictions_sha256')!=primary['assembly']['predictions_sha256']:
        raise BundleError('Aligned reconciliation does not descend from the verified primary run')
    expected={'race','known-race','c449','no-year'}
    if set(record.get('analyses',{}))!=expected:raise BundleError('Aligned reconciliation does not include all four sensitivities')
    for name,item in record['analyses'].items():
        if not all(item.get(key) for key in ('n','events','manifest_sha256','predictions_sha256','verification_sha256')):raise BundleError('Incomplete aligned audit entry: '+name)
    tables={name:pd.read_csv(root/name,float_precision='round_trip') for name in required if name.endswith('.csv')}
    return root,record,tables


def aligned_sections(tables,primary_models):
    main=tables['aligned_main_results.csv'];sub=tables['c449_subgroup_results.csv'];audit=tables['run_audit.csv'].set_index('analysis')
    def cohort(name):return {'n':int(audit.loc[name,'n']),'events':int(audit.loc[name,'events'])}
    race={'cohort':cohort('race'),'without_race':copy.deepcopy(primary_models),'with_race':model_collection(main,'primary_with_race',{'analysis':'race'}),'known_race_cohort':cohort('known-race'),'known_race':model_collection(main,'known_race_with_race',{'analysis':'known-race'})}
    year={'cohort':cohort('no-year'),'with_year':copy.deepcopy(primary_models),'without_year':model_collection(main,'primary_without_year',{'analysis':'no-year'})}
    c449={'fit_population':'overall','subgroups_refit':False}
    for population in ('overall','specified_site','c449'):
        rows=sub.loc[sub.subgroup.eq(population)]
        if rows[['n','events']].drop_duplicates().shape[0]!=1:raise BundleError('Inconsistent C44.9 subgroup counts: '+population)
        c449[population]={'cohort':{'n':int(rows.n.iloc[0]),'events':int(rows.events.iloc[0])},'with_site':model_collection(rows,filters={'representation':'with_site'}),'without_site':model_collection(rows,filters={'representation':'without_site'})}
    if c449['specified_site']['cohort']!={'n':race['cohort']['n'],'events':race['cohort']['events']}:raise BundleError('C44.9 specified-site subgroup does not equal primary population')
    return {'race':race,'no_year':year,'c449':c449}


def validate_missingness(root,primary):
    root=Path(root).resolve();completion=read_json(require(root,'completion.json'));manifest=read_json(require(root,'manifest.json'))
    if completion.get('status')!='missingness_complete' or completion.get('draws')!=config.BOOTSTRAP_DRAWS:raise BundleError('Missingness run is incomplete')
    check_hash(require(root,'predictions.csv.gz'),completion.get('predictions_sha256'),'Missingness predictions')
    if (manifest.get('n'),manifest.get('events'),manifest.get('outer_folds'))!=(len(primary['cohort']),int(primary['cohort'].outcome_m1.sum()),5):raise BundleError('Missingness population/folds differ from primary')
    if manifest.get('cohort_sha256')!=sha256(primary['root']/'cohort.csv.gz') or manifest.get('folds_sha256')!=sha256(primary['root']/'folds.csv.gz'):
        raise BundleError('Missingness run does not use the verified primary cohort and folds')
    if len(manifest.get('jobs',()))!=35:raise BundleError('Missingness run does not contain all 35 established-configuration jobs')
    for job in manifest['jobs']:
        ident=job['id'];record=read_json(require(root,ident+'.json'))
        if record.get('status')!='complete' or record.get('job')!=job:raise BundleError('Incomplete/mismatched missingness job: '+ident)
        for suffix,key in (('.npz','prediction_sha256'),('.pkl.gz','model_sha256')):check_hash(require(root,ident+suffix),record.get(key),'Missingness job '+ident+suffix)
    check_hash(require(root,'weights.json'),manifest.get('weights_sha256'),'Missingness ensemble weights')
    pred=pd.read_csv(root/'predictions.csv.gz',float_precision='round_trip');ref=primary['pred']
    for key in ('source_row_index','exact_record_group','outcome_m1','outer_fold'):np.testing.assert_array_equal(pred[key].astype(str),ref[key].astype(str))
    if pred.groupby('exact_record_group').outer_fold.nunique().max()!=1:raise BundleError('Missingness run splits an exact-record group across folds')
    for entry in read_json(root/'weights.json'):
        sid=entry['set_id'];fold=int(entry['outer_fold']);members=entry['members'];weights=np.asarray(entry['weights'],float)
        if members!=['mlp','catboost','tabicl'] or weights.shape!=(3,) or (weights<0).any() or not np.isclose(weights.sum(),1):raise BundleError('Invalid missingness ensemble contribution record')
        mask=pred.outer_fold.eq(fold);same(pred.loc[mask,[sid+' | '+x for x in members]].to_numpy()@weights,pred.loc[mask,sid+' | ensemble'],'missingness ensemble reconstruction')
    original=primary['reports']['main'];results=pd.read_csv(require(root,'missingness_results.csv'),float_precision='round_trip');paired=pd.read_csv(require(root,'missingness_paired.csv'),float_precision='round_trip')
    explicit=model_collection(original,'clinical_year');imputed={};deltas={}
    for model in MODELS:
        rows=results.loc[results.model.eq(DISPLAY[model])&results.strategy.eq('imputed')]
        block={}
        for metric in METRICS:
            row=rows.loc[rows.metric.eq(metric)]
            if len(row)!=1:raise BundleError('Missing missingness result '+model+'/'+metric)
            r=row.iloc[0];block[metric]={'mean':float(r.mean_fold),'lower':float(r.lower95),'upper':float(r.upper95)}
        col='clinical_year | '+model;ref_col='clinical_year | '+model
        block['eo']=float(pred[col].sum()/pred.outcome_m1.sum());imputed[model]=block
        row=paired.loc[paired.model.eq(DISPLAY[model])]
        if len(row)!=1:raise BundleError('Missing missingness paired result '+model)
        r=row.iloc[0];deltas[model]={'mean':float(r.delta_ap),'lower':float(r.lower95),'upper':float(r.upper95),'nominal_p':float(r.p)}
        # Recompute point metrics, conditional group-bootstrap intervals and
        # paired AP inference from the two aligned OOF prediction vectors.
        point=reporting.mean_fold_point(pred,col);ref_point=reporting.mean_fold_point(ref,ref_col)
        imp_boot=reporting.bootstrap(pred,col);ref_boot=reporting.bootstrap(ref,ref_col)
        imp_ci=np.quantile(imp_boot,[.025,.975],axis=0);ref_ci=np.quantile(ref_boot,[.025,.975],axis=0)
        same([block[x]['mean'] for x in METRICS],[point[metrics.METRICS.index(x)] for x in METRICS],'missingness imputed '+model)
        same([[block[x]['lower'],block[x]['upper']] for x in METRICS],[[imp_ci[0,metrics.METRICS.index(x)],imp_ci[1,metrics.METRICS.index(x)]] for x in METRICS],'missingness imputed intervals '+model)
        original_rows=results.loc[results.model.eq(DISPLAY[model])&results.strategy.eq('original')]
        for x in METRICS:
            saved=original_rows.loc[original_rows.metric.eq(x)]
            if len(saved)!=1:raise BundleError('Missing original missingness result '+model+'/'+x)
            j=metrics.METRICS.index(x);same(saved[['mean_fold','lower95','upper95']].iloc[0],[ref_point[j],ref_ci[0,j],ref_ci[1,j]],'missingness original '+model+'/'+x)
        delta=imp_boot[:,0]-ref_boot[:,0];estimate=point[0]-ref_point[0];ci=np.quantile(delta,[.025,.975]);p=float((1+np.sum(np.abs(delta-estimate)>=abs(estimate)))/(len(delta)+1))
        same([deltas[model]['mean'],deltas[model]['lower'],deltas[model]['upper'],deltas[model]['nominal_p']],[estimate,ci[0],ci[1],p],'missingness paired '+model)
    return {'cohort':{'n':len(pred),'events':int(pred.outcome_m1.sum())},'explicit':explicit,'imputed':imputed,'paired_delta_ap':deltas},{'completion_sha256':sha256(root/'completion.json'),'predictions_sha256':completion['predictions_sha256'],'declared_parent_manifest_sha256':manifest.get('main_manifest_sha256'),'declared_parent_predictions_sha256':manifest.get('main_predictions_sha256'),'alignment_bridge':'Current primary clinical-year OOF records/folds and reported explicit metrics were independently matched exactly.'}


def validate_tstage(root,primary):
    root=Path(root).resolve();verified=read_json(require(root,'verification.json'));status=read_json(require(root,'tstage_inference_status.json'));assembly=read_json(require(root,'assembly.json'))
    if verified.get('status')!='verified' or status.get('status')!='complete' or status.get('draws')!=config.BOOTSTRAP_DRAWS:raise BundleError('T-stage verification/inference is incomplete')
    pred_path=require(root,'predictions.csv.gz');check_hash(pred_path,verified.get('predictions_sha256'),'T-stage predictions');check_hash(require(root,'tstage_results.csv'),status.get('output_sha256'),'T-stage result')
    reuse=assembly.get('reuse_provenance',{})
    if reuse.get('parent_predictions_sha256')!=primary['assembly']['predictions_sha256']:raise BundleError('T-stage component representation does not descend from primary predictions')
    pred=pd.read_csv(pred_path,float_precision='round_trip');ref=primary['pred']
    for key in ('source_row_index','exact_record_group','outcome_m1','outer_fold'):np.testing.assert_array_equal(pred[key].astype(str),ref[key].astype(str))
    for model in MODELS:same(pred['components | '+model],ref['clinical_year | '+model],'T-stage reused component '+model,1e-15)
    table=pd.read_csv(root/'tstage_results.csv',float_precision='round_trip');output={'cohort':{'n':len(pred),'events':int(pred.outcome_m1.sum())}}
    for source,target in (('components','component'),('simple_t','broad_t'),('detailed_t','detailed_t')):
        rows=table.loc[table.representation.eq(source)].copy();rows['model']=rows.model.map(DISPLAY)
        eo_by_model={DISPLAY[model]:float(pred[source+' | '+model].sum()/pred.outcome_m1.sum()) for model in MODELS}
        rows['pooled_expected_observed']=rows.model.map(eo_by_model)
        for model in MODELS:
            cache=require(root,source+'__'+model+'.tstage_bootstrap.npz')
            with np.load(cache) as saved:
                if str(saved['predictions_sha256'])!=verified['predictions_sha256']:raise BundleError('Stale T-stage bootstrap cache: '+cache.name)
                samples=saved['values'].copy()
            point=reporting.mean_fold_point(pred,source+' | '+model);ci=np.quantile(samples,[.025,.975],axis=0)
            row=rows.loc[rows.model.eq(DISPLAY[model])]
            if len(row)!=1:raise BundleError('Missing T-stage result '+source+'/'+model)
            for metric in METRICS:
                j=metrics.METRICS.index(metric);same(row[[f'mean_fold_{metric}',f'mean_fold_{metric}_lower95',f'mean_fold_{metric}_upper95']].iloc[0],[point[j],ci[0,j],ci[1,j]],'T-stage '+source+'/'+model+'/'+metric)
        output[target]=model_collection(rows)
    return output,{'verification_sha256':sha256(root/'verification.json'),'inference_sha256':sha256(root/'tstage_inference_status.json'),'predictions_sha256':verified['predictions_sha256'],'declared_parent_manifest_sha256':reuse.get('parent_manifest_sha256'),'current_parent_manifest_sha256':sha256(primary['root']/'manifest.json'),'alignment_bridge':'Current primary component OOF vectors were matched for every main model to 1e-15 absolute CSV-serialization tolerance.'}


def validate_firth(root,primary):
    root=Path(root).resolve();completion=read_json(require(root,'completion.json'));verified=read_json(require(root,'independent_verification.json'))
    if completion.get('status')!='generated_pending_independent_verification' or verified.get('status')!='verified':raise BundleError('Firth run lacks completed independent verification')
    coeff=require(root,'firth_coefficients.csv');check_hash(coeff,completion.get('coefficients_sha256'),'Firth coefficients')
    if verified.get('coefficients_sha256')!=completion.get('coefficients_sha256') or verified.get('source_cohort_sha256')!=sha256(primary['root']/'cohort.csv.gz'):raise BundleError('Firth verification/provenance mismatch')
    table=pd.read_csv(coeff);terms={'1–3/mm²':'mitotic_positive_to_3','4–7/mm²':'mitotic_4_to_7','≥8/mm²':'mitotic_8_or_more','<1 qualitative':'mitotic_less_than_1_qualitative','≥1 qualitative':'mitotic_at_least_1_qualitative'}
    models={'crude':'Crude: Mitotic rate','component':'Component adjusted','stage':'Stage adjusted'};rows=[]
    for label,term in terms.items():
        item={'group':label}
        for key,name in models.items():
            row=table.loc[table.model.eq(name)&table.term.eq(term)]
            if len(row)!=1:raise BundleError('Missing/duplicate Firth coefficient: '+name+'/'+term)
            r=row.iloc[0];item[key]={'estimate':float(r.OR),'lower':float(r.lower_95),'upper':float(r.upper_95)}
        rows.append(item)
    return {'n':int(verified['n']),'events':int(verified['events']),'includes_race':False,'rows':rows},{'completion_sha256':sha256(root/'completion.json'),'verification_sha256':sha256(root/'independent_verification.json'),'coefficients_sha256':sha256(coeff)}


def verify_ebm(primary):
    root=primary['root'];ident='clinical_year__ebm__fold0';log=read_json(require(root,ident+'.json'));model_path=require(root,ident+'.pkl.gz');check_hash(model_path,log.get('model_sha256'),'EBM model')
    # The verified pickle records the historical package-qualified Spec class.
    # Alias only that config module to the byte-equivalent cleaned release
    # module; do not add a private source path to sys.path.
    legacy=f'JID_Letter_V{SUBMISSION_REVISION}_Analysis_20260915_Recording_Format'
    package=types.ModuleType(legacy);package.__path__=[];package.config=primary_config
    sys.modules.setdefault(legacy,package);sys.modules.setdefault(legacy+'.config',primary_config)
    with gzip.open(model_path,'rb') as stream:bundle=cloudpickle.load(stream)
    ebm=bundle['model']['model'];main=len(bundle['spec'].columns);total=len(ebm.term_features_);interactions=total-main
    if any(ebm.term_features_[i]!=(i,) for i in range(main)) or any(len(x)!=2 for x in ebm.term_features_[main:]):raise BundleError('EBM term structure is not main effects followed by pairwise interactions')
    if main+interactions!=total:raise BundleError('EBM term arithmetic failed')
    return {'main_effects':int(main),'pairwise_interactions':int(interactions),'missing_scores_plotted':False,'outer_fold':0},{'model_sha256':sha256(model_path),'job_log_sha256':sha256(root/(ident+'.json')),'term_count':total}


def validate_diagnostics(root,primary):
    root=Path(root).resolve();private=read_json(require(root,'PRIVATE_RUN.json'));completion=read_json(require(root,'completion.json'))
    if private!={'contains_patient_level_data':True,'do_not_publish':True} or completion.get('status')!='complete':raise BundleError('Diagnostics are not complete/private-gated')
    for name,expected in completion.get('outputs',{}).items():check_hash(require(root,name),expected,'Diagnostics '+name)
    expected={'prediction_sha256':primary['assembly']['predictions_sha256'],'cohort_sha256':sha256(primary['root']/'cohort.csv.gz'),'source_sha256':primary['manifest']['source_hashes']['diagnostics.py']}
    if any(completion.get(k)!=v for k,v in expected.items()):raise BundleError('Diagnostics do not match primary predictions/cohort/source')
    return expected


def verify_sources(root):
    root=Path(root).resolve();output={}
    for name in SOURCE_DOCS.values():output[name]=sha256(require(root,name))
    return output


def template():
    metric={x:{'mean':None,'lower':None,'upper':None} for x in METRICS};metric['eo']=None
    models={m:copy.deepcopy(metric) for m in MODELS};cohort={'n':None,'m0':None,'m1':None,'unknown_m':None}
    return {'schema_version':2,'analysis_id':None,'analysis':{'internal_validation_only':True,'ensemble_exploratory':True},'provenance':{'artifacts':{}},'diagnostics':{},'cohort':{'raw_export':{'n':None},**{k:copy.deepcopy(cohort) for k in ('analytical','complete','incomplete','excluded','unknown_m','failed_validation')}},'primary':{},'performance':{},'paired_by_predictor_set':{},'sensitivities':{},'associations':{},'ebm_artifact':{},'document':{'title':'Predicting Distant Melanoma Metastasis at Diagnosis Using Machine Learning','keywords':['average precision','calibration','rare events','risk stratification','SEER'],'ai_disclosure':'During preparation of this work, the authors used OpenAI ChatGPT and Codex to assist with code development, quality assurance, and language editing. The authors reviewed and edited all outputs and take full responsibility for the content of the publication.'},'release':{},'source_sha256':{}}


def write_json(path,value):Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8')


def artifact_record(stage,name,section,upstream):
    record={'status':'verified_recomputed','schema_version':1,'section_sha256':canonical_hash(section),'upstream':upstream}
    path=stage/(name+'.json');write_json(path,record);return path


def validate_schema2(bundle):
    """Check the complete contract before handing it to the DOCX finalizer."""
    if bundle.get('schema_version')!=2:raise BundleError('Generated bundle is not schema_version 2')
    if set(bundle.get('performance',{}))!=set(SETS) or set(bundle.get('paired_by_predictor_set',{}))!=set(SETS):raise BundleError('Generated bundle lacks a predictor-set collection')
    collections=[bundle['primary']['models'],*bundle['performance'].values(),bundle['sensitivities']['t_stage']['component'],bundle['sensitivities']['t_stage']['broad_t'],bundle['sensitivities']['t_stage']['detailed_t'],bundle['sensitivities']['missingness']['explicit'],bundle['sensitivities']['missingness']['imputed'],bundle['sensitivities']['race']['without_race'],bundle['sensitivities']['race']['with_race'],bundle['sensitivities']['race']['known_race'],bundle['sensitivities']['no_year']['with_year'],bundle['sensitivities']['no_year']['without_year']]
    c449=bundle['sensitivities']['c449']
    for subgroup in ('overall','specified_site','c449'):collections.extend((c449[subgroup]['with_site'],c449[subgroup]['without_site']))
    for collection in collections:
        if set(collection)!=set(MODELS):raise BundleError('A model collection is incomplete')
        for block in collection.values():
            if set(block)!=set(METRICS)|{'eo'}:raise BundleError('A metric block is incomplete')
            values=[block[x][y] for x in METRICS for y in ('mean','lower','upper')]+[block['eo']]
            if not np.isfinite(np.asarray(values,float)).all():raise BundleError('A metric block contains nonfinite values')
    if canonical_hash(bundle['performance']['clinical_year'])!=canonical_hash(bundle['primary']['models']):raise BundleError('Primary model collection differs from clinical_year performance')
    same_model_collection(bundle['sensitivities']['t_stage']['component'],bundle['primary']['models'],'T-stage component representation')
    if canonical_hash(bundle['sensitivities']['missingness']['explicit'])!=canonical_hash(bundle['primary']['models']):raise BundleError('Explicit-missingness representation differs from primary models')
    if set(bundle['provenance']['artifacts'])!={'primary','aligned_sensitivities','missingness','tstage','firth','ebm_artifact'}:raise BundleError('Provenance artifact inventory is incomplete')


def finalizer_validate(path,args,submission_ready=False):
    command=[str(args.finalizer_python),str(args.finalizer),'--source-dir',str(args.source_doc_dir),'--results',str(path),'--diagnostics-dir',str(args.diagnostics_dir),'--validate-only']
    if submission_ready:command.append('--submission-ready')
    completed=subprocess.run(command,text=True,capture_output=True)
    if completed.returncode:
        message=(completed.stdout+'\n'+completed.stderr).strip()
        raise BundleError('Finalizer rejected generated bundle: '+message[-4000:])


def build(args):
    output=Path(args.output).resolve()
    if output.exists():raise BundleError('Refusing to overwrite existing output directory: '+str(output))
    primary,identity=validate_primary(args.primary_run);aligned_root,aligned_record,aligned_tables=validate_aligned(args.aligned_bundle,primary)
    performance={sid:model_collection(primary['reports']['main'],sid) for sid in SETS};paired={sid:paired_collection(primary['reports']['paired'],sid) for sid in SETS};primary_section={'models':copy.deepcopy(performance['clinical_year']),'paired_vs_lr':copy.deepcopy(paired['clinical_year'])}
    aligned=aligned_sections(aligned_tables,primary_section['models']);missing,missing_up=validate_missingness(args.missingness_run,primary);tstage,tstage_up=validate_tstage(args.tstage_run,primary);firth,firth_up=validate_firth(args.firth_run,primary);ebm,ebm_up=verify_ebm(primary);diagnostics=validate_diagnostics(args.diagnostics_dir,primary);sources=verify_sources(args.source_doc_dir)
    bundle=template();bundle.update({'analysis_id':f'v{SUBMISSION_REVISION}-'+canonical_hash({'primary':primary['assembly']['predictions_sha256'],'aligned':sha256(aligned_root/'finalizer_bundle.json'),'missingness':missing_up['predictions_sha256'],'tstage':tstage_up['predictions_sha256'],'firth':firth_up['coefficients_sha256']})[:16],'diagnostics':diagnostics,'cohort':cohort_block(primary,identity),'primary':primary_section,'performance':performance,'paired_by_predictor_set':paired,'sensitivities':{'t_stage':tstage,'missingness':missing,**aligned},'associations':{'firth':firth},'ebm_artifact':ebm,'source_sha256':sources})
    public=bool(args.release_tag and args.release_commit)
    if bool(args.release_tag)!=bool(args.release_commit):raise BundleError('Release tag and commit must be supplied together')
    if args.release_commit and not re.fullmatch(r'[0-9a-f]{40}',args.release_commit):raise BundleError('Release commit must be a 40-character lowercase Git SHA')
    bundle['release']={'url':args.release_url,'public_verified':public,'tag':args.release_tag,'commit':args.release_commit}
    output.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix=output.name+'.staging.',dir=output.parent))
    published=False
    try:
        sections={'primary':{'primary':bundle['primary'],'performance':bundle['performance'],'paired_by_predictor_set':bundle['paired_by_predictor_set']},'aligned_sensitivities':{k:bundle['sensitivities'][k] for k in ('race','no_year','c449')},'missingness':bundle['sensitivities']['missingness'],'tstage':bundle['sensitivities']['t_stage']}
        upstream={'primary':{'manifest_sha256':sha256(primary['root']/'manifest.json'),'predictions_sha256':primary['assembly']['predictions_sha256'],'report_sha256':sha256(primary['root']/'report_status.json')},'aligned_sensitivities':{'reconciliation_sha256':sha256(aligned_root/'finalizer_bundle.json'),'outputs':aligned_record['outputs']},'missingness':missing_up,'tstage':tstage_up}
        artifacts={}
        for name,section in sections.items():
            path=artifact_record(stage,name,section,upstream[name]);artifacts[name]={'path':str(output/path.name),'sha256':sha256(path)}
        for name,value,up in (('firth',firth,firth_up),('ebm_artifact',ebm,ebm_up)):
            path=stage/(name+'.json');write_json(path,value);artifacts[name]={'path':str(output/path.name),'sha256':sha256(path)}
        bundle['provenance']['artifacts']=artifacts
        bundle_path=stage/'results_bundle.schema2.json';write_json(bundle_path,bundle)
        validate_schema2(bundle)
        write_json(stage/'BUILD_MANIFEST.json',{'status':'complete','schema_version':1,'results_bundle_sha256':sha256(bundle_path),'source_documents_sha256':sources,'contains_patient_level_data':False})
        os.replace(stage,output);published=True
        finalizer_validate(output/'results_bundle.schema2.json',args,public)
    except Exception:
        if stage.exists():shutil.rmtree(stage)
        if published and output.exists():shutil.rmtree(output)
        raise
    print(output/'results_bundle.schema2.json');return bundle


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('primary-run','aligned-bundle','missingness-run','tstage-run','firth-run','diagnostics-dir','source-doc-dir','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--finalizer',required=True);p.add_argument('--finalizer-python',required=True);p.add_argument('--release-url',default='https://github.com/siliconMD/melanoma-metastasis-prediction');p.add_argument('--release-tag');p.add_argument('--release-commit')
    return p.parse_args(argv)


def main(argv=None):
    try:build(parse_args(argv));return 0
    except Exception as exc:print('ERROR:',exc,file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
