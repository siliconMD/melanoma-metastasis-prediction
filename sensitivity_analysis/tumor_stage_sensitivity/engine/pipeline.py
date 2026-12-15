"""Prepare, fit, and assemble without altering the parent run or canonical folds."""
import gzip,time
from pathlib import Path
import cloudpickle,numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
from . import config,kernels
from .derive import add_t_categories
from .io import digest,write_json,read_json,source_hashes,check

CANONICAL_FOLD_SHA256='0b020d65b5d2a818222cc78cd3b5e5d06979b770647131ac74a4638aaf0ec7c7'

def _splits(frame,folds,k):
    v=np.flatnonzero(folds.outer_fold.to_numpy()==k);i=np.flatnonzero(folds.outer_fold.to_numpy()!=k)
    if set(frame.iloc[i].exact_record_group)&set(frame.iloc[v].exact_record_group):raise ValueError('Group overlap')
    return i,v

def prepare(main_run,output,checkpoint,canonical_folds):
    config.validate();src=Path(main_run).resolve();out=Path(output).resolve();checkpoint=Path(checkpoint).resolve();canonical=Path(canonical_folds).resolve()
    if out.exists():raise FileExistsError('Output exists; do not overwrite')
    if digest(canonical)!=CANONICAL_FOLD_SHA256:raise ValueError('Canonical fold artifact hash mismatch')
    parent=read_json(src/'manifest.json');d=add_t_categories(pd.read_csv(src/'cohort.csv.gz',low_memory=False));f=pd.read_csv(src/'folds.csv.gz');locked=pd.read_csv(canonical)
    if len(d)!=config.EXPECTED_N or int(d.outcome_m1.sum())!=config.EXPECTED_EVENTS:raise ValueError('Cohort count mismatch')
    keys=['source_row_index','exact_record_group','outcome_m1','outer_fold']
    pd.testing.assert_frame_equal(f[keys].reset_index(drop=True),locked[keys].reset_index(drop=True),check_dtype=False)
    if d.source_row_index.tolist()!=f.source_row_index.tolist():raise ValueError('Cohort/fold row misalignment')
    out.mkdir(parents=True)
    d.to_csv(out/'cohort.csv.gz',index=False,compression={'method':'gzip','mtime':0});f.to_csv(out/'folds.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    jobs=[dict(id=f'{s}__{family}__fold{k}',set_id=s,family=family,fold=k) for s in config.SETS for family in config.FAMILIES for k in range(5)]
    write_json(out/'manifest.json',dict(status='initialized',n=len(d),events=int(d.outcome_m1.sum()),outer_folds=5,inner_folds=3,seed=config.SEED,
        parent_run=str(src),parent_manifest_sha256=digest(src/'manifest.json'),canonical_folds=str(canonical),canonical_folds_sha256=digest(canonical),
        checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),source_hashes=source_hashes(),cohort_csv_gz_sha256=digest(out/'cohort.csv.gz'),folds_csv_gz_sha256=digest(out/'folds.csv.gz'),jobs=jobs,
        design='Specified-site 56,420/694; canonical group-disjoint folds; no race; mutually exclusive categorical T or component representations; all tuning inner-only.'))

def worker(run,ident):
    p,m=check(run);job=next(x for x in m['jobs'] if x['id']==ident);target=p/(ident+'.json')
    if target.exists():raise FileExistsError('Completed job exists')
    d=pd.read_csv(p/'cohort.csv.gz',low_memory=False);folds=pd.read_csv(p/'folds.csv.gz');spec=config.SETS[job['set_id']]
    data=d[list(spec.columns)+['source_row_index','exact_record_group','outcome_m1']].copy();i,v=_splits(data,folds,job['fold']);tr=data.iloc[i];q=data.iloc[v].drop(columns='outcome_m1')
    family=job['family'];records=[];candidate_oof=[];inner_best=None
    # Canonical outer-training rows are subdivided using deterministic group folds from the parent validation kernel.
    from primary_analysis.validation import splits
    inner=splits(tr,3,config.SEED+100+job['fold'])
    for c,params in enumerate(config.candidates(family)):
        if family in ('mlp','catboost'):
            oof=np.full(len(tr),np.nan);aps=[]
            for j,(a,b) in enumerate(inner):
                bundle=kernels.fit(family,params,tr.iloc[a],spec,config.SEED+1000+20*job['fold']+j,m['checkpoint']);oof[b]=kernels.predict(bundle,tr.iloc[b].drop(columns='outcome_m1'))
                aps.append(float(average_precision_score(tr.iloc[b].outcome_m1,oof[b])))
            entry=dict(parameters=params,mean_inner_ap=float(np.mean(aps)),inner_ap=aps);records.append(entry);candidate_oof.append(oof.copy())
            if inner_best is None or entry['mean_inner_ap']>records[inner_best]['mean_inner_ap']:inner_best=c
        else:records.append(dict(parameters=params,mean_inner_ap=None));candidate_oof.append(None)
    chosen=inner_best if family in ('mlp','catboost') else 0;params=records[chosen]['parameters']
    # TabICL's single fixed configuration still needs inner OOF for the ensemble.
    inner_oof=candidate_oof[chosen] if candidate_oof[chosen] is not None else np.full(len(tr),np.nan)
    if family in config.ENSEMBLE_MEMBERS and candidate_oof[chosen] is None:
        for j,(a,b) in enumerate(inner):
            bundle=kernels.fit(family,params,tr.iloc[a],spec,config.SEED+1000+20*job['fold']+j,m['checkpoint']);inner_oof[b]=kernels.predict(bundle,tr.iloc[b].drop(columns='outcome_m1'))
    bundle=kernels.fit(family,params,tr,spec,config.SEED+1000+20*job['fold']+9,m['checkpoint']);prob=kernels.predict(bundle,q)
    altered=q.iloc[:16].copy()
    for col in set(['race_ethnicity','derived_m','outcome_m1','patient_id','t_stage','t_detailed','breslow_mm','ulceration'])-set(spec.columns):altered[col]='FORBIDDEN_FIELD'
    np.testing.assert_allclose(kernels.predict(bundle,altered),prob[:16],rtol=1e-5,atol=1e-7)
    with gzip.GzipFile(filename=p/(ident+'.pkl.gz'),mode='wb',mtime=0) as z:cloudpickle.dump(bundle,z)
    values=dict(source_rows=q.source_row_index.to_numpy(),probabilities=prob)
    if family in config.ENSEMBLE_MEMBERS:values.update(inner_source_rows=tr.source_row_index.to_numpy(),inner_oof=inner_oof)
    np.savez_compressed(p/(ident+'.npz'),**values)
    write_json(target,dict(status='complete',job=job,selected_candidate=chosen,selected_parameters=params,candidates=records,model_sha256=digest(p/(ident+'.pkl.gz')),prediction_sha256=digest(p/(ident+'.npz'))))

def assemble(run):
    from primary_analysis.ensembles import fit_blend,predict_blend
    p,m=check(run);d=pd.read_csv(p/'cohort.csv.gz',low_memory=False);folds=pd.read_csv(p/'folds.csv.gz');pred=folds.copy();weights=[]
    for sid in config.SETS:
        for family in config.FAMILIES+('ensemble',):pred[sid+' | '+family]=np.nan
        for k in range(5):
            i,v=_splits(d,folds,k);inside=[];outside={}
            for family in config.FAMILIES:
                ident=f'{sid}__{family}__fold{k}';log=read_json(p/(ident+'.json'));file=p/(ident+'.npz')
                if digest(file)!=log['prediction_sha256']:raise RuntimeError('Prediction hash mismatch')
                with np.load(file) as z:
                    np.testing.assert_array_equal(z['source_rows'],d.iloc[v].source_row_index);outside[family]=z['probabilities'];pred.loc[v,sid+' | '+family]=z['probabilities']
                    if family in config.ENSEMBLE_MEMBERS:np.testing.assert_array_equal(z['inner_source_rows'],d.iloc[i].source_row_index);inside.append(z['inner_oof'])
            blend=fit_blend('Expanded log-loss blend',np.column_stack(inside),d.iloc[i].outcome_m1.to_numpy(int),config.ENSEMBLE_MEMBERS)
            pred.loc[v,sid+' | ensemble']=predict_blend(blend,np.column_stack([outside[x] for x in config.ENSEMBLE_MEMBERS]),config.ENSEMBLE_MEMBERS)
            weights.append(dict(set_id=sid,outer_fold=k,members=list(config.ENSEMBLE_MEMBERS),weights=blend['weights'].tolist()))
    if pred.isna().any().any():raise RuntimeError('Incomplete predictions')
    pred.to_csv(p/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0});write_json(p/'weights.json',weights)
    write_json(p/'assembly.json',dict(status='assembled',predictions_sha256=digest(p/'predictions.csv.gz'),weights_sha256=digest(p/'weights.json')))
