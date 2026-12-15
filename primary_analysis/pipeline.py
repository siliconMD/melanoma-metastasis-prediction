"""Raw-to-five-fold fitting. No previous analysis directory is an input."""
import gzip,sys,time
from pathlib import Path
import cloudpickle
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from . import config,models,cohort,validation
from .data_contract import RAW_SHA256
from .storage import PACKAGE,digest,atomic,write_json,read_json,new_run,check_run

def initialize(raw_path,output,checkpoint,runtimes):
    raw_path=Path(raw_path).resolve();checkpoint=Path(checkpoint).resolve()
    if digest(raw_path)!=RAW_SHA256:raise ValueError('This reproduction requires the unchanged study export; raw hash mismatch')
    if digest(checkpoint)!=config.CHECKPOINT_SHA256:raise ValueError('Official checkpoint hash mismatch')
    raw=pd.read_csv(raw_path,dtype=str,keep_default_na=False)
    dictionary=read_json(PACKAGE/'export_dictionary.json')
    if raw.shape!=(59191,48) or list(raw)!=list(dictionary):raise ValueError('Export dimensions/ordered columns mismatch')
    all_data,profile=cohort.prepare(raw,dictionary)
    selected=all_data.loc[all_data.primary_cutaneous_eligible].reset_index()
    # Match the original CSV round-trip types before defining folds/model frames.
    # Original source index remains an explicit identifier, never a predictor.
    if len(selected)!=56420 or int(selected.outcome_m1.sum())!=694:raise ValueError('Study cohort counts differ')
    p=new_run(output,raw_path)
    for name,frame in [('all_derived.csv.gz',all_data.reset_index()),('cohort.csv.gz',selected)]:
        atomic(p/name,lambda f,df=frame:df.to_csv(f,index=False,compression={'method':'gzip','mtime':0}))
    selected=pd.read_csv(p/'cohort.csv.gz',low_memory=False)
    assignment=np.full(len(selected),-1)
    for k,(_,v) in enumerate(validation.splits(selected,config.OUTER_FOLDS,config.SEED)):assignment[v]=k
    meta=selected[['source_row_index',validation.GROUP,'outcome_m1','component_complete']].copy();meta['outer_fold']=assignment
    atomic(p/'folds.csv.gz',lambda f:meta.to_csv(f,index=False,compression={'method':'gzip','mtime':0}))
    jobs=[dict(id=f'{s}__{m}__fold{k}',set_id=s,family=m,fold=k) for s in config.ACTIVE_SETS for k in range(config.OUTER_FOLDS) for m in config.BASE_MODELS]
    for role,exe in runtimes.items():
        if not Path(exe).is_file():raise ValueError('Missing runtime '+role)
    write_json(p/'manifest.json',dict(schema_version=1,n=len(selected),events=int(selected.outcome_m1.sum()),raw_sha256=digest(raw_path),
        source_hashes={f.name:digest(f) for f in PACKAGE.iterdir() if f.suffix in ('.py','.json')},
        cohort_sha256=digest(p/'cohort.csv.gz'),folds_sha256=digest(p/'folds.csv.gz'),
        checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),runtimes=runtimes,
        jobs=jobs,outer_folds=5,inner_folds=3,seed=config.SEED,validation='grouped five-fold cross-validation',status='initialized'))
    print(f'Initialized private raw-to-results reproduction: {len(jobs)} outer-family jobs',flush=True)

def worker(run_path,ident):
    p,manifest=check_run(run_path);job=next((x for x in manifest['jobs'] if x['id']==ident),None)
    if job is None:raise ValueError('Unknown job identifier')
    if (p/(ident+'.json')).exists():raise FileExistsError('Job already complete; scheduler must validate and reuse it')
    frame=pd.read_csv(p/'cohort.csv.gz',low_memory=False)
    spec=config.validate_set(job['set_id']);frame=frame[list(spec.columns)+['source_row_index',validation.GROUP,'outcome_m1']]
    i,v=validation.splits(frame,5,config.SEED)[job['fold']];train=frame.iloc[i].copy();query=frame.iloc[v].drop(columns='outcome_m1').copy()
    if set(train[validation.GROUP]) & set(query[validation.GROUP]):raise ValueError('Outer group overlap')
    inner=validation.splits(train,3,config.SEED+100+job['fold']);family=job['family'];logs=[];started=time.time()
    candidates=config.candidates(family)
    # Tuned families select their established grids. TabICL has one fixed candidate.
    # LR/EBM are fixed standalone comparators and do not need inner predictions.
    for c,params in enumerate(candidates):
        checkpoint=p/(ident+f'.candidate{c}.npz');logpath=p/(ident+f'.candidate{c}.json')
        if family in ('spline_lr','random_forest','mlp','catboost','tabicl'):
            if logpath.exists():
                log=read_json(logpath)
                if digest(checkpoint)!=log['prediction_sha256']:raise RuntimeError('Candidate checkpoint changed')
                with np.load(checkpoint) as z:
                    np.testing.assert_array_equal(z['source_rows'],train.source_row_index)
                    oof=z['probabilities'].copy()
            else:
                oof=np.full(len(train),np.nan);aps=[]
                for j,(a,b) in enumerate(inner):
                    if set(train.iloc[a][validation.GROUP])&set(train.iloc[b][validation.GROUP]):raise ValueError('Inner group overlap')
                    part=p/(ident+f'.candidate{c}.inner{j}.npz')
                    partlog=p/(ident+f'.candidate{c}.inner{j}.json')
                    if partlog.exists():
                        saved=read_json(partlog)
                        if saved['parameters']!=params or saved['seed']!=config.fit_seed(job['fold'],j) or digest(part)!=saved['prediction_sha256']:
                            raise RuntimeError('Inner checkpoint configuration/integrity failure')
                        with np.load(part) as z:
                            np.testing.assert_array_equal(z['source_rows'],train.iloc[b].source_row_index)
                            oof[b]=z['probabilities']
                    else:
                        bundle=models.fit(family,params,train.iloc[a],job['set_id'],config.fit_seed(job['fold'],j),manifest['checkpoint'])
                        oof[b]=models.predict(bundle,train.iloc[b].drop(columns='outcome_m1'))
                        atomic(part,lambda f:np.savez_compressed(f,source_rows=train.iloc[b].source_row_index.to_numpy(),probabilities=oof[b]))
                        write_json(partlog,dict(parameters=params,seed=config.fit_seed(job['fold'],j),prediction_sha256=digest(part)))
                        del bundle
                    aps.append(float(average_precision_score(train.iloc[b].outcome_m1,oof[b])))
                    print(ident,'candidate',c,'inner',j,'complete',flush=True)
                atomic(checkpoint,lambda f:np.savez_compressed(f,source_rows=train.source_row_index.to_numpy(),probabilities=oof))
                log=dict(parameters=params,inner_ap=aps,mean_inner_ap=float(np.mean(aps)),prediction_sha256=digest(checkpoint))
                write_json(logpath,log)
            logs.append(log)
        else:logs.append(dict(parameters=params,mean_inner_ap=None))
    chosen=max(range(len(logs)),key=lambda c:logs[c]['mean_inner_ap']) if family in ('spline_lr','random_forest','mlp','catboost') else 0
    params=logs[chosen]['parameters']
    bundle=models.fit(family,params,train,job['set_id'],config.fit_seed(job['fold'],9),manifest['checkpoint'])
    prob=models.predict(bundle,query)
    changed=query.iloc[:16].copy()
    for col in ['outcome_m1','t_stage','derived_m','surgery','patient_id']:changed[col]='NOT_A_PREDICTOR'
    np.testing.assert_allclose(models.predict(bundle,changed),prob[:16],rtol=1e-5,atol=1e-7)
    modelpath=p/(ident+'.pkl.gz')
    def save_model(f):
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as z:cloudpickle.dump(bundle,z)
    atomic(modelpath,save_model)
    del bundle
    with gzip.open(modelpath,'rb') as f:restored=cloudpickle.load(f)
    np.testing.assert_allclose(models.predict(restored,query.iloc[:32]),prob[:32],rtol=1e-5,atol=1e-7)
    values=dict(source_rows=query.source_row_index.to_numpy(),probabilities=prob)
    if family in ('spline_lr','random_forest','mlp','catboost','tabicl'):
        with np.load(p/(ident+f'.candidate{chosen}.npz')) as z:
            values.update(inner_source_rows=z['source_rows'].copy(),inner_oof=z['probabilities'].copy())
    result=p/(ident+'.npz');atomic(result,lambda f:np.savez_compressed(f,**values))
    check_run(p)
    write_json(p/(ident+'.json'),dict(status='complete',job=job,selected_candidate=chosen,selected_parameters=params,candidates=logs,
        model_sha256=digest(modelpath),prediction_sha256=digest(result),elapsed_seconds=time.time()-started,reload_sample_n=min(32,len(query))))
    print('Completed',ident,flush=True)

def assemble(run_path):
    from .ensembles import fit_blend,predict_blend
    p,m=check_run(run_path);data=pd.read_csv(p/'cohort.csv.gz',low_memory=False);pred=pd.read_csv(p/'folds.csv.gz',float_precision='round_trip')
    weights=[]
    for s in config.ACTIVE_SETS:
        for name in config.BASE_MODELS+('ensemble',):pred[s+' | '+name]=np.nan
        for k,(i,v) in enumerate(validation.splits(data,5,config.SEED)):
            inside={};outside={}
            for name in config.BASE_MODELS:
                ident=f'{s}__{name}__fold{k}';log=read_json(p/(ident+'.json'));file=p/(ident+'.npz')
                if digest(file)!=log['prediction_sha256']:raise RuntimeError('Prediction checkpoint changed')
                with np.load(file) as z:
                    np.testing.assert_array_equal(z['source_rows'],data.iloc[v].source_row_index)
                    outside[name]=z['probabilities'].copy();pred.loc[v,s+' | '+name]=outside[name]
                    if name in ('mlp','catboost','tabicl'):
                        np.testing.assert_array_equal(z['inner_source_rows'],data.iloc[i].source_row_index)
                        inside[name]=z['inner_oof'].copy()
            members=('mlp','catboost','tabicl')
            b=fit_blend('Expanded log-loss blend',np.column_stack([inside[x] for x in members]),data.iloc[i].outcome_m1.to_numpy(int),members)
            pred.loc[v,s+' | ensemble']=predict_blend(b,np.column_stack([outside[x] for x in members]),members)
            weights.append(dict(set_id=s,outer_fold=k,members=list(members),weights=b['weights'].tolist()))
    if pred.isna().any().any():raise RuntimeError('Incomplete assembled predictions')
    atomic(p/'predictions.csv.gz',lambda f:pred.to_csv(f,index=False,compression={'method':'gzip','mtime':0}))
    write_json(p/'weights.json',weights)
    write_json(p/'assembly.json',dict(status='assembled',predictions_sha256=digest(p/'predictions.csv.gz'),weights_sha256=digest(p/'weights.json')))
