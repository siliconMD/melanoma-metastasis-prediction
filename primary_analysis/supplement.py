"""Matched imputation phase using only artifacts created by the new pipeline."""
import os,sys,argparse,importlib
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
PACKAGE_NAME=Path(__file__).resolve().parent.name
if not __package__:__package__=PACKAGE_NAME
import gzip,time
import numpy as np
import pandas as pd
import cloudpickle
from . import config,models,validation,reporting
from .imputation import ConditionalNumericImputer
from .storage import PACKAGE,new_run,check_run,read_json,write_json,atomic,digest

def initialize(main_run,output):
    src,m=check_run(main_run);assembly=read_json(src/'assembly.json')
    if digest(src/'predictions.csv.gz')!=assembly['predictions_sha256'] or digest(src/'weights.json')!=assembly['weights_sha256']:raise ValueError('Main predictions or weights changed')
    jobs=[]
    for k in range(5):
        for family in config.BASE_MODELS:
            rec=read_json(src/f'clinical_year__{family}__fold{k}.json')
            jobs.append(dict(id=f'clinical_year__{family}__fold{k}',set_id='clinical_year',family=family,fold=k,parameters=rec['selected_parameters'],worker_script='supplement.py'))
    p=new_run(output,src/'cohort.csv.gz')
    for name in ['cohort.csv.gz','folds.csv.gz','weights.json']:
        atomic(p/name,lambda f,n=name:f.write((src/n).read_bytes()))
    write_json(p/'manifest.json',dict(schema_version=1,n=m['n'],events=m['events'],jobs=jobs,seed=config.SEED,outer_folds=5,inner_folds=0,
        cohort_sha256=digest(p/'cohort.csv.gz'),folds_sha256=digest(p/'folds.csv.gz'),runtimes=m['runtimes'],checkpoint=m['checkpoint'],
        source_hashes={f.name:digest(f) for f in PACKAGE.iterdir() if f.suffix in ('.py','.json')},main_run=str(src),main_manifest_sha256=digest(src/'manifest.json'),
        main_predictions_sha256=assembly['predictions_sha256'],weights_sha256=digest(p/'weights.json'),
        design='Same five folds, original selected model configurations/seeds and ensemble weights; only numeric imputation changes'))

def worker(run_path,ident):
    p,m=check_run(run_path);job=next(x for x in m['jobs'] if x['id']==ident);d=pd.read_csv(p/'cohort.csv.gz',low_memory=False)
    fields=list(config.SETS['clinical_year'].columns)+['source_row_index',validation.GROUP,'outcome_m1'];d=d[fields]
    a,b=validation.splits(d,5,config.SEED)[job['fold']];tr=d.iloc[a].copy();q=d.iloc[b].drop(columns='outcome_m1').copy();seed=config.fit_seed(job['fold'],9)
    start=time.time();im=ConditionalNumericImputer(seed).fit(tr)
    bundle=models.fit(job['family'],job['parameters'],im.transform(tr),'clinical_year',seed,m['checkpoint']);prob=models.predict(bundle,im.transform(q))
    changed=q.iloc[:16].assign(outcome_m1=999,t_stage='FORBIDDEN');np.testing.assert_allclose(models.predict(bundle,im.transform(changed)),prob[:16],rtol=1e-5,atol=1e-7)
    mp=p/(ident+'.pkl.gz')
    def save(f):
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as z:cloudpickle.dump(dict(imputer=im,bundle=bundle),z)
    atomic(mp,save)
    with gzip.open(mp,'rb') as f:restored=cloudpickle.load(f)
    np.testing.assert_allclose(models.predict(restored['bundle'],restored['imputer'].transform(q.iloc[:32])),prob[:32],rtol=1e-5,atol=1e-7)
    out=p/(ident+'.npz');atomic(out,lambda f:np.savez_compressed(f,source_rows=q.source_row_index.to_numpy(),probabilities=prob))
    check_run(p);write_json(p/(ident+'.json'),dict(status='complete',job=job,prediction_sha256=digest(out),model_sha256=digest(mp),seconds=time.time()-start,imputation_warnings=im.warnings_))

def assemble_report(run_path):
    p,m=check_run(run_path);src=Path(m['main_run'])
    if digest(src/'predictions.csv.gz')!=m['main_predictions_sha256'] or digest(p/'weights.json')!=m['weights_sha256']:raise ValueError('Reference prediction/weight integrity failure')
    original=pd.read_csv(src/'predictions.csv.gz',float_precision='round_trip');pred=pd.read_csv(p/'folds.csv.gz',float_precision='round_trip');weights=read_json(p/'weights.json')
    for name in config.BASE_MODELS+('ensemble',):pred['clinical_year | '+name]=np.nan
    for k in range(5):
        ix=np.flatnonzero(pred.outer_fold.eq(k));values={}
        for model in config.BASE_MODELS:
            ident=f'clinical_year__{model}__fold{k}';rec=read_json(p/(ident+'.json'))
            if digest(p/(ident+'.npz'))!=rec['prediction_sha256']:raise ValueError('Changed sensitivity predictions')
            with np.load(p/(ident+'.npz')) as z:
                np.testing.assert_array_equal(z['source_rows'],pred.iloc[ix].source_row_index);values[model]=z['probabilities'].copy()
            pred.loc[ix,'clinical_year | '+model]=values[model]
        w=next(x for x in weights if x['set_id']=='clinical_year' and x['outer_fold']==k)
        if w['members']!=['mlp','catboost','tabicl']:raise ValueError('Unexpected weight order')
        pred.loc[ix,'clinical_year | ensemble']=np.column_stack([values[x] for x in w['members']])@np.array(w['weights'])
    pd.testing.assert_frame_equal(pred[['source_row_index','exact_record_group','outer_fold']],original[['source_row_index','exact_record_group','outer_fold']],check_exact=True)
    atomic(p/'predictions.csv.gz',lambda f:pred.to_csv(f,index=False,compression={'method':'gzip','mtime':0}))
    rows=[];paired=[]
    for model in config.MAIN_MODELS:
        name='clinical_year | '+model;draws=[];points=[]
        for strategy,data in [('original',original),('imputed',pred)]:
            samples=reporting.bootstrap(data,name);draws.append(samples)
            vals=[]
            for k in range(5):
                s=data.loc[data.outer_fold.eq(k)];vals.append(reporting.metrics.weighted_metrics(reporting.metrics.plan(s.outcome_m1.to_numpy(int),s[name].to_numpy(),s.source_row_index.to_numpy()),np.ones(len(s))))
            point=np.mean(vals,axis=0);points.append(point);ci=np.quantile(samples,[.025,.975],axis=0)
            for j,metric in enumerate(reporting.metrics.METRICS):rows.append(dict(model=config.DISPLAY[model],strategy=strategy,metric=metric,mean_fold=point[j],lower95=ci[0,j],upper95=ci[1,j]))
        delta=draws[1][:,0]-draws[0][:,0];estimate=points[1][0]-points[0][0];lo,hi=np.quantile(delta,[.025,.975]);pv=(1+np.sum(abs(delta-estimate)>=abs(estimate)))/(len(delta)+1)
        paired.append(dict(model=config.DISPLAY[model],delta_ap=estimate,lower95=lo,upper95=hi,p=float(pv)))
    ps=np.array([r['p'] for r in paired]);order=np.argsort(ps);adjusted=np.empty(4);adjusted[order]=np.minimum(1,np.maximum.accumulate(ps[order]*np.arange(4,0,-1)))
    for row,val in zip(paired,adjusted):row['holm_p_four_ap']=float(val)
    for name,data in [('missingness_results.csv',pd.DataFrame(rows)),('missingness_paired.csv',pd.DataFrame(paired))]:atomic(p/name,lambda f,t=data:t.to_csv(f,index=False))
    write_json(p/'completion.json',dict(status='missingness_complete',predictions_sha256=digest(p/'predictions.csv.gz'),draws=config.BOOTSTRAP_DRAWS))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','worker','report']);p.add_argument('--run',required=True);p.add_argument('--output');p.add_argument('--job');a=p.parse_args()
    if a.command=='prepare':initialize(a.run,a.output)
    elif a.command=='worker':worker(a.run,a.job)
    else:assemble_report(a.run)
