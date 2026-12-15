"""Aggregate performance from new OOF predictions; no fitting or selection."""
import numpy as np
import pandas as pd
from . import config,metrics
from .storage import check_run,read_json,digest,write_json,atomic

def holm_adjust(p_values):
    """Return Holm-adjusted P values in the original order.

    This is deliberately limited to a clearly supplied family.  It prevents
    the manuscript reporter from silently reusing the older 17/500-family
    Bonferroni corrections.
    """
    p=np.asarray(p_values,dtype=float)
    if p.ndim!=1 or len(p)==0 or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError('Holm adjustment requires finite one-dimensional P values in [0, 1]')
    order=np.argsort(p,kind='mergesort');adjusted=np.empty_like(p);running=0.
    m=len(p)
    for rank,index in enumerate(order):
        running=max(running,(m-rank)*p[index])
        adjusted[index]=min(1.,running)
    return adjusted

def bootstrap(data,name,draws=config.BOOTSTRAP_DRAWS):
    caches=[]
    for k in range(5):
        s=data.loc[data.outer_fold.eq(k)];codes,groups=pd.factorize(s.exact_record_group,sort=True)
        caches.append((codes,len(groups),metrics.plan(s.outcome_m1.to_numpy(int),s[name].to_numpy(),s.source_row_index.to_numpy())))
    rng=np.random.default_rng(config.BOOTSTRAP_SEED);values=np.zeros((draws,len(metrics.METRICS)))
    for b in range(draws):
        for codes,ng,pl in caches:
            w=np.bincount(rng.integers(0,ng,ng),minlength=ng)[codes];values[b]+=metrics.weighted_metrics(pl,w)/5
    if not np.isfinite(values).all():raise RuntimeError('Bootstrap drew an unestimable sample')
    return values


def mean_fold_point(data,name):
    values=[]
    for k in range(5):
        s=data.loc[data.outer_fold.eq(k)]
        values.append(metrics.weighted_metrics(metrics.plan(s.outcome_m1.to_numpy(int),s[name].to_numpy(),s.source_row_index.to_numpy()),np.ones(len(s))))
    return np.mean(values,axis=0)

def report(run_path):
    p,manifest=check_run(run_path);assembly=read_json(p/'assembly.json')
    if digest(p/'predictions.csv.gz')!=assembly['predictions_sha256']:raise RuntimeError('Assembled predictions changed')
    data=pd.read_csv(p/'predictions.csv.gz',float_precision='round_trip');rows=[];foldrows=[];boots={};points={}
    active_sets=manifest['active_sets']
    for sid in active_sets:
        for model in config.MAIN_MODELS:
            name=sid+' | '+model;vectors=[]
            for k in range(5):
                s=data.loc[data.outer_fold.eq(k)];v=metrics.weighted_metrics(metrics.plan(s.outcome_m1.to_numpy(int),s[name].to_numpy(),s.source_row_index.to_numpy()),np.ones(len(s)))
                vectors.append(v);foldrows.append(dict(set_id=sid,model=config.DISPLAY[model],fold=k,**dict(zip(metrics.METRICS,v))))
            mean=np.mean(vectors,axis=0);points[name]=mean
            pl=metrics.plan(data.outcome_m1.to_numpy(int),data[name].to_numpy(),data.source_row_index.to_numpy());pooled=metrics.weighted_metrics(pl,np.ones(len(data)))
            cache=p/(sid+'__'+model+'.bootstrap.npz')
            if cache.exists():
                with np.load(cache) as z:
                    if str(z['predictions_sha256'])!=assembly['predictions_sha256']:raise RuntimeError('Stale bootstrap cache')
                    samples=z['values'].copy()
            else:
                samples=bootstrap(data,name);atomic(cache,lambda f:np.savez_compressed(f,values=samples,predictions_sha256=assembly['predictions_sha256']))
            boots[name]=samples;ci=np.quantile(samples,[.025,.975],axis=0)
            row=dict(set_id=sid,model=config.DISPLAY[model],n=len(data),events=int(data.outcome_m1.sum()))
            for j,metric in enumerate(metrics.METRICS):
                row.update({f'mean_fold_{metric}':mean[j],f'mean_fold_{metric}_lower95':ci[0,j],f'mean_fold_{metric}_upper95':ci[1,j],f'pooled_{metric}':pooled[j]})
            row['pooled_expected_observed']=float(data[name].sum()/data.outcome_m1.sum())
            row.update(metrics.calibration(data.outcome_m1.to_numpy(int),data[name].to_numpy()))
            rows.append(row);print('Reported',name,flush=True)
    paired=[]
    for sid in active_sets:
        for model in ('ebm','mlp','ensemble'):
            name=sid+' | '+model;ref=sid+' | lr';delta=boots[name]-boots[ref];estimate=points[name]-points[ref]
            ci=np.quantile(delta,[.025,.975],axis=0)
            for j,metric in enumerate(metrics.METRICS):
                pv=float((1+np.sum(np.abs(delta[:,j]-estimate[j])>=abs(estimate[j])))/(len(delta)+1))
                paired.append(dict(set_id=sid,model=config.DISPLAY[model],comparator=config.DISPLAY['lr'],metric='mean_fold_'+metric,difference=estimate[j],lower95=ci[0,j],upper95=ci[1,j],nominal_p=pv,holm_p=np.nan,holm_family_size=np.nan))
    paired_df=pd.DataFrame(paired)
    # The manuscript's planned family is the three AP comparisons versus LR
    # within each predictor set.  Other metrics remain descriptive and retain
    # no multiplicity-adjusted P value.
    ap_mask=paired_df.metric.eq('mean_fold_ap')
    for sid,index in paired_df.loc[ap_mask].groupby('set_id',sort=False).groups.items():
        if len(index)!=3:raise RuntimeError(f'Expected exactly three AP comparisons for {sid}, found {len(index)}')
        paired_df.loc[index,'holm_p']=holm_adjust(paired_df.loc[index,'nominal_p'].to_numpy())
        paired_df.loc[index,'holm_family_size']=3
    contrasts=[]
    analysis=manifest['analysis']
    if analysis in ('race','no-year'):
        reference_file=p/'reference_primary_predictions.csv.gz'
        if digest(reference_file)!=manifest['reference_predictions_sha256']:
            raise RuntimeError('Primary reference predictions changed')
        reference=pd.read_csv(reference_file,float_precision='round_trip')
        np.testing.assert_array_equal(reference.source_row_index,data.source_row_index)
        np.testing.assert_array_equal(reference.outcome_m1.to_numpy(int),data.outcome_m1.to_numpy(int))
        sid=active_sets[0]
        for model in config.MAIN_MODELS:
            new_name=sid+' | '+model;ref_name='clinical_year | '+model
            ref_boot=bootstrap(reference,ref_name);delta=boots[new_name]-ref_boot
            estimate=points[new_name]-mean_fold_point(reference,ref_name)
            ci=np.quantile(delta,[.025,.975],axis=0)
            for j,metric in enumerate(metrics.METRICS):
                contrasts.append(dict(analysis=analysis,set_id=sid,model=config.DISPLAY[model],comparator='Verified September 18 primary model',metric='mean_fold_'+metric,difference=estimate[j],lower95=ci[0,j],upper95=ci[1,j],inference='Descriptive paired sensitivity contrast; no multiplicity adjustment'))
    elif analysis=='c449':
        with_id='c449_with_site';without_id='c449_without_site'
        for model in config.MAIN_MODELS:
            a=with_id+' | '+model;b=without_id+' | '+model;delta=boots[a]-boots[b];estimate=points[a]-points[b];ci=np.quantile(delta,[.025,.975],axis=0)
            for j,metric in enumerate(metrics.METRICS):
                contrasts.append(dict(analysis=analysis,set_id=with_id,model=config.DISPLAY[model],comparator='Same C44.9-inclusive model without anatomical site',metric='mean_fold_'+metric,difference=estimate[j],lower95=ci[0,j],upper95=ci[1,j],inference='Descriptive paired sensitivity contrast; no multiplicity adjustment'))
    outputs=[('main_results.csv',pd.DataFrame(rows)),('fold_results.csv',pd.DataFrame(foldrows)),('paired_comparisons.csv',paired_df),('sensitivity_comparisons.csv',pd.DataFrame(contrasts))]
    for name,df in outputs:atomic(p/name,lambda f,t=df:t.to_csv(f,index=False))
    write_json(p/'report_status.json',dict(status='main_report_complete',draws=config.BOOTSTRAP_DRAWS,interval_scope='Conditional on fixed out-of-fold predictions; not a full-refit interval',
        paired_scope='Holm adjustment across the three average-precision comparisons versus logistic regression within each predictor set. Other metrics are descriptive and unadjusted.',
        remaining='Supplementary analyses and any higher-resolution resampling have separate completion gates.',
        sensitivity_scope='Race, no-year and anatomical-site contrasts are descriptive; the known-race run is a restricted-population refit and is reported without a paired claim.',
        outputs={name:digest(p/name) for name,_ in outputs}))
