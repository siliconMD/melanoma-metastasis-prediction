"""Retained pooled calibration intervals and completeness-stratified summaries.

These are descriptive fixed-OOF analyses. Wald calibration intervals do not
include uncertainty from training, selection or overlapping training samples.
No model is fitted or selected for prediction in this module.
"""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
if not __package__:__package__=Path(__file__).resolve().parent.name
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import expit,logit
from sklearn.metrics import average_precision_score,roc_auc_score
from . import config
from .storage import check_run,read_json,write_json,digest,new_run,atomic

def calibration_interval(y,p):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    if y.ndim!=1 or p.shape!=y.shape or not len(y):raise ValueError('Invalid probability/outcome shapes')
    if not np.isfinite(y).all() or not np.isfinite(p).all() or not set(np.unique(y))<={0,1} or np.any((p<0)|(p>1)):
        raise ValueError('Invalid probabilities or binary outcomes')
    if len(np.unique(y))<2 or np.ptp(p)<1e-12:raise ValueError('Calibration is not estimable')
    z=np.c_[np.ones(len(y)),logit(np.clip(p,1e-8,1-1e-8))];coef=np.array([0.,1.]);converged=False
    for _ in range(100):
        pr=expit(z@coef);h=z.T@(z*(pr*(1-pr))[:,None]);step=np.linalg.solve(h,z.T@(pr-y));coef-=step
        if max(abs(step))<1e-12:converged=True;break
    pr=expit(z@coef);score=z.T@(pr-y)
    if not converged or not np.isfinite(coef).all() or max(abs(score))>=1e-7:raise ValueError('Calibration did not converge')
    h=z.T@(z*(pr*(1-pr))[:,None]);se=np.sqrt(np.diag(np.linalg.inv(h)))
    if not np.isfinite(se).all():raise ValueError('Invalid calibration uncertainty')
    return dict(mean_risk=float(p.mean()),expected_observed=float(p.sum()/y.sum()),
                intercept=float(coef[0]),intercept_low=float(coef[0]-1.96*se[0]),intercept_high=float(coef[0]+1.96*se[0]),
                slope=float(coef[1]),slope_low=float(coef[1]-1.96*se[1]),slope_high=float(coef[1]+1.96*se[1]),
                logit_clipped_n=int(np.sum((p<1e-8)|(p>1-1e-8))))

def calibration_points(y,p,bins=10):
    """Return equal-count calibration points with deterministic tie handling."""
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    if y.shape!=p.shape or y.ndim!=1 or len(y)<bins or bins<2:
        raise ValueError('Invalid calibration-plot inputs')
    groups=np.array_split(np.argsort(p,kind='stable'),bins)
    rows=[dict(bin=i+1,n=len(group),mean_predicted=float(p[group].mean()),observed_fraction=float(y[group].mean())) for i,group in enumerate(groups)]
    if any(not row['n'] for row in rows):raise ValueError('Empty calibration bin')
    return pd.DataFrame(rows)

def calibration_figure(points,output):
    colors=['#245C91','#C36A1A','#338368','#854B9B']
    fig,axis=plt.subplots(figsize=(6.3,5.2))
    largest=0.
    for (model,frame),color in zip(points.groupby('model',sort=False),colors):
        axis.plot(frame.mean_predicted,frame.observed_fraction,marker='o',ms=4,lw=1.25,label=model,color=color)
        largest=max(largest,float(frame[['mean_predicted','observed_fraction']].to_numpy().max()))
    limit=max(.01,largest*1.08)
    axis.plot([0,limit],[0,limit],'--',color='gray',lw=1,label='Ideal')
    axis.set(xlim=(0,limit),ylim=(0,limit),xlabel='Mean predicted probability',ylabel='Observed event fraction')
    axis.legend(frameon=False,fontsize=8)
    fig.tight_layout();fig.savefig(output,dpi=600,bbox_inches='tight');plt.close(fig)

def report(run,output):
    src,manifest=check_run(run);a=read_json(src/'assembly.json')
    if digest(src/'predictions.csv.gz')!=a['predictions_sha256']:raise ValueError('Changed predictions')
    d=pd.read_csv(src/'cohort.csv.gz',low_memory=False);p=pd.read_csv(src/'predictions.csv.gz',float_precision='round_trip')
    np.testing.assert_array_equal(d.source_row_index,p.source_row_index);np.testing.assert_array_equal(d.outcome_m1,p.outcome_m1)
    if p.groupby('exact_record_group').outer_fold.nunique().max()!=1:raise ValueError('Groups cross outer folds')
    if set(d.component_complete.unique())!={True,False}:raise ValueError('Unexpected completeness values')
    y=p.outcome_m1.to_numpy(int);rows=[];subgroups=[];points=[]
    for sid in config.ACTIVE_SETS:
        for name in config.MAIN_MODELS:
            col=sid+' | '+name;q=p[col].to_numpy()
            rows.append(dict(set_id=sid,model=config.DISPLAY[name],**calibration_interval(y,q)))
            if sid=='clinical_year':
                point=calibration_points(y,q);point.insert(0,'model',config.DISPLAY[name]);points.append(point)
                for complete in [True,False]:
                    mask=d.component_complete.eq(complete).to_numpy();yy=y[mask];qq=q[mask]
                    subgroups.append(dict(model=config.DISPLAY[name],complete=complete,n=int(mask.sum()),events=int(yy.sum()),
                                          ap=float(average_precision_score(yy,qq)),auroc=float(roc_auc_score(yy,qq)),brier=float(np.mean((yy-qq)**2))))
    folds=[dict(fold=int(k),n=len(g),events=int(g.outcome_m1.sum()),train_n=len(p)-len(g)) for k,g in p.groupby('outer_fold')]
    out=new_run(output,src/'cohort.csv.gz')
    tables=[('calibration_intervals.csv',pd.DataFrame(rows)),('calibration_by_decile.csv',pd.concat(points,ignore_index=True)),('completeness_performance.csv',pd.DataFrame(subgroups)),('fold_counts.csv',pd.DataFrame(folds))]
    for name,table in tables:
        atomic(out/name,lambda f,t=table:t.to_csv(f,index=False))
    calibration_figure(tables[1][1],out/'calibration_by_decile.png')
    outputs=[name for name,_ in tables]+['calibration_by_decile.png']
    write_json(out/'completion.json',dict(status='complete',prediction_sha256=digest(src/'predictions.csv.gz'),cohort_sha256=digest(src/'cohort.csv.gz'),
                                         source_sha256=digest(Path(__file__)),calibration_scope='Pooled fixed-OOF joint intercept/slope; inverse-information Wald 95% intervals',
                                         calibration_figure_scope='Descriptive pooled out-of-fold calibration in ten approximately equal-count bins per model; no fitted calibration curve.',
                                         completeness_scope='Descriptive case-mix strata, not a controlled imputation sensitivity or population representativeness claim',
                                         outputs={n:digest(out/n) for n in outputs}))
    validate(src,out)
    print('Completed 12 pooled calibration rows, 40 calibration-plot points, eight completeness rows, and five fold counts.')

def validate(run,output):
    src,_=check_run(run);out=Path(output).resolve();record=read_json(out/'completion.json')
    if record.get('status')!='complete':raise ValueError('Diagnostics are not complete')
    if record.get('prediction_sha256')!=digest(src/'predictions.csv.gz') or record.get('cohort_sha256')!=digest(src/'cohort.csv.gz'):
        raise ValueError('Diagnostics do not match the verified primary run')
    for name,expected in record.get('outputs',{}).items():
        if digest(out/name)!=expected:raise ValueError('Changed diagnostic output: '+name)
    expected_rows={'calibration_intervals.csv':12,'calibration_by_decile.csv':40,'completeness_performance.csv':8,'fold_counts.csv':5}
    for name,count in expected_rows.items():
        table=pd.read_csv(out/name)
        if len(table)!=count or not np.isfinite(table.select_dtypes(include=[np.number]).to_numpy()).all():
            raise ValueError('Invalid diagnostic table: '+name)
    points=pd.read_csv(out/'calibration_by_decile.csv')
    if points.groupby('model').size().nunique()!=1 or points.groupby('model').size().iloc[0]!=10:
        raise ValueError('Each calibration display requires ten bins')
    result=dict(status='verified',completion_sha256=digest(out/'completion.json'),prediction_sha256=record['prediction_sha256'],outputs=record['outputs'])
    write_json(out/'independent_validation.json',result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args();report(a.run,a.output)
