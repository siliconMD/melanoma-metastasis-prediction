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

def report(run,output):
    src,manifest=check_run(run);a=read_json(src/'assembly.json')
    if digest(src/'predictions.csv.gz')!=a['predictions_sha256']:raise ValueError('Changed predictions')
    d=pd.read_csv(src/'cohort.csv.gz',low_memory=False);p=pd.read_csv(src/'predictions.csv.gz',float_precision='round_trip')
    np.testing.assert_array_equal(d.source_row_index,p.source_row_index);np.testing.assert_array_equal(d.outcome_m1,p.outcome_m1)
    if p.groupby('exact_record_group').outer_fold.nunique().max()!=1:raise ValueError('Groups cross outer folds')
    if set(d.component_complete.unique())!={True,False}:raise ValueError('Unexpected completeness values')
    y=p.outcome_m1.to_numpy(int);rows=[];subgroups=[]
    for sid in config.ACTIVE_SETS:
        for name in config.MAIN_MODELS:
            col=sid+' | '+name;q=p[col].to_numpy()
            rows.append(dict(set_id=sid,model=config.DISPLAY[name],**calibration_interval(y,q)))
            if sid=='clinical_year':
                for complete in [True,False]:
                    mask=d.component_complete.eq(complete).to_numpy();yy=y[mask];qq=q[mask]
                    subgroups.append(dict(model=config.DISPLAY[name],complete=complete,n=int(mask.sum()),events=int(yy.sum()),
                                          ap=float(average_precision_score(yy,qq)),auroc=float(roc_auc_score(yy,qq)),brier=float(np.mean((yy-qq)**2))))
    folds=[dict(fold=int(k),n=len(g),events=int(g.outcome_m1.sum()),train_n=len(p)-len(g)) for k,g in p.groupby('outer_fold')]
    out=new_run(output,src/'cohort.csv.gz')
    for name,table in [('calibration_intervals.csv',pd.DataFrame(rows)),('completeness_performance.csv',pd.DataFrame(subgroups)),('fold_counts.csv',pd.DataFrame(folds))]:
        atomic(out/name,lambda f,t=table:t.to_csv(f,index=False))
    write_json(out/'completion.json',dict(status='complete',prediction_sha256=digest(src/'predictions.csv.gz'),cohort_sha256=digest(src/'cohort.csv.gz'),
                                         source_sha256=digest(Path(__file__)),calibration_scope='Pooled fixed-OOF joint intercept/slope; inverse-information Wald 95% intervals',
                                         completeness_scope='Descriptive case-mix strata, not a controlled imputation sensitivity or population representativeness claim',
                                         outputs={n:digest(out/n) for n in ['calibration_intervals.csv','completeness_performance.csv','fold_counts.csv']}))
    print('Completed 12 pooled calibration rows, eight completeness rows, and five fold counts.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args();report(a.run,a.output)
