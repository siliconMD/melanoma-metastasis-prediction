"""Aggregate descriptions and figures from this release's grouped validation outputs."""
import os,sys,argparse,gzip,textwrap
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
if not __package__:__package__=Path(__file__).resolve().parent.name
import cloudpickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import expit
from sklearn.metrics import roc_curve,precision_recall_curve
from . import config,models,validation,eligibility
from .storage import check_run,read_json,digest,atomic,write_json

def characteristics(groups):
    descriptors=[('Age, median [IQR]','age_years',None),('Breslow mm, median [IQR]','breslow_mm',None),('Male','sex','Male'),('Non-Hispanic White','race_ethnicity','Non-Hispanic White'),
        ('Head/neck','site_group','Head and neck'),('Trunk','site_group','Trunk'),('Upper limb/shoulder','site_group','Upper limb and shoulder'),('Lower limb/hip','site_group','Lower limb and hip'),('Overlapping skin','site_group','Overlapping skin'),('Unspecified skin site','site_group','Unspecified skin site'),
        ('Ulceration present','ulceration','Present'),('Breslow missing','breslow_missing',True),('Ulceration missing','ulceration_missing',True),('Mitotic missing','mitotic_missing',True),('Components incomplete','component_complete',False),('T unknown/TX','t_valid',False)]
    rows=[]
    for label,column,value in descriptors:
        row={'Characteristic':label}
        for group,d in groups.items():
            if value is None:
                q=d[column].dropna().quantile([.25,.5,.75]);row[group]=f'{q.loc[.5]:.1f} [{q.loc[.25]:.1f}–{q.loc[.75]:.1f}]'
            else:
                n=int(d[column].eq(value).sum());row[group]='Suppressed' if 0<n<5 or 0<len(d)-n<5 else f'{n:,} ({n/len(d)*100:.1f}%)'
        rows.append(row)
    return pd.DataFrame(rows)

def describe(run_path):
    p,_=check_run(run_path);raw=pd.read_csv(p/'all_derived.csv.gz',low_memory=False);d=pd.read_csv(p/'cohort.csv.gz',low_memory=False)
    known=raw.loc[raw.analytic_eligible];excluded=known.loc[~known.source_row_index.isin(d.source_row_index)]
    groups={'Complete':d.loc[d.component_complete],'Incomplete':d.loc[~d.component_complete],'Retained primary':d,'Excluded primary/site':excluded,'Unknown M':raw.loc[raw.outcome_m1.isna()]}
    rows=[{'Group':name,'N':len(x),'M0':int(x.outcome_m1.eq(0).sum()),'M1':int(x.outcome_m1.eq(1).sum()),'Unknown M':int(x.outcome_m1.isna().sum())} for name,x in groups.items()]
    atomic(p/'cohort_groups.csv',lambda f:pd.DataFrame(rows).to_csv(f,index=False))
    for label,keys in [('missing',['Complete','Incomplete']),('excluded',['Retained primary','Excluded primary/site','Unknown M'])]:
        table=characteristics({k:groups[k] for k in keys})
        if label=='missing':table=table.loc[table.Characteristic.ne('T unknown/TX')]
        atomic(p/('characteristics_'+label+'.csv'),lambda f,t=table:t.to_csv(f,index=False))
    evidence=known.loc[list(eligibility.candidate_masks(known).values())[3]]
    flow=[('Refreshed export',len(raw),int(raw.outcome_m1.eq(1).sum())),('Known M and eligibility rules',len(known),int(known.outcome_m1.sum())),
        ('Recorded primary-tumor evidence; final cohort',len(d),int(d.outcome_m1.sum()))]
    fig,ax=plt.subplots(figsize=(7.5,8));ax.axis('off');folds=pd.read_csv(p/'folds.csv.gz')
    for i,(label,n,e) in enumerate(flow):
        y=.93-i*.19;ax.text(.5,y,f'{label}\n{n:,} records; {e:,} recorded M1',ha='center',va='center',fontsize=11,bbox=dict(boxstyle='round,pad=.6',facecolor='#F0F4F7',edgecolor='#8093A3'),transform=ax.transAxes)
        ax.annotate('',xy=(.5,y-.125),xytext=(.5,y-.05),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color='#536878'))
    text='\n'.join(f'Fold {k}: {len(g):,} records / {int(g.outcome_m1.sum())} M1' for k,g in folds.groupby('outer_fold'))
    ax.text(.5,.14,'Five grouped evaluation folds\n'+text,ha='center',va='center',fontsize=10,bbox=dict(boxstyle='round,pad=.5',facecolor='#F0F4F7',edgecolor='#8093A3'),transform=ax.transAxes)
    fig.tight_layout();fig.savefig(p/'S1_flow.png',dpi=600);plt.close(fig)
    write_json(p/'descriptions_complete.json',dict(status='complete',flow=flow,files={n:digest(p/n) for n in ['cohort_groups.csv','characteristics_missing.csv','characteristics_excluded.csv','S1_flow.png']}))

def predictive_figures(run_path):
    p,m=check_run(run_path)
    if digest(p/'predictions.csv.gz')!=read_json(p/'assembly.json')['predictions_sha256']:raise ValueError('Prediction hash mismatch')
    pred=pd.read_csv(p/'predictions.csv.gz',float_precision='round_trip');data=pd.read_csv(p/'cohort.csv.gz',low_memory=False);y=pred.outcome_m1.to_numpy(int)
    # Keep the main figure focused on discrimination. Calibration is reported
    # separately in Supplementary Figure S2.
    fig,axes=plt.subplots(1,2,figsize=(9,4.25))
    for name,color in zip(config.MAIN_MODELS,['#245C91','#C36A1A','#338368','#854B9B']):
        q=pred['clinical_year | '+name].to_numpy();fpr,tpr,_=roc_curve(y,q);precision,recall,_=precision_recall_curve(y,q)
        axes[0].plot(fpr,tpr,color=color,lw=1.5,label=config.DISPLAY[name]);axes[1].plot(recall,precision,color=color,lw=1.5,label=config.DISPLAY[name])
    axes[0].plot([0,1],[0,1],'--',color='grey',lw=1)
    axes[0].set(xlim=(0,1),ylim=(0,1),xlabel='False positive rate',ylabel='Sensitivity')
    axes[1].axhline(y.mean(),ls='--',color='grey',lw=1)
    axes[1].set(xlim=(0,1),ylim=(0,1),xlabel='Recall',ylabel='Precision')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,[textwrap.fill(x,30) for x in labels],loc='lower center',ncol=4,frameon=False,fontsize=9,bbox_to_anchor=(.5,-.04))
    fig.tight_layout(pad=1.5,rect=(0,.10,1,1));fig.savefig(p/'Figure1.png',dpi=600,bbox_inches='tight');plt.close(fig)
    ident='clinical_year__ebm__fold0';log=read_json(p/(ident+'.json'));modelpath=p/(ident+'.pkl.gz')
    if digest(modelpath)!=log['model_sha256']:raise ValueError('EBM model changed')
    with gzip.open(modelpath,'rb') as f:bundle=cloudpickle.load(f)
    pipeline=bundle['model'];ebm=pipeline['model'];mask=pred.outer_fold.eq(0).to_numpy();x=models.frame(data,bundle['spec'])
    actual=models.predict(bundle,data.loc[mask]);np.testing.assert_allclose(actual,pred.loc[mask,'clinical_year | ebm'],rtol=0,atol=1e-12)
    terms=ebm.eval_terms(pipeline['preprocess'].transform(x.loc[mask]));reconstructed=expit(terms.sum(axis=1)+float(ebm.intercept_[0]));np.testing.assert_allclose(reconstructed,actual,rtol=0,atol=1e-12)
    main_terms=len(bundle['spec'].columns)
    interaction_terms=len(ebm.term_features_)-main_terms
    if main_terms!=10 or len(ebm.term_features_)!=40 or interaction_terms!=30:
        raise ValueError('Expected the verified EBM contract of 10 main effects and 30 pairwise interactions')
    if not all(ebm.term_features_[i]==(i,) for i in range(main_terms)):raise ValueError('Unexpected EBM main-effect term order')
    if not all(len(term)==2 for term in ebm.term_features_[main_terms:]):raise ValueError('Unexpected EBM interaction term structure')
    titles=['Age in years','Diagnosis year','Breslow thickness in mm','Exact mitotic rate per mm²','Sex','Anatomical site','Histology','Ulceration','Breslow recording format','Mitotic-rate recording format']
    # The publication display prespecifies the eight directly interpretable
    # clinical/pathology functions. Recording-format functions remain in the
    # fitted model but are not displayed. Sparse categorical bins (<5 training
    # observations) are omitted, as is the separately documented
    # ulceration-unknown state in this selected-state display.
    displayed_main_terms=8
    omitted_states=[]
    for page in range((displayed_main_terms+3)//4):
        fig,axes=plt.subplots(2,2,figsize=(9,8))
        for i,ax in zip(range(page*4,min(page*4+4,displayed_main_terms)),axes.flat):
            scores=np.asarray(ebm.term_scores_[i]);weights=np.asarray(ebm.bin_weights_[i]);bins=ebm.bins_[i][0]
            if isinstance(bins,dict):
                grouped={}
                for label,k in bins.items():grouped.setdefault(k,[]).append(str(label))
                values=[]
                for k,v in grouped.items():
                    label=' / '.join(v)
                    reason=None
                    if weights[k]<5:reason='fewer than five fold-training observations'
                    elif i==7 and 'unknown' in label.lower():reason='selected-state display omits ulceration unknown'
                    if reason:omitted_states.append(dict(term=titles[i],state=label,reason=reason,training_weight=float(weights[k])))
                    else:values.append((k,label))
                labels=[textwrap.fill(v,30 if i==5 else 22) for k,v in values]
                ax.barh(range(len(values)),[scores[k] for k,v in values],color='#245C91');ax.set_yticks(range(len(values)),labels,fontsize=9);ax.invert_yaxis();ax.axvline(0,color='gray',lw=.7);ax.set_xlabel('Log-odds contribution')
            else:
                edges=np.r_[ebm.feature_bounds_[i,0],bins,ebm.feature_bounds_[i,1]];values=scores[1:-1].copy();values[weights[1:-1]<5]=np.nan
                ax.stairs(values,edges,baseline=None,color='#245C91',lw=1.3);ax.axhline(0,color='gray',lw=.7);ax.set_ylabel('Log-odds contribution')
                if i==1:ax.set_xticks([2010,2013,2016,2019,2022])
            ax.set_title(titles[i],fontsize=12)
        for ax in list(axes.flat)[max(0,displayed_main_terms-page*4):]:ax.axis('off')
        fig.tight_layout(pad=2.5);fig.savefig(p/f'S2{chr(65+page)}.png',dpi=600);plt.close(fig)
    write_json(p/'figures_complete.json',dict(status='complete',reconstruction_max_abs=float(np.max(abs(reconstructed-actual))),
        shape_terms=len(ebm.term_features_),shape_main_terms=main_terms,shape_interaction_terms=interaction_terms,
        displayed_main_terms=displayed_main_terms,display_scope='Eight selected clinical/pathology main-effect functions from fixed outer fold 0; recording-format functions are fitted but not displayed.',
        omitted_states=omitted_states,
        outputs={n:digest(p/n) for n in ['Figure1.png','S2A.png','S2B.png'] if (p/n).exists()}))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--descriptions-only',action='store_true');a=parser.parse_args()
    describe(a.run)
    if not a.descriptions_only:predictive_figures(a.run)
