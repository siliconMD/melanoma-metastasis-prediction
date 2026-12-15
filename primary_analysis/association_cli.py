"""Reproduce pooled descriptive Firth associations from the newly derived cohort."""
import argparse,os,sys,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
if not __package__:__package__=Path(__file__).resolve().parent.name
import pandas as pd
from . import associations
from .data_contract import mitotic_groups
from .storage import PACKAGE,check_run,new_run,atomic,write_json,digest

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',required=True);p.add_argument('--rscript',default='Rscript');p.add_argument('--r-library',required=True);a=p.parse_args()
    src,_=check_run(a.run);d=pd.read_csv(src/'cohort.csv.gz',low_memory=False)
    documented=d.loc[d.component_complete & d.t_stage.isin(['T1','T2','T3','T4']) & d.sex.isin(['Female','Male'])].copy().reset_index(drop=True)
    documented['mitotic_group']=mitotic_groups(documented);quantitative=documented.loc[~documented.mitotic_qualitative_code].copy().reset_index(drop=True)
    quantitative['mitotic_group']=quantitative.mitotic_group.cat.remove_unused_categories()
    if (len(documented),int(documented.outcome_m1.sum()),len(quantitative),int(quantitative.outcome_m1.sum()))!=(49403,422,44018,405):raise ValueError('Association population mismatch')
    out=new_run(a.output,src/'cohort.csv.gz');jobs=[]
    for population,frame in [('Documented components',documented),('Quantitative-group sensitivity',quantitative)]:
        for name,design in associations.designs(frame).items():
            ident=('main' if population=='Documented components' else 'quantitative')+'_'+name.lower().replace(' ','_')
            design=design.assign(outcome_m1=frame.outcome_m1.astype(int));atomic(out/(ident+'.csv'),lambda f,df=design:df.to_csv(f,index=False));jobs.append(dict(id=ident,population=population,model=name))
    atomic(out/'jobs.csv',lambda f:pd.DataFrame(jobs).to_csv(f,index=False))
    env=dict(os.environ,R_LIBS=str(Path(a.r_library).absolute()))
    with (out/'fit.log').open('x') as log:subprocess.run([a.rscript,str(PACKAGE/'firth.R'),str(out),str(out),str(out)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    results=pd.read_csv(out/'V2_firth_associations_coefficients.csv');figures=associations.forests(results,out)
    write_json(out/'completion.json',dict(status='associations_complete',n_documented=len(documented),n_quantitative=len(quantitative),
        source_cohort_sha256=digest(src/'cohort.csv.gz'),files={x.name:digest(x) for x in out.iterdir() if x.is_file()},figures=[x.name for x in figures]))

if __name__=='__main__':main()
