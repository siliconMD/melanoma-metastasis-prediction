"""Restartable sequence for the main and matched missingness reproduction phases."""
import os,sys,argparse
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
if not __package__:__package__=Path(__file__).resolve().parent.name
from . import pipeline,reporting,scheduler,supplement,verify,displays,diagnostics
from .storage import check_run,write_json

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--workers',type=int,default=8);a=parser.parse_args()
    p,_=check_run(a.run)
    try:
        scheduler.run(p,a.workers,4)
        pipeline.assemble(p)
        reporting.report(p)
        verify.verify(p)
        displays.describe(p)
        displays.predictive_figures(p)
        diagnostic=p.with_name(p.name+'_diagnostics')
        if not diagnostic.exists():diagnostics.report(p,diagnostic)
        diagnostics.validate(p,diagnostic)
        missing=p.with_name(p.name+'_missingness')
        if not missing.exists():supplement.initialize(p,missing)
        scheduler.run(missing,a.workers,4)
        supplement.assemble_report(missing)
        write_json(p/'technical_phase_status.json',dict(status='main_missingness_and_diagnostics_reproduced',
            remaining=['Aligned race/site/year sensitivity runs','Broad all-predictor Firth workflow','Final privacy/license and source-package verification'],
            publication_ready=False))
    except BaseException as exc:
        write_json(p/'technical_phase_status.json',dict(status='incomplete',error=str(exc),publication_ready=False));raise

if __name__=='__main__':main()
