"""Portable CLI. Run with the documented pinned runtime from any directory."""
import os,sys,argparse
from pathlib import Path
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='1'
os.environ.update(DO_NOT_TRACK='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_OFFLINE='1',WANDB_MODE='disabled')
# Permit direct execution without installation; no parent analysis modules imported.
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
PACKAGE=Path(__file__).resolve().parent.name

def main():
    import importlib
    parser=argparse.ArgumentParser(description='Five-fold grouped manuscript reproduction')
    sub=parser.add_subparsers(dest='command',required=True)
    init=sub.add_parser('prepare');init.add_argument('--raw',required=True);init.add_argument('--output',required=True);init.add_argument('--checkpoint',required=True)
    init.add_argument('--primary-run',required=True,help='Verified September 18 primary run directory')
    init.add_argument('--analysis',required=True,choices=('race','known-race','c449','no-year'))
    init.add_argument('--core-python',default=sys.executable);init.add_argument('--catboost-python',required=True);init.add_argument('--tabicl-python',required=True)
    fit=sub.add_parser('fit');fit.add_argument('--run',required=True);fit.add_argument('--workers',type=int,default=8);fit.add_argument('--heavy-workers',type=int,default=2)
    worker=sub.add_parser('worker');worker.add_argument('--run',required=True);worker.add_argument('--job',required=True)
    for name in ['assemble','report']:
        p=sub.add_parser(name);p.add_argument('--run',required=True)
    args=parser.parse_args()
    if args.command=='fit':return importlib.import_module(PACKAGE+'.scheduler').run(args.run,args.workers,args.heavy_workers)
    if args.command=='report':return importlib.import_module(PACKAGE+'.reporting').report(args.run)
    pipeline=importlib.import_module(PACKAGE+'.pipeline')
    if args.command=='prepare':return pipeline.initialize(args.raw,args.output,args.checkpoint,dict(core=str(Path(args.core_python).absolute()),catboost=str(Path(args.catboost_python).absolute()),tabicl=str(Path(args.tabicl_python).absolute())),args.primary_run,args.analysis)
    if args.command=='worker':return pipeline.worker(args.run,args.job)
    if args.command=='assemble':return pipeline.assemble(args.run)

if __name__=='__main__':main()
