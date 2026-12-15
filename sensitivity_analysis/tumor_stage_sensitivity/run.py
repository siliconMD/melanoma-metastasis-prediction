import argparse,importlib,os,sys
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled');sys.path.insert(0,str(Path(__file__).resolve().parent.parent));PACKAGE=Path(__file__).resolve().parent.name
def main():
 parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
 q=sub.add_parser('prepare');q.add_argument('--main-run',required=True);q.add_argument('--output',required=True);q.add_argument('--checkpoint',required=True);q.add_argument('--canonical-folds',required=True)
 q=sub.add_parser('fit');q.add_argument('--run',required=True);q.add_argument('--workers',type=int,default=8)
 q=sub.add_parser('worker');q.add_argument('--run',required=True);q.add_argument('--job',required=True)
 for name in ('assemble','verify','report'):q=sub.add_parser(name);q.add_argument('--run',required=True)
 a=parser.parse_args()
 if a.command=='prepare':return importlib.import_module(PACKAGE+'.pipeline').prepare(a.main_run,a.output,a.checkpoint,a.canonical_folds)
 if a.command=='fit':return importlib.import_module(PACKAGE+'.scheduler').run(a.run,a.workers)
 if a.command=='worker':return importlib.import_module(PACKAGE+'.pipeline').worker(a.run,a.job)
 if a.command=='assemble':return importlib.import_module(PACKAGE+'.pipeline').assemble(a.run)
 if a.command=='verify':return importlib.import_module(PACKAGE+'.verify').verify(a.run)
 if a.command=='report':return importlib.import_module(PACKAGE+'.reporting').report(a.run)
if __name__=='__main__':main()
