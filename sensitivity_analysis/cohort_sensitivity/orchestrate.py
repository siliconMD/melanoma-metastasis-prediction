"""One restartable controller for all four aligned sensitivity runs."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
os.environ.update(DO_NOT_TRACK='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_OFFLINE='1',WANDB_MODE='disabled')
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
PACKAGE=Path(__file__).resolve().parent.name

RUN_NAMES={
    'race':'sensitivity_race',
    'known-race':'sensitivity_known_race',
    'c449':'sensitivity_c449',
    'no-year':'sensitivity_no_year',
}


def save_status(path,value):
    root = Path(path)
    previous_status = root / f'V{3}_aligned_sensitivities_20260918_status.json'
    target = previous_status if previous_status.is_file() else root / 'aligned_sensitivities_status.json'
    temporary=target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    os.replace(temporary,target)


def main():
    import importlib
    parser=argparse.ArgumentParser(description='Prepare and run all aligned September 18 sensitivities')
    parser.add_argument('--raw',required=True)
    parser.add_argument('--output-root',required=True)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--primary-run',required=True)
    parser.add_argument('--core-python',default=sys.executable)
    parser.add_argument('--catboost-python',required=True)
    parser.add_argument('--tabicl-python',required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--heavy-workers',type=int,default=2)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if args.workers<2 or args.heavy_workers<1 or args.heavy_workers>args.workers:
        parser.error('workers must be at least 2 and heavy-workers must be between 1 and workers')
    output_root=Path(args.output_root).expanduser().resolve()
    if not output_root.is_dir():
        raise ValueError('Output root must already exist')
    pipeline=importlib.import_module(PACKAGE+'.pipeline')
    scheduler=importlib.import_module(PACKAGE+'.scheduler')
    reporting=importlib.import_module(PACKAGE+'.reporting')
    verifier=importlib.import_module(PACKAGE+'.verify')
    storage=importlib.import_module(PACKAGE+'.storage')
    runtimes=dict(
        core=str(Path(args.core_python).absolute()),
        catboost=str(Path(args.catboost_python).absolute()),
        tabicl=str(Path(args.tabicl_python).absolute()),
    )
    runs={analysis:output_root/name for analysis,name in RUN_NAMES.items()}
    state=dict(status='preparing',started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),workers=args.workers,heavy_workers=args.heavy_workers,runs={k:str(v) for k,v in runs.items()})
    save_status(output_root,state)
    for analysis,run in runs.items():
        if run.exists():
            _,manifest=storage.check_run(run)
            if manifest.get('analysis')!=analysis:
                raise ValueError(f'Existing run has wrong analysis: {run}')
            print('Reusing initialized run',analysis,run,flush=True)
        else:
            pipeline.initialize(args.raw,run,args.checkpoint,runtimes,args.primary_run,analysis)
    if args.prepare_only:
        state.update(status='prepared',finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        save_status(output_root,state)
        return
    try:
        for analysis,run in runs.items():
            state.update(status='fitting',current_analysis=analysis)
            save_status(output_root,state)
            scheduler.run(run,args.workers,args.heavy_workers)
            pipeline.assemble(run)
            reporting.report(run)
            verifier.verify(run)
            state.setdefault('completed',[]).append(analysis)
            save_status(output_root,state)
        state.update(status='complete',current_analysis=None,finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        save_status(output_root,state)
    except BaseException as exc:
        state.update(status='failed_or_interrupted',error=str(exc),failed=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        save_status(output_root,state)
        raise


if __name__=='__main__':
    main()
