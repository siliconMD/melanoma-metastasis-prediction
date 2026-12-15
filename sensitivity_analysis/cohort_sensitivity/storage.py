"""Private run directories, atomic checkpoints and input fingerprints."""
import hashlib,json,os,tempfile
from pathlib import Path

PACKAGE=Path(__file__).resolve().parent

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def atomic(path,writer):
    path=Path(path)
    if path.is_symlink():raise ValueError('Refusing symlink output')
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:writer(f);f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

def write_json(path,value):
    atomic(path,lambda f:f.write((json.dumps(value,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n').encode()))

def read_json(path):return json.loads(Path(path).read_text())

def new_run(path,raw):
    p=Path(path).expanduser().resolve();raw=Path(raw).resolve()
    if p==raw.parent or raw.parent in p.parents or p==PACKAGE or p in PACKAGE.parents or PACKAGE in p.parents or p in raw.parents:
        raise ValueError('Output must be a new private directory outside source and raw directories')
    p.mkdir(mode=0o700,parents=True,exist_ok=False)
    write_json(p/'PRIVATE_RUN.json',{'contains_patient_level_data':True,'do_not_publish':True})
    return p

def check_run(path):
    p=Path(path).resolve()
    if not (p/'PRIVATE_RUN.json').is_file():raise ValueError('Not a release-created private run directory')
    manifest=read_json(p/'manifest.json')
    for name,expected in manifest['source_hashes'].items():
        if digest(PACKAGE/name)!=expected:raise RuntimeError('Source changed since run initialization: '+name)
    if digest(p/'cohort.csv.gz')!=manifest['cohort_sha256']:raise RuntimeError('Prepared data changed')
    if digest(p/'folds.csv.gz')!=manifest['folds_sha256']:raise RuntimeError('Fold metadata changed')
    reference=manifest.get('reference_predictions_sha256')
    if reference is not None and digest(p/'reference_primary_predictions.csv.gz')!=reference:raise RuntimeError('Primary reference predictions changed')
    return p,manifest
