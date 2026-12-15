import hashlib,json,os,tempfile
from pathlib import Path

PACKAGE=Path(__file__).resolve().parent
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent);os.close(fd)
    try:
        Path(tmp).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n');os.replace(tmp,path)
    finally:
        if Path(tmp).exists():Path(tmp).unlink()
def read_json(path):return json.loads(Path(path).read_text())
def source_hashes():return {p.name:digest(p) for p in PACKAGE.glob('*') if p.suffix in ('.py','.md')}
def check(run):
    p=Path(run).resolve();m=read_json(p/'manifest.json')
    for name,value in m['source_hashes'].items():
        if digest(PACKAGE/name)!=value:raise RuntimeError('Package source changed after initialization: '+name)
    for name in ('cohort.csv.gz','folds.csv.gz'):
        if digest(p/name)!=m[name.replace('.','_')+'_sha256']:raise RuntimeError(name+' changed')
    return p,m

