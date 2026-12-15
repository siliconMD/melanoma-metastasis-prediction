import subprocess,sys,time
from pathlib import Path
from tstage_engine.io import read_json

def run(path,workers=8):
 p=Path(path).resolve();m=read_json(p/'manifest.json');workers=max(2,min(8,int(workers)));pending=[j for j in m['jobs'] if not (p/(j['id']+'.json')).exists()];active=[]
 while pending or active:
  while pending and len(active)<workers:
   job=pending.pop(0);log=(p/(job['id']+'.log')).open('a')
   role='catboost' if job['family']=='catboost' else ('tabicl' if job['family']=='tabicl' else 'core')
   executable=m['runtimes'][role];cmd=[executable,'-m',Path(__file__).resolve().parent.name+'.run','worker','--run',str(p),'--job',job['id']]
   active.append((job,subprocess.Popen(cmd,cwd=Path(__file__).resolve().parent.parent,stdout=log,stderr=subprocess.STDOUT),log))
  for item in list(active):
   job,proc,log=item
   if proc.poll() is not None:
    log.close();active.remove(item)
    if proc.returncode:raise RuntimeError('Worker failed; inspect '+str(p/(job['id']+'.log')))
  if pending or active:time.sleep(2)
