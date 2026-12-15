"""One restartable process scheduler with bounded threading and atomic status."""
import os,signal,subprocess,sys,time
from pathlib import Path
import psutil
from .storage import check_run,read_json,write_json,digest,PACKAGE

def terminate(process):
    if process.poll() is not None:return
    try:
        if os.name=='posix':os.killpg(process.pid,signal.SIGTERM)
        else:process.terminate()
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        if os.name=='posix':os.killpg(process.pid,signal.SIGKILL)
        else:process.kill()
        process.wait(timeout=15)
    except ProcessLookupError:pass

def run(run_path,workers=8,heavy_workers=4):
    if workers<2 or heavy_workers<1 or heavy_workers>workers:raise ValueError('Require at least two workers and a valid heavy-worker cap')
    p,manifest=check_run(run_path);pending=[]
    for job in manifest['jobs']:
        done=p/(job['id']+'.json')
        if done.exists():
            rec=read_json(done)
            if rec['status']!='complete' or digest(p/(job['id']+'.npz'))!=rec['prediction_sha256'] or digest(p/(job['id']+'.pkl.gz'))!=rec['model_sha256']:
                raise RuntimeError('Completed checkpoint failed integrity: '+job['id'])
        else:pending.append(job)
    # Start expensive families alongside ordinary fits, without running unlimited contexts.
    priority={name:index for index,name in enumerate(
        ('tabicl','mlp','catboost','random_forest','ebm','spline_lr','lr'))}
    unknown={j['family'] for j in pending}-set(priority)
    if unknown:raise ValueError('Scheduler has no priority for model families: '+', '.join(sorted(unknown)))
    pending.sort(key=lambda j:(j['fold'],priority[j['family']],j['set_id']))
    active={};cap=workers;heavy_cap=min(2,heavy_workers);completed=len(manifest['jobs'])-len(pending);headroom_since=None;last_status=0
    def handle_signal(signum,frame):raise KeyboardInterrupt('Scheduler interrupted')
    old={s:signal.signal(s,handle_signal) for s in (signal.SIGINT,signal.SIGTERM)}
    try:
        while pending or active:
            available=psutil.virtual_memory().available/1024**3
            if available<10:
                headroom_since=None
                if cap>2:
                    cap-=1;print('Resource pressure: concurrency cap reduced to',cap,flush=True)
                elif available<5:raise MemoryError('Even a two-worker cap has insufficient memory; paused')
                heavy_cap=min(heavy_cap,cap)
            elif available>20:
                if headroom_since is None:headroom_since=time.monotonic()
                elif time.monotonic()-headroom_since>180:
                    headroom_since=time.monotonic()
                    if cap<workers:
                        cap+=1;print('Sustained headroom: concurrency restored to',cap,flush=True)
                    elif heavy_cap<min(heavy_workers,cap):
                        heavy_cap+=1;print('Sustained headroom: heavy-worker cap increased to',heavy_cap,flush=True)
            else:headroom_since=None
            for ident,(job,proc,handle,started) in list(active.items()):
                code=proc.poll()
                if code is not None:
                    handle.close();del active[ident]
                    if code!=0:raise RuntimeError(f'Code/runtime failure in {ident}, exit {code}; see its log. No sequential fallback.')
                    done=read_json(p/(ident+'.json'))
                    if done['status']!='complete':raise RuntimeError('Worker exited without valid completion')
                    completed+=1;print(f'Completed {completed}/{len(manifest["jobs"])}: {ident}',flush=True)
                    continue
                try:
                    parent=psutil.Process(proc.pid);rss=sum(x.memory_info().rss for x in [parent]+parent.children(recursive=True) if x.is_running())/1024**3
                except psutil.Error:rss=0
                if rss>16 or time.monotonic()-started>24*3600:
                    terminate(proc);handle.close();del active[ident];pending.insert(0,job)
                    if cap<=2:raise MemoryError('Resource guard reached at minimum concurrency; paused with checkpoints')
                    cap-=1;print('Resource guard: retrying interrupted job with cap',cap,flush=True)
            for job in list(pending):
                if len(active)>=cap or available<12:break
                if job['family']=='tabicl' and sum(j['family']=='tabicl' for j,_,_,_ in active.values())>=heavy_cap:continue
                runtime=manifest['runtimes'].get(job['family'],manifest['runtimes']['core'])
                env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',DO_NOT_TRACK='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_OFFLINE='1',WANDB_MODE='disabled')
                for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:env[key]='1'
                handle=(p/(job['id']+'.log')).open('a')
                entry=job.get('worker_script','run.py')
                if entry not in ('run.py','supplement.py'):raise ValueError('Unsupported worker entry point')
                proc=subprocess.Popen([runtime,'-B',str(PACKAGE/entry),'worker','--run',str(p),'--job',job['id']],env=env,cwd=p,stdout=handle,stderr=subprocess.STDOUT,start_new_session=(os.name=='posix'))
                active[job['id']]=(job,proc,handle,time.monotonic());pending.remove(job)
            if time.monotonic()-last_status>15:
                write_json(p/'scheduler_status.json',dict(status='running',completed=completed,total=len(manifest['jobs']),active=list(active),pending=len(pending),concurrency_cap=cap,heavy_cap=heavy_cap,available_gib=available,cpu_percent=psutil.cpu_percent()))
                last_status=time.monotonic()
            if not active and pending and available<12:raise MemoryError('Insufficient memory to launch safely; paused, no sequential fallback')
            time.sleep(2)
        write_json(p/'scheduler_status.json',dict(status='fits_complete',completed=completed,total=len(manifest['jobs'])))
    except BaseException as exc:
        write_json(p/'scheduler_status.json',dict(status='paused_resource' if isinstance(exc,MemoryError) else 'failed_or_interrupted',error=str(exc),completed=completed,pending=len(pending),active=list(active)))
        raise
    finally:
        for _,proc,handle,_ in active.values():terminate(proc);handle.close()
        for sig,handler in old.items():signal.signal(sig,handler)
