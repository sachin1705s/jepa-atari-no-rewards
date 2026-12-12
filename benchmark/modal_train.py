"""Run benchmark/train_jepa_v2.py on a Modal GPU (protocol v2 stage 1, Mario multi-level runs).
The container gets this repo's source (no runs, weights or recordings), the same pinned libraries as the
laptop venv, and writes the run directory to the `aqmario-runs` volume under /vol/s1/<name>.
  python3 -m modal run benchmark/modal_train.py --name s1_mario_r140_v1 --args "--game mario --frame-size 140 --diff ..."
  python3 -m modal volume get aqmario-runs s1/s1_mario_r140_v1 benchmark/runs/s1_mario_r140_v1
Nothing here changes the deployed LLM app (benchmark/modal_llm.py).
"""
import modal

ROOT='/root/aq-mario'
PY=modal.FilePatternMatcher('**/*.py')
image=(modal.Image.debian_slim(python_version='3.11').apt_install('build-essential','git')
       .pip_install('torch==2.14.0','timm==1.0.29','numpy==1.26.4','opencv-python-headless','gym==0.25.2','gym-super-mario-bros==7.4.0','nes-py','ale-py==0.12.1')
       .add_local_dir('aqmario',f'{ROOT}/aqmario',ignore=~PY)
       .add_local_dir('benchmark',f'{ROOT}/benchmark',ignore=~modal.FilePatternMatcher('*.py','*.md'))
       .add_local_dir('blog_experiments',f'{ROOT}/blog_experiments',ignore=~PY)
       .add_local_dir('tmp/deadline-minatar',f'{ROOT}/tmp/deadline-minatar',ignore=['**/__pycache__/**','**/.git/**']))
runs=modal.Volume.from_name('aqmario-runs',create_if_missing=True)
app=modal.App('aqmario-stage1-train',image=image)

@app.function(gpu='L40S',timeout=6*3600,memory=65536,cpu=8,volumes={'/vol':runs})
def train(name:str,args:list[str]):
    import os,subprocess,sys,time
    out=f'/vol/s1/{name}';t0=time.time()
    cmd=[sys.executable,f'{ROOT}/benchmark/train_jepa_v2.py','--out',out,'--threads','8',*args]
    print(' '.join(cmd),flush=True)
    r=subprocess.run(cmd,cwd=ROOT,env={**os.environ,'PYTHONPATH':ROOT,'PYTHONUNBUFFERED':'1'})
    runs.commit();print('exit',r.returncode,'minutes',round((time.time()-t0)/60,1),flush=True);return r.returncode

@app.local_entrypoint()
def spawn_main(name:str,args:str):
    """Amendment 9: start the run and return at once (modal run --detach keeps the spawned call alive after the
    client exits, so a client disconnect or stop can no longer cancel training). Poll the volume for results.json."""
    call=train.spawn(name,args.split());print('spawned',name,'call',call.object_id,flush=True)

@app.local_entrypoint()
def main(name:str,args:str):
    print('exit code',train.remote(name,args.split()))

@app.function(gpu='L40S',timeout=2*3600,memory=32768,cpu=8,volumes={'/vol':runs})
def script(name:str,args:list[str]):
    """Run any benchmark script (e.g. train_progress_head.py) in the container, with /vol mounted, so
    large stage-1 runs never need to leave the volume. Paths in args may be absolute /vol/... paths."""
    import os,subprocess,sys
    cmd=[sys.executable,f'{ROOT}/benchmark/{name}',*args];print(' '.join(cmd),flush=True)
    r=subprocess.run(cmd,cwd=ROOT,env={**os.environ,'PYTHONPATH':ROOT,'PYTHONUNBUFFERED':'1'});runs.commit();return r.returncode

@app.local_entrypoint()
def run_script(name:str,args:str):
    print('exit code',script.remote(name,args.split()))
