"""Replay every recorded game of an riverraid_play.py run in a bare ale-py emulator (no project game code) at the
run's frames per decision and check score and length; recompute the summary from the replayed scores.
.venv/bin/python benchmark/verify_riverraid_play.py benchmark/runs/s3_atari_riverraid_play_v1"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'benchmark'))
from verify_atari_play import replay
def main():
    run=Path(sys.argv[1]);run=run if run.is_absolute() else ROOT/run;res=json.loads((run/'results.json').read_text());proto=json.loads((run/'protocol.json').read_text());bad=[];n=0;again={}
    for kind,rows in res['rows'].items():
        again[kind]=[]
        for r in rows:
            t,k,over=replay(r['seed'],r['actions'],skip=proto['frames_per_decision'],rom='riverraid');n+=1;again[kind].append(t)
            if not (t==r['score'] and k==r['decisions'] and over==r['ended']):bad.append((kind,r['seed'],t,r['score']))
    summary={k:dict(mean=float(np.mean(v)),std=float(np.std(v)),games=len(v)) for k,v in again.items()}
    rep=dict(run=str(run.relative_to(ROOT)),games=n,mismatches=bad,source_changes=[p for p,h in proto['sources'].items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h],summary_from_replay=summary,summary_matches=summary==res['summary'],verified=not bad and summary==res['summary']);(run/'verification.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=1));print('VERIFIED' if rep['verified'] else 'FAILED')
if __name__=='__main__':main()
