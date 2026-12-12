"""Independent check of a benchmark/diag_riverraid.py run (PROTOCOL_v3 amendment 17). Imports nothing from the
diagnostic. For every game in results.json it replays the recorded actions in a bare ale-py emulator and recounts
score, length, lives lost and scoring events; for the part-A games (no-random screen reader) the actions come from
the run itself, for the others from the replayed play run. Recomputes each row's mean and std.
.venv/bin/python benchmark/verify_diag_riverraid.py benchmark/runs/diag_riverraid_v1"""
import hashlib,json,sys
from pathlib import Path
import numpy as np,ale_py,ale_py.roms
ROOT=Path(__file__).resolve().parents[1]
def recount(seed,actions,skip):
    ale=ale_py.ALEInterface();ale.setInt('random_seed',int(seed));ale.setFloat('repeat_action_probability',0.0);ale.setInt('frame_skip',1);ale.loadROM(ale_py.roms.get_rom_path('riverraid'));codes=ale.getMinimalActionSet()
    for _ in range(seed%30):ale.act(codes[0])
    start=ale.lives();total=0.0;n=0;events={}
    for a in actions:
        if ale.game_over():break
        for _ in range(skip):
            r=ale.act(codes[a])
            if r:total+=r;events[str(int(r))]=events.get(str(int(r)),0)+1
            if ale.game_over():break
        n+=1
    return total,n,bool(ale.game_over()),start-ale.lives(),events
def main():
    run=Path(sys.argv[1]);run=run if run.is_absolute() else ROOT/run;res=json.loads((run/'results.json').read_text());proto=json.loads((run/'protocol.json').read_text())
    played=json.loads((ROOT/proto['replayed_run']/'results.json').read_text())['rows'];bad=[];n=0;again={}
    same_input=hashlib.sha256((ROOT/proto['replayed_run']/'results.json').read_bytes()).hexdigest()==proto['replayed_results_sha256']
    for kind,rows in res['rows'].items():
        again[kind]=[]
        for i,g in enumerate(rows):
            actions=g['actions'] if 'actions' in g else played[kind][i]['actions']
            if 'actions' not in g:assert played[kind][i]['seed']==g['seed']
            t,k,over,lost,events=recount(g['seed'],actions,proto['frames_per_decision']);n+=1;again[kind].append(t)
            # a lost life is only listed by the diagnostic when a whole jet was seen before it, so its list can be shorter, never longer
            if not (t==g['score'] and k==g['decisions'] and over==g['ended'] and events==g['events'] and len(g['lives_lost'])<=lost):bad.append((kind,g['seed'],t,g['score'],lost,len(g['lives_lost'])))
    summary={k:(float(np.mean(v)),float(np.std(v))) for k,v in again.items()};match=all(abs(summary[k][0]-res['summary'][k]['mean'])<1e-9 and abs(summary[k][1]-res['summary'][k]['std'])<1e-9 for k in summary)
    rep=dict(run=str(run.relative_to(ROOT)),games=n,mismatches=bad,replayed_results_unchanged=same_input,source_changes=[p for p,h in proto['sources'].items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h],summary_from_replay={k:dict(mean=m,std=s) for k,(m,s) in summary.items()},summary_matches=match,verified=not bad and match and same_input)
    (run/'verification.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=1));print('VERIFIED' if rep['verified'] else 'FAILED')
if __name__=='__main__':main()
