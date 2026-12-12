"""Independent check of a diag_breakout_lives.py run: replays every game again in a bare ale-py emulator with
its own pixel reads (no import from the diagnostic) and compares, per game, the score, the number of lost
lives, the decision of each loss, the paddle-to-ball gap at the last frame the ball was seen, and the label.
.venv/bin/python benchmark/verify_diag_breakout_lives.py benchmark/runs/diag_breakout_lives_v1"""
import hashlib,json,sys
from pathlib import Path
import numpy as np,ale_py,ale_py.roms
ROOT=Path(__file__).resolve().parents[1]
def longest_run(cols):
    best=cur=[cols[0]]
    for c in cols[1:]:
        cur=cur+[c] if c==cur[-1]+1 else [c]
        if len(cur)>len(best):best=cur
    return best
def replay(seed,actions,th):
    ale=ale_py.ALEInterface();ale.setInt('random_seed',int(seed));ale.setFloat('repeat_action_probability',0.0);ale.setInt('frame_skip',1);ale.loadROM(ale_py.roms.get_rom_path('breakout'));codes=ale.getMinimalActionSet()
    for _ in range(seed%30):ale.act(codes[0])
    total=0.0;lives=ale.lives();losses=[];first=None;last=None;rising=False;prev_y=None;returns=0
    for d,a in enumerate(actions):
        if ale.game_over():break
        for _ in range(th['frames_per_decision']):
            total+=ale.act(codes[a]);f=ale.getScreenRGB();m=(f[:,:,0]==200)&(f[:,:,1]==72)&(f[:,:,2]==72)
            by,bx=np.nonzero(m[93:188,8:152]);pc=sorted(set(np.nonzero(m[189:193,8:152])[1].tolist()))
            if 0<len(bx)<=16:
                y=by.mean()+93
                if prev_y is not None and prev_y>170 and y<prev_y and not rising:returns+=1
                if prev_y is not None and y!=prev_y:rising=y<prev_y
                prev_y=y
                if first is None:first=d
                if pc:run=longest_run(pc);last=(abs(bx.mean()+8-((run[0]+run[-1])/2+8)),len(run))
                else:last=None
            else:prev_y=None;rising=False
            if ale.lives()<lives:
                lives=ale.lives();gap=None if last is None else max(0.0,last[0]-last[1]/2)
                label='ball_not_seen' if gap is None else ('at_the_serve' if returns==0 and first is not None and d-first<=th['early_decisions'] else ('near_miss' if gap<=th['near_px'] else 'far_miss'))
                losses.append(dict(decision=d,gap=gap,label=label));first=None;last=None;returns=0;prev_y=None;rising=False
            if ale.game_over():break
    return total,losses
def main():
    run=Path(sys.argv[1]);run=run if run.is_absolute() else ROOT/run;res=json.loads((run/'results.json').read_text());proto=json.loads((run/'protocol.json').read_text());th=proto['thresholds'];bad=[];n=0;lost=0
    for spec,grp in res['groups'].items():
        src,row=spec.split(':');rows={r['seed']:r for r in json.loads((ROOT/src/'results.json').read_text())['rows'][row]};counts={}
        for g in grp['games']:
            total,losses=replay(g['seed'],rows[g['seed']]['actions'],th);n+=1;lost+=len(losses)
            if total!=g['score'] or total!=rows[g['seed']]['score'] or len(losses)!=g['lives_lost']:bad.append((spec,g['seed'],'score or lives',total,len(losses)));continue
            for a,b in zip(losses,g['lives']):
                counts[a['label']]=counts.get(a['label'],0)+1
                if a['decision']!=b['decision'] or a['label']!=b['label'] or (a['gap'] is None)!=(b['miss_gap_px'] is None) or (a['gap'] is not None and abs(a['gap']-b['miss_gap_px'])>0.01):bad.append((spec,g['seed'],b['life_lost'],a,b['decision'],b['miss_gap_px'],b['label']))
        if {k:v for k,v in grp['summary']['labels'].items() if v}!=counts:bad.append((spec,'label counts',counts,grp['summary']['labels']))
    changed=[p for p,h in proto['sources'].items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]+[s for s,h in proto['inputs_sha256'].items() if hashlib.sha256((ROOT/s.split(':')[0]/'results.json').read_bytes()).hexdigest()!=h]
    rep=dict(run=str(run.relative_to(ROOT)),games=n,lives_lost=lost,mismatches=bad,source_changes=changed,verified=not bad and not changed);(run/'verification.json').write_text(json.dumps(rep,indent=2,default=str));print(json.dumps(rep,indent=1,default=str));print('VERIFIED' if rep['verified'] else 'FAILED')
if __name__=='__main__':main()
