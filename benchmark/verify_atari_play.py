"""Replay every recorded game of an atari_play.py run in a bare ale-py emulator (no project game code) and
check the score and length. .venv/bin/python benchmark/verify_atari_play.py benchmark/runs/s3_atari_pong_play_v1"""
import hashlib,json,sys
from pathlib import Path
import ale_py,ale_py.roms
ROOT=Path(__file__).resolve().parents[1]
def replay(seed,actions,skip=4,rom='pong'):
    ale=ale_py.ALEInterface();ale.setInt('random_seed',int(seed));ale.setFloat('repeat_action_probability',0.0);ale.setInt('frame_skip',1);ale.loadROM(ale_py.roms.get_rom_path(rom));codes=ale.getMinimalActionSet()
    for _ in range(seed%30):ale.act(codes[0])
    total=0.0;n=0
    for a in actions:
        if ale.game_over():break
        for _ in range(skip):
            total+=ale.act(codes[a])
            if ale.game_over():break
        n+=1
    return total,n,bool(ale.game_over())
def main():
    run=Path(sys.argv[1]);run=run if run.is_absolute() else ROOT/run;res=json.loads((run/'results.json').read_text());proto=json.loads((run/'protocol.json').read_text());bad=[];n=0
    for kind,rows in res['rows'].items():
        for r in rows:
            t,k,over=replay(r['seed'],r['actions'],rom=proto['game'].replace('atari_',''));n+=1
            if not (t==r['score'] and k==r['decisions'] and over==r['ended']):bad.append((kind,r['seed'],t,r['score']))
    rep=dict(run=str(run.relative_to(ROOT)),games=n,mismatches=bad,source_changes=[p for p,h in proto['sources'].items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h],summary=res['summary'],verified=not bad);(run/'verification.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=1));print('VERIFIED' if not bad else 'FAILED')
if __name__=='__main__':main()
