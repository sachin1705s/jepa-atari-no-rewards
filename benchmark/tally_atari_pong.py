"""Count points won and lost, games won and paddle returns for every recorded game of an atari_play.py Pong run,
by replaying the recorded actions through the project's game adapter and reading the ball from the screen.
One script, no independent check: won - lost must equal the recorded (replay-verified) score, which is asserted;
the return count (ball moving right near the green paddle, then moving left) has no second implementation.
Writes tally.json in the run directory. .venv/bin/python benchmark/tally_atari_pong.py benchmark/runs/s3_atari_pong_play_v5
"""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'benchmark'),str(ROOT/'blog_experiments')]
from benchmark import games as G
from benchmark.atari_players import _where

def ballx(f):
    y,x=_where(f,(236,236,236),34,194);return x.mean() if 0<len(x)<=16 else None

def tally(game,row):
    game.reset(row['seed']);hits=0;last=None;dirn=0;w=l=0
    for a in row['actions']:
        t=game.total;game.step(a);x=ballx(game.screen());d=game.total-t;w+=d>0;l+=d<0
        if x is None:last=None;dirn=0;continue
        if last is not None and x!=last:
            dd=1 if x>last else -1
            if dirn==1 and dd==-1 and last>110:hits+=1
            dirn=dd
        last=x
    assert w-l==row['score'],(row['seed'],w,l,row['score'])
    return dict(seed=row['seed'],won=int(w),lost=int(l),returns=hits,decisions=row['decisions'],game_won=bool(w>=21),ended=row['ended'])

def main():
    run=Path(sys.argv[1]);run=run if run.is_absolute() else ROOT/run;rows=json.loads((run/'results.json').read_text())['rows'];game=G.make('atari_pong');out={}
    for kind,rs in rows.items():
        per=[tally(game,r) for r in rs];out[kind]=dict(points_won=sum(p['won'] for p in per),points_lost=sum(p['lost'] for p in per),returns=sum(p['returns'] for p in per),games_won=sum(p['game_won'] for p in per),games=len(per),per_game=per)
        print(kind,{k:v for k,v in out[kind].items() if k!='per_game'})
    (run/'tally.json').write_text(json.dumps(dict(note='single replay count, not independently verified; won - lost equals the verified score',players=out),indent=1))
if __name__=='__main__':main()
