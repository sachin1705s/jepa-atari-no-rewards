"""PROTOCOL_v3 amendment 19 (benchmark/PROTOCOL_v3_amendment19_riverraid_fixes.md): the River Raid screen-reading
player with a correct fuel gauge. benchmark/atari_players.py `riverraid_scripted` (version 1) is unchanged: every
existing recording and yardstick row was made with it.

Version 1 reads its fuel level from jet-yellow pixels in rows 163-175, which are the score digits, so the level
follows the score and never falls under about 0.69. Version 2 here is the same rule with one line changed: the level
is read from the gauge needle (colour 252,252,84, rows 176-189; x 69.5 at E, 99.5 at F). `river_depots=True` adds a
second change: a depot counts only inside the river (water somewhere to its left and to its right in its row),
because the house windows on the banks share the depot's white.
.venv/bin/python benchmark/riverraid_player_v2.py --out benchmark/runs/s3_atari_riverraid_players_v2
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from benchmark.atari_players import _idx,_where,_RR_WATER,_RR_JET,_RR_FUEL,_RR_BANK,riverraid_scripted
NAME='atari_riverraid';NEEDLE=np.array((252,252,84),np.uint8);NEEDLE_EMPTY,NEEDLE_FULL=69.5,99.5

def fuel_level(f):
    """Fuel as a fraction of the gauge, from the needle; 1.0 when the needle is not drawn."""
    c=np.where((f[176:190]==NEEDLE).all(-1).any(0))[0]
    return 1.0 if len(c)==0 else float(np.clip((c.mean()-NEEDLE_EMPTY)/(NEEDLE_FULL-NEEDLE_EMPTY),0,1))

def riverraid_scripted_v2(game,river_depots=False):
    """benchmark/atari_players.py riverraid_scripted with the fuel level read from the needle (and, with
    river_depots, depots counted only inside the river). Every other line is the same."""
    f=game.screen();jy,jx=_where(f,tuple(_RR_JET),140,163,8,160)
    if len(jx)==0:return _idx(game,'fire')
    me=int(round(jx.mean()))-8;jh=int(jy.max())+1-int(jy.min());a=f[2:int(jy.max())+1,8:160].copy();a[-jh:][(a[-jh:]==_RR_JET).all(-1)]=_RR_WATER;eq=lambda c:(a==c).all(-1)
    fuel=eq(_RR_FUEL[0])|eq(_RR_FUEL[1])
    if river_depots:blue=eq(_RR_WATER);fuel&=np.logical_or.accumulate(blue,1)&np.logical_or.accumulate(blue[:,::-1],1)[:,::-1]
    bank=eq(_RR_BANK[0])|eq(_RR_BANK[1]);free=eq(_RR_WATER)|eq(_RR_JET)|fuel;H,n=free.shape
    def ahead(block):
        b=block[::-1];return np.where(b.any(0),b.argmax(0),H)
    near=free.copy()
    for i in range(1,5):near[:,i:]|=free[:,:-i];near[:,:-i]|=free[:,i:]
    other=~free&~bank;enemy=other&near;solid=bank|(other&~near);d0=ahead(solid);d=d0.copy()
    for i in range(1,7):d[i:]=np.minimum(d[i:],d0[:-i]);d[:-i]=np.minimum(d[:-i],d0[i:])
    d=np.minimum(d,110);lo=hi=me
    while lo>0 and d[lo-1]>jh+6:lo-=1
    while hi<n-1 and d[hi+1]>jh+6:hi+=1
    x=lo+int((d[lo:hi+1]-2.0*np.abs(np.arange(lo,hi+1)-me)).argmax())
    level=fuel_level(f)
    ey,ex=np.where(enemy);fy,fx=np.where(fuel&near);target=None
    if len(ey):target=int(round(ex[ey>=ey.max()-10].mean()))
    if level<0.6 and len(fy) and (target is None or fy.max()>ey.max()):target=int(round(fx[fy>=fy.max()-10].mean()))
    if target is not None:x=int(np.clip(target,lo,hi))
    col=a[:H-jh,max(0,me-2):me+3];rows=np.where((~((col==_RR_WATER).all(-1)|(col==_RR_JET).all(-1))).any(1))[0]
    fire=not (len(rows) and fuel[rows.max(),max(0,me-2):me+3].any());slow=ahead(fuel)[max(0,me-3):me+4].min()<jh+12 and level<0.95
    name=('down' if slow else '')+('' if abs(x-me)<2 else 'right' if x>me else 'left')+('fire' if fire else '')
    return _idx(game,name or 'noop')

PLAYERS=dict(v1=riverraid_scripted,v2=riverraid_scripted_v2,v2r=lambda g:riverraid_scripted_v2(g,river_depots=True))

def play(game,seed,cap,version,noise):
    """Same convention as benchmark/riverraid_play.py's `scripted` row: random buttons drawn from default_rng(seed+1)."""
    game.reset(seed);rng=np.random.default_rng(seed+1);fn=PLAYERS[version];acts=[]
    while not game.done and len(acts)<cap:
        a=int(rng.integers(len(game.actions))) if rng.random()<noise else int(fn(game));game.step(a);acts.append(a)
    return dict(seed=int(seed),score=float(game.total),decisions=len(acts),ended=bool(game.done),actions=acts)

def main():
    from benchmark import games as G
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--versions',nargs='+',default=['v1','v2','v2r']);ap.add_argument('--noise',type=float,nargs='+',default=[0.0,0.05,0.2]);ap.add_argument('--caps',type=int,nargs='+',default=[1000,3000]);ap.add_argument('--seeds',type=int,nargs='+');args=ap.parse_args()
    out=ROOT/args.out;assert not out.exists(),f'{out} exists: every run gets a new versioned directory';out.mkdir(parents=True);seeds=args.seeds or G.ATARI_SEEDS[NAME];t0=time.time()
    sources=[Path(__file__),ROOT/'benchmark/atari_players.py',ROOT/'benchmark/games.py']
    (out/'protocol.json').write_text(json.dumps(dict(protocol='benchmark/PROTOCOL_v3_amendment19_riverraid_fixes.md',game=NAME,frames_per_decision=4,args=vars(args),seeds=seeds,sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
    game=G.make(NAME,frames_per_decision=4);rows={}
    for v in args.versions:
        for nz in args.noise:
            for cap in args.caps:
                k=f'{v}_noise{int(round(100*nz)):02d}_cap{cap}';rows[k]=[play(game,s,cap,v,nz) for s in seeds];sc=[r['score'] for r in rows[k]];print(k,round(float(np.mean(sc)),1),round(float(np.std(sc)),1),'distinct games',len({tuple(r['actions']) for r in rows[k]}),round(time.time()-t0,1),'s',flush=True)
    summary={k:dict(mean=float(np.mean([x['score'] for x in v])),std=float(np.std([x['score'] for x in v])),games=len(v)) for k,v in rows.items()}
    (out/'results.json').write_text(json.dumps(dict(rows=rows,summary=summary,distinct_games={k:len({tuple(r['actions']) for r in v}) for k,v in rows.items()},seconds=time.time()-t0),indent=1))
if __name__=='__main__':main()
