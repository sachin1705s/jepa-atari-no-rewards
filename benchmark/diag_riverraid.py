"""PROTOCOL_v3 amendment 17 (benchmark/PROTOCOL_v3_amendment17_riverraid_diagnostic.md): River Raid diagnostic.
Part A plays the screen-reading player with no random buttons; part B replays every recorded game in a bare
emulator and reads how lives are lost and what each player does; part C counts object sizes and the share of
5x5 blocks that change per decision. Report only: nothing here trains, fits or tunes anything.
.venv/bin/python benchmark/diag_riverraid.py --out benchmark/runs/diag_riverraid_v1
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
NAME='atari_riverraid';SKIP=4
WATER=np.array((45,50,184),np.uint8);JET=np.array((232,232,74),np.uint8);NEEDLE=np.array((252,252,84),np.uint8)
FUEL=(np.array((214,92,92),np.uint8),np.array((214,214,214),np.uint8));BANK=(np.array((110,156,66),np.uint8),np.array((53,95,24),np.uint8))
NEEDLE_EMPTY,NEEDLE_FULL=69.5,99.5  # needle x at the gauge's E and F tick marks (read off the screen; approximate)
VALUES={30:'ship',60:'helicopter',80:'fuel_depot',100:'jet',500:'bridge'}

def bare(seed):
    """The same bare emulator as benchmark/verify_atari_play.py: no project game code."""
    import ale_py,ale_py.roms
    ale=ale_py.ALEInterface();ale.setInt('random_seed',int(seed));ale.setFloat('repeat_action_probability',0.0);ale.setInt('frame_skip',1);ale.loadROM(ale_py.roms.get_rom_path('riverraid'));codes=ale.getMinimalActionSet()
    for _ in range(seed%30):ale.act(codes[0])
    return ale,codes

def jet_of(f):
    """(x centre, top row, bottom row, left col, right col) of the jet when it is drawn whole (30-60 jet-yellow pixels
    in rows 140-162; explosions, respawn flashes and the empty screen fall outside that), else None."""
    ys,xs=np.where((f[140:163,8:160]==JET).all(-1))
    if not 30<=len(xs)<=60:return None
    return float(xs.mean()+8),int(ys.min()+140),int(ys.max()+140),int(xs.min()+8),int(xs.max()+8)

def fuel_of(f):
    """Fuel as a fraction of the gauge, from the needle (rows 176-189, its own yellow); None when it is not drawn."""
    c=np.where((f[176:190]==NEEDLE).all(-1).any(0))[0]
    return None if len(c)==0 else float(np.clip((c.mean()-NEEDLE_EMPTY)/(NEEDLE_FULL-NEEDLE_EMPTY),0,1))

def classes(f):
    """Per pixel of the play field: water-like (water, jet-yellow, depot colours), bank, anything else."""
    eq=lambda c:(f==c).all(-1)
    clear=eq(WATER)|eq(JET)|eq(FUEL[0])|eq(FUEL[1]);bank=eq(BANK[0])|eq(BANK[1]);return clear,bank,~clear&~bank

def cause_of(f,jet,fuel,side=6,ahead=16):
    """Pixel heuristic for why the life after frame f was lost. fuel: gauge at or below 2%. Otherwise whichever of
    bank / other object has a pixel nearest the jet inside a box `side` px beside and `ahead` px above it."""
    if fuel is not None and fuel<=0.02:return 'fuel'
    x,top,bottom,left,right=jet;r0,r1,c0,c1=max(2,top-ahead),bottom+1,max(8,left-side),min(160,right+side+1);clear,bank,other=classes(f[r0:r1,c0:c1])
    def near(mask):
        ys,xs=np.where(mask)
        if len(ys)==0:return None
        dy=np.maximum(0,(top-r0)-ys);dx=np.maximum(0,np.maximum((left-c0)-xs,xs-(right-c0)));return float(np.maximum(dx,dy).min())
    b,o=near(bank),near(other)
    if b is None and o is None:return 'unknown'
    if o is None or (b is not None and b<=o):return 'bank'
    return 'object'

def lane_of(f,jet,look=30):
    """Amendment 9's clear lane (centre x, width) in the `look` rows above the jet; None when no run of 8+ columns."""
    x,top=jet[0],jet[1];band=f[max(0,top-look):top,8:160];eq=lambda c:(band==c).all(-1)
    free=(eq(WATER)|eq(FUEL[0])|eq(FUEL[1])|eq(JET)).all(0);idx=np.where(free)[0]
    runs=[r for r in np.split(idx,np.where(np.diff(idx)>1)[0]+1) if len(r)>=8] if len(idx) else []
    if not runs:return None
    r=min(runs,key=lambda r:0 if r[0]+8<=x<=r[-1]+8 else min(abs(r[0]+8-x),abs(r[-1]+8-x)));return float((r[0]+r[-1])/2+8),int(len(r))

def trace(seed,actions,names,skip=SKIP,keep=False):
    """Replay one recorded game. Returns its summary dict and (if keep) the console screens per decision."""
    ale,codes=bare(seed);lives=ale.lives();total=0.0;events={};lost=[];last=None;fuels=[];offs=[];xs=[];widths=[];screens=[];n=0
    for t,a in enumerate(actions):
        if ale.game_over():break
        for _ in range(skip):
            r=ale.act(codes[a])
            if r:events[int(r)]=events.get(int(r),0)+1;total+=r
            if ale.game_over():break
        n+=1;f=ale.getScreenRGB();jet=jet_of(f);fu=fuel_of(f)
        if keep:screens.append(f.copy())
        if jet is not None:
            lane=lane_of(f,jet);xs.append(jet[0])
            if fu is not None:fuels.append(fu)
            if lane:offs.append(abs(jet[0]-lane[0]));widths.append(lane[1])
            last=dict(decision=t,frame=f.copy(),jet=jet,fuel=fu)
        if ale.lives()<lives:  # the counter drops when the next jet is put on screen (or the game ends), about 45 decisions after the crash
            lives=ale.lives()
            if last is not None:lost.append(dict(decision=last['decision'],fuel=last['fuel'],jet_x=last['jet'][0],cause=cause_of(last['frame'],last['jet'],last['fuel'])));last=None
    name=[names[a] for a in actions[:n]];steer=float(np.mean([('left' in v or 'right' in v) for v in name]));fire=float(np.mean(['fire' in v for v in name]));slow=float(np.mean(['down' in v for v in name]))
    out=dict(seed=int(seed),score=float(total),decisions=n,ended=bool(ale.game_over()),lives_lost=lost,events={str(k):v for k,v in sorted(events.items())},steer_share=steer,fire_share=fire,slow_share=slow,
             lane_offset_px=float(np.mean(offs)) if offs else None,lane_width_px=float(np.mean(widths)) if widths else None,jet_x_std=float(np.std(xs)) if xs else None,fuel_min=float(min(fuels)) if fuels else None,fuel_mean=float(np.mean(fuels)) if fuels else None)
    return out,screens

def summarise(games):
    s=np.array([g['score'] for g in games]);c={}
    for g in games:
        for l in g['lives_lost']:c[l['cause']]=c.get(l['cause'],0)+1
    ev={}
    for g in games:
        for k,v in g['events'].items():ev[k]=ev.get(k,0)+v
    m=lambda key:float(np.mean([g[key] for g in games if g[key] is not None])) if any(g[key] is not None for g in games) else None
    return dict(mean=float(s.mean()),std=float(s.std()),games=len(games),decisions=float(np.mean([g['decisions'] for g in games])),ended=int(sum(g['ended'] for g in games)),lives_lost_by_cause=c,
                fuel_at_loss_mean=float(np.mean([l['fuel'] for g in games for l in g['lives_lost'] if l['fuel'] is not None])) if c else None,events_per_game={k:v/len(games) for k,v in sorted(ev.items(),key=lambda kv:int(kv[0]))},
                points_per_game={VALUES.get(int(k),k):int(k)*v/len(games) for k,v in sorted(ev.items(),key=lambda kv:int(kv[0]))},steer_share=m('steer_share'),fire_share=m('fire_share'),slow_share=m('slow_share'),lane_offset_px=m('lane_offset_px'),lane_width_px=m('lane_width_px'),jet_x_std=m('jet_x_std'),fuel_min=m('fuel_min'),fuel_mean=m('fuel_mean'))

def play_clean(seed,cap):
    """Part A: the screen-reading player with no random buttons, through the project's game adapter."""
    from benchmark import games as G
    from benchmark.atari_players import SCRIPTED
    game=G.make(NAME,frames_per_decision=SKIP);game.reset(seed);acts=[]
    while not game.done and len(acts)<cap:
        a=int(SCRIPTED[NAME](game));game.step(a);acts.append(a)
    return dict(seed=int(seed),score=float(game.total),decisions=len(acts),ended=bool(game.done),actions=acts)

def runs_of(mask_row):
    idx=np.where(mask_row)[0];return [len(r) for r in np.split(idx,np.where(np.diff(idx)>1)[0]+1)] if len(idx) else []

def sizes(screens):
    """Part C: object sizes on the console screen, px, over the frames where the object is seen (see `med`)."""
    jet=[];missile=[];enemy=[];depot=[];lane=[]
    for f in screens:
        j=jet_of(f)
        if j is None:continue
        jet.append((j[4]-j[3]+1,j[2]-j[1]+1));field=f[2:j[1],8:160];eq=lambda c:(field==c).all(-1)
        my,mx=np.where(eq(JET))
        if len(mx):missile.append((int(mx.max()-mx.min()+1),int(my.max()-my.min()+1)))
        clear=eq(WATER)|eq(JET)|eq(FUEL[0])|eq(FUEL[1]);bank=eq(BANK[0])|eq(BANK[1]);near=clear.copy()
        for i in range(1,5):near[:,i:]|=clear[:,:-i];near[:,:-i]|=clear[:,i:]
        for mask,store in ((~clear&~bank&near,enemy),(eq(FUEL[0])|eq(FUEL[1]),depot)):
            ys,xs=np.where(mask)
            if len(ys)==0:continue
            low=ys.max();rows=[low]
            while rows[-1]-1>=0 and mask[rows[-1]-1].any():rows.append(rows[-1]-1)
            sel=mask[rows[-1]:low+1];store.append((int(np.median([max(runs_of(r)) for r in sel])),len(rows)))
        l=lane_of(f,j)
        if l:lane.append(l[1])
    med=lambda v:[float(np.median([a for a,_ in v])),float(np.percentile([b for _,b in v],90))] if v else None  # width: median; height: 90th percentile, because objects enter from the top edge and are cut at the jet's row
    native=dict(jet=med(jet),missile=med(missile),nearest_enemy=med(enemy),fuel_depot=med(depot),lane_width_median=float(np.median(lane)) if lane else None,lane_width_p05=float(np.percentile(lane,5)) if lane else None)
    scale=lambda s:{k:([round(v[0]*s/160,2),round(v[1]*s/210,2)] if isinstance(v,list) else round(v*s/160,2) if v is not None else None) for k,v in native.items()}
    return dict(console_160x210_w_h=native,at_84=scale(84),at_140=scale(140),frames=len(jet))

def changed_share(frames,cell=5,thr=16):
    """Share of cell x cell blocks with any pixel changing by more than thr since the previous frame: the target of
    the trainer's changed-block loss (moving_targets in benchmark/train_jepa_v2.py), recomputed here in numpy."""
    x=frames[...,:3].astype(np.int16);d=np.abs(x[1:]-x[:-1]).max(-1)>thr;T,S,_=d.shape;n=S//cell
    b=d[:,:n*cell,:n*cell].reshape(T,n,cell,n,cell).any(4).any(2);return float(b.mean()),float(np.median(b.reshape(T,-1).mean(1)))

def resize(screens,size):
    import cv2;return np.stack([cv2.resize(f,(size,size),interpolation=cv2.INTER_AREA) for f in screens])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--play',default='benchmark/runs/s3_atari_riverraid_play_v1');ap.add_argument('--seeds',type=int,nargs='+');ap.add_argument('--caps',type=int,nargs='+',default=[1000,3000]);args=ap.parse_args()
    out=ROOT/args.out;assert not out.exists(),f'{out} exists: every run gets a new versioned directory';out.mkdir(parents=True);t0=time.time()
    from benchmark import games as G
    names=G.make(NAME,frames_per_decision=SKIP).action_names;names={int(k):v for k,v in names.items()};seeds=args.seeds or G.ATARI_SEEDS[NAME]
    prev=json.loads((ROOT/args.play/'results.json').read_text())['rows'];assert json.loads((ROOT/args.play/'verification.json').read_text())['verified']
    sources=[Path(__file__),ROOT/'benchmark/atari_players.py',ROOT/'benchmark/games.py']
    (out/'protocol.json').write_text(json.dumps(dict(protocol='benchmark/PROTOCOL_v3_amendment17_riverraid_diagnostic.md',game=NAME,frames_per_decision=SKIP,args=vars(args),seeds=seeds,replayed_run=args.play,replayed_results_sha256=hashlib.sha256((ROOT/args.play/'results.json').read_bytes()).hexdigest(),
        note='diagnostic; lives counter and reward events are read for bookkeeping only; cause of a lost life is a pixel heuristic; fuel fraction uses needle x 69.5 (E) to 99.5 (F)',sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
    clean={f'scripted_clean_cap{c}':[play_clean(s,c) for s in seeds] for c in args.caps};print('part A played',round(time.time()-t0,1),'s',flush=True)
    rows={};kept={}
    for kind,games in list(prev.items())+list(clean.items()):
        rows[kind]=[]
        for g in games:
            r,screens=trace(g['seed'],g['actions'],names,keep=kind in ('scripted','random','jepa') and g['seed'] in seeds[:2]);assert r['score']==g['score'] and r['decisions']==g['decisions'],(kind,g['seed'],r['score'],g['score'])
            if kind in clean:r['actions']=g['actions']
            rows[kind].append(r)
            if screens:kept[(kind,g['seed'])]=np.stack(screens)
        print(kind,round(time.time()-t0,1),'s',flush=True)
    summary={k:summarise(v) for k,v in rows.items()}
    allscreens=np.concatenate([v for (k,_),v in kept.items() if k=='scripted']);moving={}
    for kind in ('random','scripted','jepa'):
        sc=np.concatenate([v for (k,_),v in kept.items() if k==kind])
        for size,cell in ((140,5),(84,3)):
            mean,med=changed_share(resize(sc,size),cell);moving[f'atari_riverraid_{kind}_{size}px_cell{cell}']=dict(mean=mean,median_per_decision=med,decisions=len(sc)-1)
    for game,run in (('atari_pong','s1_atari_pong_140_moving_h8_v1'),('atari_breakout','s1_atari_breakout_140_moving_h8_v1'),('atari_enduro','s1_atari_enduro_140_moving_h8_v1')):
        p=ROOT/'benchmark/runs'/run/'validation.npz'
        if not p.exists():moving[f'{game}_140px_cell5']=None;continue
        with np.load(p) as z:
            vals=[changed_share(z[f'{i}_frames'],5) for i in range(4)];n=sum(z[f'{i}_frames'].shape[0]-1 for i in range(4))
        moving[f'{game}_140px_cell5']=dict(mean=float(np.mean([a for a,_ in vals])),median_per_decision=float(np.mean([b for _,b in vals])),decisions=int(n),source=str(p.relative_to(ROOT)))
    (out/'results.json').write_text(json.dumps(dict(rows=rows,summary=summary,object_sizes=sizes(allscreens),changed_block_share=moving,seconds=time.time()-t0),indent=1))
    for k,v in summary.items():print(k,round(v['mean'],1),round(v['std'],1),v['lives_lost_by_cause'],v['points_per_game'])
    print(json.dumps(moving,indent=1));print('seconds',round(time.time()-t0,1))
if __name__=='__main__':main()
