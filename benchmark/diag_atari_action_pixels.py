"""How quickly, and how strongly, do the buttons show on the real Atari screen? Emulator branching, no model.
Round 3 (four real Atari games). The same question diag_mario_action_pixels.py answered for Mario, asked
before any training so the frames-per-decision of each game is chosen from a measurement:
  * first_visible_frame: from a state, hold each action and compare the native console screens frame by
    frame; the first emulator frame (1..--look) at which any two actions differ. None = no difference.
  * identical_next: share of states where one decision at `skip` frames gives the same screen for every
    action (the Mario failure at two frames per decision: the one-step target carries no action signal).
  * action / time: pixel MSE (area-resized to --size, values in [0,1]) between the constant-action branches
    after `horizon` decisions (mean over action pairs) and between the state and its noop future.
States come from uniform-random play at each skip (a new seeded episode when the game ends or runs past
--max-frames). Every state records its episode seed and action history, so verify_atari_action_pixels.py
can replay it on a bare emulator. Report only; nothing is trained. Refuses to overwrite its output.
.venv/bin/python benchmark/diag_atari_action_pixels.py --out benchmark/runs/diag_atari_action_pixels_v1
"""
import argparse,hashlib,itertools,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'benchmark')]
from benchmark import games as G

def mse(a,b):return float((((a.astype(np.float32)-b.astype(np.float32))/255.)**2).mean())

def first_visible(game,look):
    """First emulator frame at which holding different actions gives different native screens."""
    s=game.snapshot();screens=[]
    for a in game.actions:
        game.restore(s);row=[]
        for _ in range(look):
            game.ale.act(game.codes[a]);row.append(game.ale.getScreenRGB().copy())
            if game.ale.game_over():break
        screens.append(row)
    game.restore(s);n=min(len(r) for r in screens)
    for f in range(n):
        if any(not np.array_equal(screens[0][f],r[f]) for r in screens[1:]):return f+1
    return None

def branch(game,horizon,size):
    """Resized frames after `horizon` decisions of each constant action; None for a branch that ended."""
    s=game.snapshot();out=[]
    for a in game.actions:
        game.restore(s);done=False
        for _ in range(horizon):
            r,done=game._act(a)
            if done:break
        out.append(None if done else game.view(size))
    game.restore(s);return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--games',nargs='*',default=list(G.ATARI_GAMES));ap.add_argument('--skips',nargs='*',type=int,default=[2,4,8]);ap.add_argument('--horizons',nargs='*',type=int,default=[1,8]);ap.add_argument('--size',type=int,default=140);ap.add_argument('--states',type=int,default=48);ap.add_argument('--look',type=int,default=32);ap.add_argument('--max-frames',type=int,default=4000);ap.add_argument('--seed',type=int,default=900000);args=ap.parse_args()
    out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False);rows=[];states=[]
    protocol=dict(question='frames until an action is visible, and action-caused vs time-caused pixel change, per game and frames per decision',args=vars(args),policy='uniform random over the minimal action set; state sampled every 20-100 emulator frames',emulator='ale-py, sticky actions off, seeded per episode, seed % 30 noop frames',labels='none: screens and actions only; nothing is trained',sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'benchmark/games.py']},started=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    for gi,name in enumerate(args.games):
        for skip in args.skips:
            rng=np.random.default_rng([args.seed,gi,skip]);game=G.make(name,frames_per_decision=skip);ep=0;seed=args.seed+1000*gi+ep;game.reset(seed);hist=[];n=0;fv=[];stats={h:dict(action=[],action_max=[],time=[]) for h in args.horizons}
            while n<args.states:
                for _ in range(max(1,int(rng.integers(20,101))//skip)):
                    if game.done:break
                    a=int(rng.integers(len(game.actions)));game.step(a);hist.append(a)
                if game.done or len(hist)*skip>args.max_frames:
                    ep+=1;seed=args.seed+1000*gi+ep;game.reset(seed);hist=[];continue
                rec=dict(game=name,skip=skip,seed=seed,actions=list(hist),first_visible_frame=first_visible(game,args.look));cur=game.view(args.size);fv.append(rec['first_visible_frame'])
                for h in args.horizons:
                    fr=branch(game,h,args.size)
                    if any(f is None for f in fr):rec[f'h{h}']=None;continue
                    pairs=[mse(fr[i],fr[j]) for i,j in itertools.combinations(range(len(fr)),2)];m=dict(action=float(np.mean(pairs)),action_max=float(np.max(pairs)),time=mse(cur,fr[0]));rec[f'h{h}']=m
                    for k,v in m.items():stats[h][k].append(v)
                states.append(rec);n+=1
            seen=[f for f in fv if f is not None]
            for h in args.horizons:
                s=stats[h];row=dict(game=name,skip=skip,horizon=h,states=len(s['time']),actions=len(game.actions),**{k:float(np.mean(v)) for k,v in s.items()});row['action_over_time']=row['action']/max(row['time'],1e-12)
                row.update(first_visible_median=(float(np.median(seen)) if seen else None),first_visible_p90=(float(np.percentile(seen,90)) if seen else None),never_visible_share=float(np.mean([f is None for f in fv])),identical_next_share=float(np.mean([f is None or f>skip for f in fv])));rows.append(row)
                print(json.dumps({k:(round(v,5) if isinstance(v,float) else v) for k,v in row.items()}),flush=True)
    report=dict(rows=rows,states=states,args=vars(args),columns=dict(action='mean pairwise MSE between the constant-action branches after `horizon` decisions',action_max='max pairwise',time='MSE between the current frame and the noop branch',action_over_time='action / time',first_visible_median='median first emulator frame at which actions differ, over states where they do',never_visible_share=f'share of states with no difference within {args.look} frames',identical_next_share='share of states where one decision at this skip shows no action difference'),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out/'results.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
