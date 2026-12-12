"""PROTOCOL_v3 amendment 1: Pong played by the frozen JEPA with a bank planner and the frames-only goal
"keep the paddle where the ball is", plus reference players, on the evaluation seeds.
.venv/bin/python benchmark/atari_play.py --heads benchmark/runs/s3_atari_pong_heads_v1 --out benchmark/runs/s3_atari_pong_play_v1
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from train_jepa_v2 import make_model_v2
from benchmark import games as G
from benchmark.atari_players import SCRIPTED
from benchmark.atari_heads import make_head,with_diff,AXIS

class Planner:
    def __init__(self,heads,bank=64,shuffled=False,goal='v1',min_hold=2):
        h=torch.load(heads/'head.pt',map_location='cpu',weights_only=False);saved=torch.load(ROOT/h['checkpoint'],map_location='cpu',weights_only=False);self.m,self.a=make_model_v2(saved);self.head=make_head();self.head.load_state_dict(h['head']);self.head.eval();self.mu,self.sd=h['mu'],h['sd'];self.bank=bank;self.shuffled=shuffled;self.goal=goal;self.min_hold=min_hold;self.name=saved['protocol']['game']
    def start(self,game,seed):
        self.rng=np.random.default_rng(seed);self.frames=[game.view(self.a.frame_size)]*self.m.H;n=game.action_names;self.ax=AXIS[game.name][0];self.fire=next(i for i,v in n.items() if v=='fire') if game.name=='atari_breakout' else None;self.moves=[next(i for i,v in n.items() if v==k) for k in ('noop','right','left')]
    def plans(self):
        P=self.m.P;out=[np.full(P,mv) for mv in self.moves]
        while len(out)<self.bank:
            p=[]
            while len(p)<P:p+=[int(self.rng.choice(self.moves))]*int(self.rng.integers(self.min_hold,5))
            out.append(np.array(p[:P]))
        return np.stack(out)
    @torch.no_grad()
    def act(self,game,history):
        m=self.m;f=np.stack(self.frames[-m.H:]);ctx=m.encoder((with_diff(f) if self.a.diff else torch.from_numpy(f)).unsqueeze(0));plans=self.plans();ids=np.concatenate([np.tile(np.array(([0]*m.H+history)[-(m.H-1):]),(len(plans),1)),plans],1)
        pred=m.predictor(ctx.expand(len(plans),-1,-1),m.action_codes(torch.from_numpy(game.action_vector(ids)).unsqueeze(-2)));o=self.head((pred-self.mu)/self.sd);cost=(torch.sigmoid(o[...,3])*(o[...,2]-o[...,1])**2).sum(1) if self.goal=='v1' else ((o[...,2]-o[...,self.ax])**2).sum(1);best=int(cost.argmin())
        if self.goal=='v2' and float(self.head((ctx[0,-1]-self.mu)/self.sd)[3])<0:
            if self.fire is not None:self.last=None;return self.fire  # amendment 5 (Breakout): no ball on the real frame -> serve
            best=0  # amendment 2 (Pong): no ball on the current real frame -> noop
        self.last=dict(paddle=(o[...,2]*210).tolist(),ball=(o[best,:,self.ax]*210).tolist(),best=best,ball_seen=bool(float(self.head((ctx[0,-1]-self.mu)/self.sd)[3])>0))  # for the live page only
        return int(self.rng.permutation(plans[best])[0]) if self.shuffled else int(plans[best][0])
    def seen(self,game):self.frames.append(game.view(self.a.frame_size));self.frames=self.frames[-self.m.H:]

def play(game,seed,cap,kind,planner=None,keep_screens=False):
    game.reset(seed);rng=np.random.default_rng(seed+1);acts=[];screens=[game.screen().copy()] if keep_screens else None;t0=time.time()
    if planner:planner.start(game,seed)
    while not game.done and len(acts)<cap:
        if kind=='random':a=int(rng.integers(len(game.actions)))
        elif kind=='scripted':a=int(rng.integers(len(game.actions))) if rng.random()<0.2 else int(SCRIPTED[game.name](game))
        else:a=planner.act(game,acts)
        game.step(a);acts.append(a)
        if planner:planner.seen(game)
        if keep_screens:screens.append(game.screen().copy())
    return dict(seed=seed,score=float(game.total),decisions=len(acts),ended=bool(game.done),actions=acts,seconds_per_decision=(time.time()-t0)/max(1,len(acts))),screens

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--heads',required=True);ap.add_argument('--out',required=True);ap.add_argument('--players',nargs='+',default=['jepa','shuffled','scripted','random']);ap.add_argument('--seeds',type=int,nargs='+');ap.add_argument('--cap',type=int,default=3000);ap.add_argument('--bank',type=int,default=64);ap.add_argument('--clip-seed',type=int);ap.add_argument('--game',default='atari_pong');ap.add_argument('--min-hold',type=int,default=2,help='amendment 4: shortest button hold in a random plan');ap.add_argument('--goal',default='v1',choices=['v1','v2'],help='v1 = amendment 1 (visibility-weighted); v2 = amendment 2');args=ap.parse_args()
    out=ROOT/args.out;assert not out.exists(),f'{out} exists: every run gets a new versioned directory';out.mkdir(parents=True);torch.set_num_threads(4);heads=ROOT/args.heads;hp=json.loads((heads/'protocol.json').read_text());name=args.game;seeds=args.seeds or G.ATARI_SEEDS[name]
    sources=[Path(__file__),ROOT/'benchmark/atari_heads.py',ROOT/'benchmark/games.py',ROOT/'benchmark/atari_players.py',ROOT/'benchmark/train_jepa_v2.py',ROOT/'aqmario/model.py']
    (out/'protocol.json').write_text(json.dumps(dict(protocol='benchmark/PROTOCOL_v3.md amendment 1',game=name,args=vars(args),seeds=seeds,checkpoint_sha256=hp['checkpoint_sha256'],head_sha256=hashlib.sha256((heads/'head.pt').read_bytes()).hexdigest(),goal=('sum over 8 imagined steps of p(ball drawn) x (paddle y - ball y)^2' if args.goal=='v1' else 'amendment 2: sum over 8 imagined steps of (paddle y - ball y)^2; noop when no ball is read on the current real frame')+', read by the head from imagined latents; no score or reward',sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
    rows={};game=G.make(name)
    for kind in args.players:
        planner=Planner(heads,args.bank,shuffled=kind=='shuffled',goal=args.goal,min_hold=args.min_hold) if kind in ('jepa','shuffled') else None;rows[kind]=[]
        for s in seeds:
            keep=kind=='jepa' and s==(args.clip_seed or seeds[0]);r,screens=play(game,s,args.cap,kind,planner,keep);rows[kind].append(r);print(kind,s,r['score'],r['decisions'],r['ended'],round(r['seconds_per_decision'],3),flush=True)
            if keep:np.savez_compressed(out/f'screens_jepa_{s}.npz',screens=np.stack(screens))
            (out/'results.json').write_text(json.dumps(dict(rows=rows,summary={k:dict(mean=float(np.mean([x['score'] for x in v])),std=float(np.std([x['score'] for x in v])),games=len(v)) for k,v in rows.items()}),indent=1))
if __name__=='__main__':main()
