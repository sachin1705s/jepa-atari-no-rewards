"""PROTOCOL_v3 amendment 7 (benchmark/PROTOCOL_v3_amendment7_enduro.md): Enduro played by the frozen JEPA with a
bank planner and the frames-only goal "do not be in the same column as a car ahead", plus reference players.
.venv/bin/python benchmark/enduro_play.py --heads benchmark/runs/s3_atari_enduro_heads_v1 --out benchmark/runs/s3_atari_enduro_play_v1
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from benchmark import games as G
from benchmark.atari_players import SCRIPTED
from benchmark.atari_heads import with_diff
from benchmark.atari_play import Planner
NAME='atari_enduro';MARGIN=16/160  # the recording player's "overlaps my column" threshold, as a screen fraction

def cost_of(o):
    """o: head outputs (plans, steps, 4) = car x, car y, player x, car-drawn logit. Sum over steps of
    [car drawn] x max(0, margin - |player x - car x|)^2."""
    return ((torch.relu(MARGIN-(o[...,2]-o[...,0]).abs())**2)*(o[...,3]>0)).sum(1)

class EnduroPlanner(Planner):
    def start(self,game,seed):
        self.rng=np.random.default_rng(seed);self.frames=[game.view(self.a.frame_size)]*self.m.H;n=game.action_names;self.moves=[next(i for i,v in n.items() if v==k) for k in ('fire','rightfire','leftfire')];self.planned=0
    @torch.no_grad()
    def act(self,game,history):
        m=self.m;f=np.stack(self.frames[-m.H:]);ctx=m.encoder(with_diff(f).unsqueeze(0))
        if float(self.head((ctx[0,-1]-self.mu)/self.sd)[3])<0:return self.moves[0]  # no car read on the real frame: accelerate
        plans=self.plans();ids=np.concatenate([np.tile(np.array(([0]*m.H+history)[-(m.H-1):]),(len(plans),1)),plans],1)
        pred=m.predictor(ctx.expand(len(plans),-1,-1),m.action_codes(torch.from_numpy(game.action_vector(ids)).unsqueeze(-2)));cost=cost_of(self.head((pred-self.mu)/self.sd))
        best=int((cost<=cost.min()).nonzero()[0]);self.planned+=1  # ties go to the first plan, "hold fire"
        return int(self.rng.permutation(plans[best])[0]) if self.shuffled else int(plans[best][0])

def play(game,seed,cap,kind,planner=None,keep_screens=False):
    game.reset(seed);rng=np.random.default_rng(seed+1);acts=[];screens=[game.screen().copy()] if keep_screens else None;t0=time.time();fire=next(i for i,v in game.action_names.items() if v=='fire')
    if planner:planner.start(game,seed)
    while not game.done and len(acts)<cap:
        if kind=='random':a=int(rng.integers(len(game.actions)))
        elif kind=='scripted':a=int(rng.integers(len(game.actions))) if rng.random()<0.2 else int(SCRIPTED[game.name](game))
        elif kind=='hold_fire':a=fire
        elif kind=='scripted_clean':a=int(SCRIPTED[game.name](game))  # amendment 11: the screen-reading player with no random buttons
        else:a=planner.act(game,acts)
        game.step(a);acts.append(a)
        if planner:planner.seen(game)
        if keep_screens:screens.append(game.screen().copy())
    r=dict(seed=seed,score=float(game.total),decisions=len(acts),ended=bool(game.done),actions=acts,seconds_per_decision=(time.time()-t0)/max(1,len(acts)))
    if planner:r['planned_decisions']=int(planner.planned)
    return r,screens

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--heads',required=True);ap.add_argument('--out',required=True);ap.add_argument('--players',nargs='+',default=['jepa','shuffled','hold_fire','scripted','random']);ap.add_argument('--seeds',type=int,nargs='+');ap.add_argument('--cap',type=int,default=1000);ap.add_argument('--bank',type=int,default=64);ap.add_argument('--clip-seed',type=int);args=ap.parse_args()
    out=ROOT/args.out;assert not out.exists(),f'{out} exists: every run gets a new versioned directory';out.mkdir(parents=True);torch.set_num_threads(4);heads=ROOT/args.heads;hp=json.loads((heads/'protocol.json').read_text());seeds=args.seeds or G.ATARI_SEEDS[NAME]
    probe=EnduroPlanner(heads,args.bank);assert probe.name==NAME;skip=int(probe.a.skip)
    sources=[Path(__file__),ROOT/'benchmark/atari_play.py',ROOT/'benchmark/atari_heads.py',ROOT/'benchmark/games.py',ROOT/'benchmark/atari_players.py',ROOT/'benchmark/train_jepa_v2.py',ROOT/'aqmario/model.py']
    (out/'protocol.json').write_text(json.dumps(dict(protocol='benchmark/PROTOCOL_v3_amendment7_enduro.md',game=NAME,frames_per_decision=skip,args=vars(args),seeds=seeds,checkpoint_sha256=hp['checkpoint_sha256'],head_sha256=hashlib.sha256((heads/'head.pt').read_bytes()).hexdigest(),goal='sum over 8 imagined steps of [car drawn] x max(0, 16 px - |player x - car x|)^2, read by the head from imagined latents; fire when no car is read on the current real frame; no score or reward',sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
    rows={};game=G.make(NAME,frames_per_decision=skip)
    for kind in args.players:
        planner=EnduroPlanner(heads,args.bank,shuffled=kind=='shuffled') if kind in ('jepa','shuffled') else None;rows[kind]=[]
        for s in seeds:
            keep=kind=='jepa' and s==(args.clip_seed or seeds[0]);r,screens=play(game,s,args.cap,kind,planner,keep);rows[kind].append(r);print(kind,s,r['score'],r['decisions'],r['ended'],r.get('planned_decisions'),round(r['seconds_per_decision'],3),flush=True)
            if keep:np.savez_compressed(out/f'screens_jepa_{s}.npz',screens=np.stack(screens))
            (out/'results.json').write_text(json.dumps(dict(rows=rows,summary={k:dict(mean=float(np.mean([x['score'] for x in v])),std=float(np.std([x['score'] for x in v])),games=len(v)) for k,v in rows.items()}),indent=1))
if __name__=='__main__':main()
