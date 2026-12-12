"""PROTOCOL_v3 amendment 19 (benchmark/PROTOCOL_v3_amendment19_riverraid_fixes.md): River Raid played by the frozen
JEPA with readout targets v2 (benchmark/riverraid_heads_v2.py), the aiming goal v2 and the planner settings of that
amendment. Amendment 9's goal and planner stay in benchmark/riverraid_play.py, unchanged.
.venv/bin/python benchmark/riverraid_play_v2.py --heads benchmark/runs/s3_atari_riverraid_heads_v2 --out benchmark/runs/s3_atari_riverraid_play_v2a
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from benchmark import games as G
from benchmark.riverraid_heads_v2 import make_head,riverraid_targets_v2,NAME
MARGIN,BANK_WEIGHT,AIM_CAP,CRASH=12.0,4.0,40.0,3200.0  # px, -, px, px^2 (= 2 x AIM_CAP^2)
GOAL='per imagined step, px: if no jet is read CRASH=3200; else min(aim + 4*bank, 3200) with aim = min(|jet x - object x|, 40)^2 when an object is read (0 when not) and bank = sum over the bands where water is read (own rows, 1-16 ahead, 17-32 ahead) of max(0, 12 - (jet x - left edge))^2 + max(0, 12 - (right edge - jet x))^2; summed over the 8 steps; fire held in every plan; fire when no jet is read on the current real frame; ties to the first plan (hold fire); no score or reward'

def cost_v2(o):
    """o: head outputs or pixel targets (..., steps, 14) in screen fractions and logits (targets: 0/1 flags mapped to
    -1/+1 by the caller). Returns the summed cost per plan in px^2."""
    jx=o[...,0]*160;aim=torch.where(o[...,13]>0,(jx-o[...,7]*160).abs().clamp(max=AIM_CAP)**2,torch.zeros_like(jx));bank=torch.zeros_like(jx)
    for k in range(3):
        bank=bank+torch.where(o[...,10+k]>0,torch.relu(MARGIN-(jx-o[...,1+2*k]*160))**2+torch.relu(MARGIN-(o[...,2+2*k]*160-jx))**2,torch.zeros_like(jx))
    return torch.where(o[...,9]>0,(aim+BANK_WEIGHT*bank).clamp(max=CRASH),torch.full_like(jx,CRASH)).sum(-1)

def bank_of(rng,moves,P,size,min_hold):
    """The plan bank: one constant plan per move, the rest random holds of min_hold..4 decisions (amendment 9's bank
    when moves = fire, rightfire, leftfire and min_hold = 2)."""
    out=[np.full(P,mv) for mv in moves]
    while len(out)<size:
        p=[]
        while len(p)<P:p+=[int(rng.choice(moves))]*int(rng.integers(min_hold,5))
        out.append(np.array(p[:P]))
    return np.stack(out)

def moves_of(game,slow):
    n=game.action_names;return [next(i for i,v in n.items() if v==k) for k in ('fire','rightfire','leftfire')+(('downfire','downrightfire','downleftfire') if slow else ())]

class PlannerV2:
    def __init__(self,heads,bank=64,shuffled=False,min_hold=2,slow=False):
        from train_jepa_v2 import make_model_v2
        h=torch.load(heads/'head.pt',map_location='cpu',weights_only=False);saved=torch.load(ROOT/h['checkpoint'],map_location='cpu',weights_only=False);self.m,self.a=make_model_v2(saved);self.head=make_head();self.head.load_state_dict(h['head']);self.head.eval();self.mu,self.sd=h['mu'],h['sd'];self.bank=bank;self.shuffled=shuffled;self.min_hold=min_hold;self.slow=slow;self.name=saved['protocol']['game']
    def start(self,game,seed):
        self.rng=np.random.default_rng(seed);self.frames=[game.view(self.a.frame_size)]*self.m.H;self.moves=moves_of(game,self.slow);self.planned=0
    @torch.no_grad()
    def act(self,game,history):
        from benchmark.atari_heads import with_diff
        m=self.m;f=np.stack(self.frames[-m.H:]);ctx=m.encoder(with_diff(f).unsqueeze(0))
        if float(self.head((ctx[0,-1]-self.mu)/self.sd)[9])<0:return self.moves[0]  # no jet read on the real frame (explosion, respawn): fire
        plans=bank_of(self.rng,self.moves,m.P,self.bank,self.min_hold);ids=np.concatenate([np.tile(np.array(([0]*m.H+history)[-(m.H-1):]),(len(plans),1)),plans],1)
        pred=m.predictor(ctx.expand(len(plans),-1,-1),m.action_codes(torch.from_numpy(game.action_vector(ids)).unsqueeze(-2)));cost=cost_v2(self.head((pred-self.mu)/self.sd))
        best=int((cost<=cost.min()).nonzero()[0]);self.planned+=1
        return int(self.rng.permutation(plans[best])[0]) if self.shuffled else int(plans[best][0])
    def seen(self,game):self.frames.append(game.view(self.a.frame_size));self.frames=self.frames[-self.m.H:]

class Oracle:
    """DIAGNOSTIC, not a player: the same bank and the same goal, but each plan is rolled out in the real emulator
    (snapshot / restore) and scored on the pixel targets of the real future screens. It answers one question: would
    goal v2 score if the model's imagination were perfect? Nothing learned is involved."""
    def __init__(self,bank=64,min_hold=2,slow=False,horizon=8):self.bank=bank;self.min_hold=min_hold;self.slow=slow;self.P=horizon
    def start(self,game,seed):self.rng=np.random.default_rng(seed);self.moves=moves_of(game,self.slow);self.planned=0
    def act(self,game,history):
        if riverraid_targets_v2(game.screen())[9]==0:return self.moves[0]
        plans=bank_of(self.rng,self.moves,self.P,self.bank,self.min_hold);snap=game.snapshot();T=np.zeros((len(plans),self.P,14),np.float32)
        for i,p in enumerate(plans):
            game.restore(snap)
            for k,a in enumerate(p):
                _,done=game._act(int(a))
                if done:break
                T[i,k]=riverraid_targets_v2(game.screen())
        game.restore(snap);t=torch.from_numpy(T);t[...,9:]=t[...,9:]*2-1;cost=cost_v2(t);self.planned+=1;return int(plans[int((cost<=cost.min()).nonzero()[0])][0])
    def seen(self,game):pass

def play(game,seed,cap,kind,planner,keep_screens=False):
    game.reset(seed);acts=[];screens=[game.screen().copy()] if keep_screens else None;t0=time.time();planner.start(game,seed)
    while not game.done and len(acts)<cap:
        a=planner.act(game,acts);game.step(a);acts.append(a);planner.seen(game)
        if keep_screens:screens.append(game.screen().copy())
    return dict(seed=seed,score=float(game.total),decisions=len(acts),ended=bool(game.done),actions=acts,seconds_per_decision=(time.time()-t0)/max(1,len(acts)),planned_decisions=int(planner.planned)),screens

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--heads',required=True);ap.add_argument('--out',required=True);ap.add_argument('--players',nargs='+',default=['jepa','shuffled'],choices=['jepa','shuffled','oracle']);ap.add_argument('--seeds',type=int,nargs='+');ap.add_argument('--cap',type=int,default=1000);ap.add_argument('--bank',type=int,default=64);ap.add_argument('--min-hold',type=int,default=2);ap.add_argument('--slow',action='store_true',help='add downfire, downrightfire, downleftfire to the plan bank');ap.add_argument('--clip-seed',type=int);args=ap.parse_args()
    out=ROOT/args.out;assert not out.exists(),f'{out} exists: every run gets a new versioned directory';out.mkdir(parents=True);torch.set_num_threads(4);heads=ROOT/args.heads;hp=json.loads((heads/'protocol.json').read_text());seeds=args.seeds or G.ATARI_SEEDS[NAME]
    probe=PlannerV2(heads,args.bank);assert probe.name==NAME;skip=int(probe.a.skip)
    sources=[Path(__file__),ROOT/'benchmark/riverraid_heads_v2.py',ROOT/'benchmark/atari_heads.py',ROOT/'benchmark/games.py',ROOT/'benchmark/train_jepa_v2.py',ROOT/'aqmario/model.py']
    (out/'protocol.json').write_text(json.dumps(dict(protocol='benchmark/PROTOCOL_v3_amendment19_riverraid_fixes.md',game=NAME,frames_per_decision=skip,args=vars(args),seeds=seeds,checkpoint_sha256=hp['checkpoint_sha256'],head_sha256=hashlib.sha256((heads/'head.pt').read_bytes()).hexdigest(),goal=GOAL,sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
    rows={};game=G.make(NAME,frames_per_decision=skip)
    for kind in args.players:
        planner=Oracle(args.bank,args.min_hold,args.slow,probe.m.P) if kind=='oracle' else PlannerV2(heads,args.bank,shuffled=kind=='shuffled',min_hold=args.min_hold,slow=args.slow);rows[kind]=[]
        for s in seeds:
            keep=kind=='jepa' and s==(args.clip_seed or seeds[0]);r,screens=play(game,s,args.cap,kind,planner,keep);rows[kind].append(r);print(kind,s,r['score'],r['decisions'],r['ended'],r['planned_decisions'],round(r['seconds_per_decision'],3),flush=True)
            if keep:np.savez_compressed(out/f'screens_jepa_{s}.npz',screens=np.stack(screens))
            (out/'results.json').write_text(json.dumps(dict(rows=rows,summary={k:dict(mean=float(np.mean([x['score'] for x in v])),std=float(np.std([x['score'] for x in v])),games=len(v)) for k,v in rows.items()}),indent=1))
if __name__=='__main__':main()
