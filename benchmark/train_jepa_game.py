"""Train a visual JEPA for one benchmark game from scratch, frames and actions only, and build the
scripted demonstrations its planner will follow. Same recipe family as the Breakout lineage
(ViT-Tiny/14 encoder at 70px, 192-d latent, 6-layer AdaLN predictor, 3 context frames, 5 predicted):
prediction MSE + 0.1 SIGReg + 0.2 inverse-action losses (recorded input actions only). No reward,
termination or position labels enter any loss. Refuses to overwrite its output directory.
.venv/bin/python benchmark/train_jepa_game.py --game freeway --out benchmark/runs/jepa_freeway_v1
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments')]
from benchmark import games as G
from benchmark.players import ScriptedPlayer
from breakout_pilot import Config,JEPA,recalibrate_bn,sigreg,windows
from selfsupervised_breakout import pad_visual

def batch(game,episodes,index,selected,W):
    """Frames (B,W,70,70,3), JEPA action input (B,W-1,1,6) in the game's encoding, action ids (B,W-1)."""
    frames=[];ids=[]
    for j in selected:
        i,s=index[j];e=episodes[i];frames.append(e['frames'][s:s+W]);ids.append(e['actions'][s:s+W-1])
    ids=np.stack(ids);return torch.from_numpy(np.stack(frames)),torch.from_numpy(game.action_vector(ids)).unsqueeze(-2),torch.from_numpy(ids.astype(np.int64))

def inverse_losses(inv,z,pred,ids,H):
    """Infer the recorded input action id from adjacent real latents, and from adjacent predicted latents."""
    real=F.cross_entropy(inv(torch.cat([z[:,:-1],z[:,1:]],-1)).flatten(0,1),ids.flatten())
    previous=torch.cat([z[:,H-1:H],pred[:,:-1]],1)
    imagined=F.cross_entropy(inv(torch.cat([previous,pred],-1)).flatten(0,1),ids[:,H-1:].flatten())
    return real,imagined

@torch.no_grad()
def metrics(game,model,episodes,seed=99):
    data=pad_visual(episodes);idx=windows(data,model.W);rng=np.random.default_rng(seed);chosen=rng.choice(len(idx),min(128,len(idx)),replace=False);error=[];persistence=[];shuffled=[];zs=[]
    for i in range(0,len(chosen),8):
        f,a,_=batch(game,data,idx,chosen[i:i+8],model.W);r=model(f,a)
        error.append(F.mse_loss(r['zhat'],r['z_target']).item());persistence.append(F.mse_loss(r['z'][:,2:3].expand_as(r['zhat']),r['z_target']).item());shuffled.append(F.mse_loss(model.predictor(r['z'][:,:3],model.action_codes(a.roll(1,0))),r['z_target']).item());zs.append(r['z_target'].flatten(0,1))
    eig=torch.linalg.eigvalsh(torch.cov(torch.cat(zs).T)).clamp_min(0)
    return dict(prediction_mse=float(np.mean(error)),persistence_mse=float(np.mean(persistence)),shuffled_action_mse=float(np.mean(shuffled)),effective_rank=float(eig.sum().square()/(eig.square().sum()+1e-12)))

OFFSETS=dict(breakout=0,freeway=10000,space_invaders=20000,mario=30000)

def collect(gname,seed,count,cap,noise=.3):
    """Half random episodes, half scripted with `noise` random actions; frames and actions only are kept
    for training (reward/terminal recorded for the archive, never used in a loss)."""
    rng=np.random.default_rng(seed);game=G.make(gname);episodes=[]
    for i in range(count):
        game.reset(seed+i);player=ScriptedPlayer();player.start(game);frames=[game.rgb()];acts=[];rewards=[];done=False
        for t in range(cap):
            a=int(rng.choice(game.actions)) if i%2==0 or rng.random()<noise else player.act(game,t,rng)
            r,done=game.step(a);acts.append(a);rewards.append(r);frames.append(game.rgb())
            if done:break
        episodes.append(dict(frames=np.array(frames),actions=np.array(acts),reward=np.array(rewards),seed=seed+i,truncated=not done))
    return episodes

def demonstrations(gname,cap,limit=4):
    """Scripted rollouts from seeds 30000+, one per distinct reset frame, up to `limit`; same rule as Breakout."""
    game=G.make(gname);refs=[];seen=set()
    for seed in range(30000,30100):
        game.reset(seed);first=game.rgb();key=first.tobytes()
        if key in seen:continue
        seen.add(key);player=ScriptedPlayer();player.start(game);frames=[first];actions=[];rng=np.random.default_rng(seed)
        for t in range(cap):
            a=player.act(game,t,rng);_,done=game.step(a);actions.append(a);frames.append(game.rgb())
            if done:break
        refs.append(dict(seed=seed,frames=np.array(frames),actions=np.array(actions),steps=len(actions)))
        if len(refs)==limit:break
    return refs

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--game',required=True);ap.add_argument('--out',required=True);ap.add_argument('--updates',type=int,default=3600);ap.add_argument('--warm',type=int,default=600);ap.add_argument('--episodes',type=int,default=96);ap.add_argument('--seed',type=int,default=48);args=ap.parse_args()
    out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    cap=G.CAPS[args.game];base=1000+OFFSETS[args.game]
    cfg=Config();cfg.data.frame_size=70;cfg.data.frame_skip=1;cfg.model.action_frames=1;cfg.model.grad_checkpointing=False
    game=G.make(args.game);m=JEPA(cfg,stop_grad_target=True);inv=nn.Sequential(nn.Linear(384,192),nn.GELU(),nn.Linear(192,len(game.actions)))
    sources=[Path(__file__),ROOT/'benchmark/games.py',ROOT/'benchmark/players.py',ROOT/'aqmario/model.py',ROOT/'aqmario/losses.py',ROOT/'aqmario/config.py',ROOT/'blog_experiments/breakout_pilot.py',ROOT/'blog_experiments/selfsupervised_breakout.py']
    protocol=dict(game=args.game,updates=args.updates,lr_schedule=f'3e-4 for {args.warm} updates then 1e-4',batch_size=8,history=3,horizon=5,frame_size=70,objective='prediction MSE + .1 SIGReg(64 projections) + .2 inverse-action CE on real and predicted adjacent latents',labels='frames and recorded input actions only; reward/termination/position never enter a loss',action_encoding='one-hot id in six slots for MinAtar; six controller button bits for Mario',
        collection=dict(train_seeds=[base,base+args.episodes-1],validation_seeds=[base+2000,base+2015],cap=cap,policy='even episodes uniform random; odd episodes scripted with 30% random actions'),demonstrations='scripted rollouts from seeds 30000+, one per distinct reset frame, up to four',training_seed=args.seed,
        limits=['from-scratch single seed','demonstration-guided control at evaluation','MinAtar 70px composite / Mario 70px nearest-neighbour downsample'],sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},params=m.param_report())
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    t0=time.time();train=collect(args.game,base,args.episodes,cap);val=collect(args.game,base+2000,16,cap);print('collected',sum(len(e['actions']) for e in train),'train transitions in',round(time.time()-t0),'s',flush=True)
    for split,eps in [('train',train),('validation',val)]:np.savez_compressed(out/f'{split}.npz',**{f'{i}_{k}':v for i,e in enumerate(eps) for k,v in e.items()})
    refs=demonstrations(args.game,cap);np.savez_compressed(out/'demonstrations.npz',**{f'{i}_{k}':v for i,r in enumerate(refs) for k,v in r.items()});print('demonstrations',[(r['seed'],r['steps']) for r in refs],flush=True)
    data=pad_visual(train);idx=windows(data,m.W);m.eval();before=metrics(game,m,val);m.train()
    params=list(m.parameters())+list(inv.parameters());opt=torch.optim.AdamW(params,lr=3e-4);losses=[];start=time.time()
    for step in range(args.updates):
        if step==args.warm:
            for g in opt.param_groups:g['lr']=1e-4
        f,a,ids=batch(game,data,idx,rng.choice(len(idx),8),m.W);r=m(f,a);pred=F.mse_loss(r['zhat'],r['z_target']);reg=torch.stack([sigreg(r['z'][:,i],n_proj=64) for i in range(m.W)]).mean();ir,ip=inverse_losses(inv,r['z'],r['zhat'],ids,m.H)
        loss=pred+.1*reg+.2*(ir+ip);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,1);opt.step();assert torch.isfinite(loss)
        losses.append(dict(step=step+1,pred=pred.item(),sigreg=reg.item(),inverse_real=ir.item(),inverse_predicted=ip.item()))
        if (step+1)%200==0:print(args.game,step+1,'loss',round(loss.item(),4),'pred',round(pred.item(),4),'seconds',round(time.time()-start),flush=True)
    seconds=time.time()-start;recalibrate_bn(m,[batch(game,data,idx,rng.choice(len(idx),8),m.W)[0] for _ in range(40)],max_batches=40);m.eval();after=metrics(game,m,val)
    torch.save(dict(model=m.state_dict(),inverse_head=inv.state_dict(),protocol=protocol),out/'checkpoint.pt')
    (out/'results.json').write_text(json.dumps(dict(before=before,after=after,training_seconds=seconds,training_windows=len(idx),training_transitions=sum(len(e['actions']) for e in train),demonstrations=[dict(seed=r['seed'],steps=r['steps']) for r in refs],losses=losses),indent=2))
    print('complete',out,'before',before,'after',after,'seconds',round(seconds),flush=True)
if __name__=='__main__':main()
