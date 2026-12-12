"""Small CPU visual-JEPA pilot. Separate from frozen research experiments.
Run from repo root: .venv/bin/python blog_experiments/breakout_pilot.py
"""
import argparse, hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tmp/deadline-minatar')]
from minatar import Environment
from aqmario.config import Config
from aqmario.model import JEPA, recalibrate_bn
from aqmario.losses import sigreg

# RGB compositing, with the environment's motion trail explicitly retained.
COLORS=np.array([[40,210,90],[255,255,255],[65,90,170],[240,100,40]],np.uint8)
ACTIONS=np.array([0,1,3])  # MinAtar noop, left, right; NOT Mario button bits.

def render(state,size=70):
    rgb=np.zeros((10,10,3),np.uint8)
    for channel in [3,2,0,1]:rgb[state[:,:,channel]]=COLORS[channel]
    indices=np.arange(size)*10//size
    return rgb[indices[:,None],indices[None,:]]

def action_tensor(ids):
    # One-hot MinAtar action IDs use the existing six-input MLP, one env step.
    return F.one_hot(torch.as_tensor(ids,dtype=torch.long),6).float().unsqueeze(-2)

def env_for(seed):
    e=Environment('breakout',sticky_action_prob=0);e.seed(seed);e.reset();return e

def tracking_action(state):
    # Observable-channel baseline, no hidden simulator fields.
    ball=np.argwhere(state[:,:,1])[0,1];paddle=np.argwhere(state[:,:,0])[0,1]
    return 1 if ball<paddle else 3 if ball>paddle else 0

def collect(seed,count,cap):
    rng=np.random.default_rng(seed);episodes=[]
    for i in range(count):
        e=env_for(seed+i);frames=[render(e.state())];acts=[];rewards=[];ends=[]
        for t in range(cap):
            # Half random episodes, half noisy image-based ball tracking.
            a=int(rng.choice(ACTIONS)) if i%2==0 or rng.random()<.3 else tracking_action(e.state())
            reward,done=e.act(a)
            acts.append(a);rewards.append(reward);ends.append(done);frames.append(render(e.state()))
            if done:break
        episodes.append(dict(frames=np.array(frames),actions=np.array(acts),reward=np.array(rewards),terminal=np.array(ends),seed=seed+i,truncated=not done))
    return episodes

def windows(episodes,W):
    return [(i,s) for i,e in enumerate(episodes) for s in range(len(e['frames'])-W+1)]

def batch(episodes,index,selected,W):
    frames=[];actions=[]
    for j in selected:
        i,s=index[j];e=episodes[i]
        frames.append(e['frames'][s:s+W]);actions.append(e['actions'][s:s+W-1])
    return torch.from_numpy(np.stack(frames)),action_tensor(np.stack(actions))

@torch.no_grad()
def predict_metrics(model,episodes,rng):
    idx=windows(episodes,model.W);chosen=rng.choice(len(idx),min(64,len(idx)),replace=False)
    error=[];persist=[];shuffle=[];zs=[]
    for start in range(0,len(chosen),8):
        f,a=batch(episodes,idx,chosen[start:start+8],model.W);z=model.encoder(f)
        pred=model.predictor(z[:,:model.H],model.action_codes(a));target=z[:,model.H:]
        shuffled=a.roll(1,0)
        bad=model.predictor(z[:,:model.H],model.action_codes(shuffled))
        error.append((pred-target).square().mean().item());persist.append((z[:,model.H-1,None]-target).square().mean().item());shuffle.append((bad-target).square().mean().item());zs.append(target.flatten(0,1))
    z=torch.cat(zs);eigen=torch.linalg.eigvalsh(torch.cov(z.T)).clamp_min(0)
    return dict(prediction_mse=float(np.mean(error)),persistence_mse=float(np.mean(persist)),shuffled_action_mse=float(np.mean(shuffle)),effective_rank=float(eigen.sum().square()/(eigen.square().sum()+1e-12)))

@torch.no_grad()
def play(model,head,seed,policy,cap):
    e=env_for(seed);rng=np.random.default_rng(seed);frames=[render(e.state())];acts=[];total=0;start=time.time();decisions=0;done=False
    for t in range(cap):
        if policy=='random':a=int(rng.choice(ACTIONS))
        elif policy=='tracking':a=tracking_action(e.state())
        else:
            # Repeat initial frame for missing history; padding actions are no-op.
            hist=([frames[0]]*model.H+frames)[-model.H:]
            past=([0]*(model.H-1)+acts)[-(model.H-1):]
            candidates=rng.choice(ACTIONS,(24,model.P))
            candidates[:3]=ACTIONS[:,None]
            seq=np.concatenate([np.tile(past,(len(candidates),1)),candidates],1)
            z=model.encoder(torch.from_numpy(np.stack(hist)[None]))
            imagined=model.predictor(z.expand(len(candidates),-1,-1),model.action_codes(action_tensor(seq)))
            logits=head(imagined);rewards=torch.sigmoid(logits[:,:,0]);death=torch.sigmoid(logits[:,:,1])
            survival=torch.cumprod(1-death,1)
            score=(rewards*survival).sum(1)-2*(1-survival[:,-1])
            a=int(candidates[score.argmax().item(),0]);decisions+=1
        reward,done=e.act(a);total+=reward;acts.append(a);frames.append(render(e.state()))
        if done:break
    return dict(seed=seed,policy=policy,return_=total,steps=len(acts),terminated=bool(done),truncated=not done,seconds=time.time()-start,planning_decisions=decisions),np.stack(frames),np.array(acts)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=60);ap.add_argument('--out',default='blog_experiments/runs/breakout_pilot_v1');args=ap.parse_args()
    out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(42);rng=np.random.default_rng(42)
    cfg=Config();cfg.data.frame_size=70;cfg.data.frame_skip=1;cfg.model.action_frames=1;cfg.model.grad_checkpointing=False
    model=JEPA(cfg,stop_grad_target=True);head=nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.Linear(64,2))
    protocol=dict(seed=42,steps=args.steps,batch_size=8,lr=.0003,frame_size=70,history=3,horizon=5,frame_skip=1,action_encoding='one-hot IDs 0=noop, 1=left, 3=right in six slots',trail=True,sticky_action_prob=0,encoder='existing ViT-Tiny patch14, 12 layers, reduced image resolution',predictor='existing 6-layer AdaLN predictor, 192 latent',stop_gradient=True,ema=False,inverse_dynamics=False,mario_auxiliary_labels=False,sigreg_weight=.1,sigreg_projections=64,head='frozen-encoder reward/terminal classification, trained separately on observed transitions',planner='24 sampled 5-step plans, 3 constant plans included; sum predicted reward times survival - 2*death probability; replan every step',train_seeds=[1000,1095],validation_seeds=[3000,3015],evaluation_seeds=[8000,8001,8002],episode_cap=100,warning='single-seed CPU plumbing pilot, not a converged model or independent task-layout generalization',params=model.param_report(),sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'aqmario/model.py',ROOT/'aqmario/losses.py',ROOT/'tmp/deadline-minatar/minatar/environments/breakout.py']})
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    train=collect(1000,96,100);val=collect(3000,16,100)
    for split,episodes in [('train',train),('validation',val)]:
        # Episode-indexed archive preserves resets and rewards without Mario fields.
        np.savez_compressed(out/f'{split}.npz',**{f'{i}_{k}':v for i,e in enumerate(episodes) for k,v in e.items()})
    idx=windows(train,model.W);opt=torch.optim.AdamW(model.parameters(),lr=.0003)
    print('data',len(idx),'training windows',flush=True)
    model.eval();before=predict_metrics(model,val,np.random.default_rng(9));model.train();losses=[];start=time.time()
    for step in range(args.steps):
        f,a=batch(train,idx,rng.choice(len(idx),8),model.W);res=model(f,a)
        pred=F.mse_loss(res['zhat'],res['z_target'])
        reg=torch.stack([sigreg(res['z'][:,i],n_proj=64) for i in range(model.W)]).mean()
        loss=pred+.1*reg;opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        assert torch.isfinite(loss)
        losses.append(dict(step=step+1,pred=pred.item(),sigreg=reg.item()))
        if step%10==0:print('train',step+1,round(loss.item(),4),'elapsed',round(time.time()-start,1),flush=True)
    training_seconds=time.time()-start
    calibrate=[batch(train,idx,rng.choice(len(idx),8),model.W)[0] for _ in range(12)]
    recalibrate_bn(model,calibrate,max_batches=12);model.eval()
    after=predict_metrics(model,val,np.random.default_rng(9))
    # Fit reward head only on TRAIN observed target latents. Encoder stays frozen.
    allz=[];targets=[]
    with torch.no_grad():
        for e in train:
            for s in range(0,len(e['actions']),32):
                allz.append(model.encoder(torch.from_numpy(e['frames'][s+1:s+33])).detach())
                targets.append(torch.tensor(np.stack([e['reward'][s:s+32],e['terminal'][s:s+32]],1),dtype=torch.float32))
    z=torch.cat(allz);target=torch.cat(targets);hop=torch.optim.AdamW(head.parameters(),lr=.001)
    # Unweighted BCE preserves the empirical event prior (no rebalanced probabilities).
    for step in range(250):
        ix=torch.from_numpy(rng.integers(len(z),size=128));loss=F.binary_cross_entropy_with_logits(head(z[ix]),target[ix]);hop.zero_grad();loss.backward();hop.step()
    head.eval()
    torch.save(dict(model=model.state_dict(),head=head.state_dict(),protocol=protocol),out/'checkpoint.pt')
    rows=[]
    for policy in ['random','tracking','jepa']:
        for seed in protocol['evaluation_seeds']:
            row,frames,actions=play(model,head,seed,policy,100);rows.append(row)
            np.savez_compressed(out/f'{policy}_{seed}.npz',frames=frames,actions=actions)
            print(row,flush=True)
    result=dict(before=before,after=after,training_seconds=training_seconds,training_transitions=len(z),training_positive_rewards=int(target[:,0].sum()),training_terminals=int(target[:,1].sum()),evaluations=rows,losses=losses)
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['losses','evaluations']},indent=2),flush=True)

if __name__=='__main__':main()
