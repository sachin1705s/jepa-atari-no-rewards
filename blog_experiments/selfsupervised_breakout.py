"""Frames/actions-only JEPA continuation and demonstration image-goal planning.
No reward, termination or position labels enter model losses or plan scoring.
Environment reward/termination are used only to report/stop evaluation episodes.
"""
import hashlib,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from breakout_pilot import ROOT,Config,JEPA,ACTIONS,action_tensor,env_for,render,tracking_action,windows,batch,recalibrate_bn,sigreg


def load_visual_episodes(path):
    with np.load(path) as z:
        ids=sorted(int(k[:-5]) for k in z.files if k.endswith('_seed'))
        return [dict(frames=z[f'{i}_frames'],actions=z[f'{i}_actions']) for i in ids]


def pad_visual(episodes,H=3):
    return [dict(frames=np.concatenate([np.repeat(e['frames'][:1],H-1,0),e['frames']]),actions=np.concatenate([np.zeros(H-1,dtype=int),e['actions']])) for e in episodes]


def inverse_losses(inv,z,pred,actions,H):
    # Commands are already recorded JEPA inputs; infer them from adjacent embeddings.
    target=actions[:,:,0].argmax(-1)
    real=F.cross_entropy(inv(torch.cat([z[:,:-1],z[:,1:]],-1)).flatten(0,1),target.flatten())
    previous=torch.cat([z[:,H-1:H],pred[:,:-1]],1)
    imagined=F.cross_entropy(inv(torch.cat([previous,pred],-1)).flatten(0,1),target[:,H-1:].flatten())
    return real,imagined


def goal_cost(predicted,target):
    return (predicted-target[None]).square().mean((1,2))


def demonstrations():
    refs=[];seen=set()
    for seed in range(30000,30100):
        e=env_for(seed);first=render(e.state());key=first.tobytes()
        if key in seen:continue
        seen.add(key);frames=[first];actions=[]
        for _ in range(150):
            a=tracking_action(e.state());_,done=e.act(a);actions.append(a);frames.append(render(e.state()))
            assert not done,'Scripted demonstration failed'
        refs.append(dict(seed=seed,frames=np.array(frames),actions=np.array(actions)))
        if len(refs)==2:break
    assert len(refs)==2
    return refs


@torch.no_grad()
def reference_latents(model,refs):
    return [torch.cat([model.encoder(torch.from_numpy(r['frames'][i:i+32])) for i in range(0,len(r['frames']),32)]) for r in refs]


@torch.no_grad()
def play_goal(model,refs,rz,seed,policy,cap=100):
    e=env_for(seed);rng=np.random.default_rng(seed);frames=[render(e.state())];actions=[];total=0;start=time.time()
    # Choose demonstration by observed reset image only. Both reset layouts are known.
    ref=int(np.argmin([np.mean((r['frames'][0].astype(float)-frames[0])**2) for r in refs]));progress=0;decisions=[]
    for t in range(cap):
        hist=([frames[0]]*3+frames)[-3:];past=([0]*2+actions)[-2:]
        z=model.encoder(torch.from_numpy(np.stack(hist)[None]))
        lo=max(0,progress-2);hi=min(len(rz[ref])-5,progress+11)
        progress=lo+int((rz[ref][lo:hi]-z[0,-1]).square().mean(1).argmin())
        if policy=='retrieval':a=int(refs[ref]['actions'][progress])
        elif policy=='random':a=int(rng.choice(ACTIONS))
        elif policy=='tracking':a=tracking_action(e.state())
        else:
            candidates=rng.choice(ACTIONS,(24,5));candidates[:3]=ACTIONS[:,None]
            seq=np.concatenate([np.tile(past,(24,1)),candidates],1)
            pred=model.predictor(z.expand(24,-1,-1),model.action_codes(action_tensor(seq)))
            target=rz[ref][progress+1:progress+6]
            a=int(candidates[goal_cost(pred,target).argmin().item(),0])
        reward,done=e.act(a);total+=reward;actions.append(a);frames.append(render(e.state()));decisions.append(progress)
        if done:break
    return dict(seed=seed,policy=policy,return_=total,steps=len(actions),terminated=bool(done),truncated=not done,seconds=time.time()-start,reference=ref,reference_positions=decisions),np.array(frames),np.array(actions)


@torch.no_grad()
def metrics(model,episodes,seed=99):
    data=pad_visual(episodes);idx=windows(data,model.W);rng=np.random.default_rng(seed);chosen=rng.choice(len(idx),min(128,len(idx)),replace=False);error=[];persistence=[];shuffled=[];zs=[]
    for i in range(0,len(chosen),8):
        f,a=batch(data,idx,chosen[i:i+8],model.W);r=model(f,a)
        error.append(F.mse_loss(r['zhat'],r['z_target']).item());persistence.append(F.mse_loss(r['z'][:,2:3].expand_as(r['zhat']),r['z_target']).item());shuffled.append(F.mse_loss(model.predictor(r['z'][:,:3],model.action_codes(a.roll(1,0))),r['z_target']).item());zs.append(r['z_target'].flatten(0,1))
    eig=torch.linalg.eigvalsh(torch.cov(torch.cat(zs).T)).clamp_min(0)
    return dict(prediction_mse=float(np.mean(error)),persistence_mse=float(np.mean(persistence)),shuffled_action_mse=float(np.mean(shuffled)),effective_rank=float(eig.sum().square()/(eig.square().sum()+1e-12)))


def main():
    out=ROOT/'blog_experiments/runs/breakout_selfsupervised_v1';out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(48);rng=np.random.default_rng(48)
    source=ROOT/'blog_experiments/runs/breakout_continue_v1';parent=source/'checkpoint.pt';saved=torch.load(parent,weights_only=False,map_location='cpu')
    cfg=Config();cfg.data.frame_size=70;cfg.data.frame_skip=1;cfg.model.action_frames=1;cfg.model.grad_checkpointing=False
    m=JEPA(cfg,stop_grad_target=True);m.load_state_dict(saved['model']);old=JEPA(cfg,stop_grad_target=True);old.load_state_dict(saved['model']);old.eval()
    inv=nn.Sequential(nn.Linear(384,192),nn.GELU(),nn.Linear(192,6))
    train=load_visual_episodes(source/'train.npz');val=load_visual_episodes(source/'validation.npz');data=pad_visual(train);idx=windows(data,m.W)
    protocol=dict(additional_steps=1200,total_world_model_updates=3600,parent=str(parent.relative_to(ROOT)),training_seed=48,lr=.0001,batch_size=8,objective='prediction MSE + .1 SIGReg + .2 inverse-action CE(real adjacent latents) + .2 inverse-action CE(predicted adjacent latents)',labels='ONLY recorded input actions for inverse loss; no reward/death/position targets',model='existing visual JEPA with explicit self-supervised inverse-action auxiliary loss',controller='24-plan latent image-goal distance; no reward/death head; nearest reference image in [-2,+10] neighborhood then next five images as goals',goal_source='two 150-step scripted ball-following demonstrations, matched by visible reset image; demonstration-guided, not task-free autonomous skill discovery',evaluation_seeds=list(range(31000,31020)),legacy_seeds=[8000,8001,8002],episode_cap=100,training_source=str(source.relative_to(ROOT)),limitations=['two known reset layouts','same model and data family, one training seed','inverse-action loss is a modification of plain JEPA','demonstration-guided control'],sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [__import__('pathlib').Path(__file__),ROOT/'blog_experiments/breakout_pilot.py',ROOT/'aqmario/config.py',ROOT/'aqmario/model.py',ROOT/'aqmario/losses.py',parent,source/'train.npz',source/'validation.npz']})
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2));refs=demonstrations()
    np.savez_compressed(out/'demonstrations.npz',**{f'{i}_{k}':v for i,r in enumerate(refs) for k,v in r.items()})
    # Save label-free training archive to make the actual training inputs inspectable.
    np.savez_compressed(out/'training_visual_only.npz',**{f'{i}_{k}':v for i,e in enumerate(train) for k,v in e.items()})
    m.eval();before=metrics(m,val);m.train();opt=torch.optim.AdamW(list(m.parameters())+list(inv.parameters()),lr=.0001);losses=[];start=time.time()
    for step in range(1200):
        f,a=batch(data,idx,rng.choice(len(idx),8),m.W);r=m(f,a);pred=F.mse_loss(r['zhat'],r['z_target']);reg=torch.stack([sigreg(r['z'][:,i],n_proj=64) for i in range(m.W)]).mean();ir,ip=inverse_losses(inv,r['z'],r['zhat'],a,m.H)
        loss=pred+.1*reg+.2*(ir+ip);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(list(m.parameters())+list(inv.parameters()),1);opt.step();assert torch.isfinite(loss)
        losses.append(dict(step=step+1,pred=pred.item(),sigreg=reg.item(),inverse_real=ir.item(),inverse_predicted=ip.item()))
        if (step+1)%100==0:print('self-supervised',step+1,'loss',round(loss.item(),4),'seconds',round(time.time()-start,1),flush=True)
    seconds=time.time()-start;recalibrate_bn(m,[batch(data,idx,rng.choice(len(idx),8),m.W)[0] for _ in range(40)],max_batches=40);m.eval();after=metrics(m,val)
    torch.save(dict(model=m.state_dict(),inverse_head=inv.state_dict(),optimizer=opt.state_dict(),protocol=protocol),out/'checkpoint.pt')
    rz=reference_latents(m,refs);oldrz=reference_latents(old,refs);rows=[]
    for name,model,emb in [('random',m,rz),('tracking',m,rz),('retrieval',m,rz),('previous_goal_jepa',old,oldrz),('goal_jepa',m,rz)]:
        rr=[]
        for seed in protocol['legacy_seeds']+protocol['evaluation_seeds']:
            row,f,a=play_goal(model,refs,emb,seed,name);rows.append(row);rr.append(row['return_']);np.savez_compressed(out/f'{name}_{seed}.npz',frames=f,actions=a)
        print(name,rr,flush=True)
    result=dict(before=before,after=after,training_seconds=seconds,evaluations=rows,losses=losses)
    (out/'results.json').write_text(json.dumps(result,indent=2));print('completed',out,flush=True)
if __name__=='__main__':main()
