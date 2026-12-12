"""Continue the visual JEPA on richer rallies; compare frozen scoring heads."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from breakout_pilot import (ROOT, ACTIONS, env_for, render, tracking_action,
    Config, JEPA, recalibrate_bn, sigreg, windows, batch, predict_metrics, play)


def collect_rallies(seed,count,cap):
    rng=np.random.default_rng(seed);episodes=[]
    # Retain mistakes alongside successful rallies; probabilities fixed before training.
    noise_levels=[1.,.3,.1,.03,0.]
    for i in range(count):
        e=env_for(seed+i);frames=[render(e.state())];acts=[];rewards=[];ends=[]
        noise=noise_levels[i%len(noise_levels)]
        for t in range(cap):
            a=int(rng.choice(ACTIONS)) if rng.random()<noise else tracking_action(e.state())
            r,done=e.act(a);acts.append(a);rewards.append(r);ends.append(done);frames.append(render(e.state()))
            if done:break
        episodes.append(dict(frames=np.array(frames),actions=np.array(acts),reward=np.array(rewards),terminal=np.array(ends),seed=seed+i,truncated=not done,noise=noise))
    return episodes


def padded(episodes,H):
    result=[]
    for e in episodes:
        d=e.copy();d['frames']=np.concatenate([np.repeat(e['frames'][:1],H-1,axis=0),e['frames']])
        for k in ['actions','reward','terminal']:d[k]=np.concatenate([np.zeros(H-1,dtype=e[k].dtype),e[k]])
        result.append(d)
    return result


def load_episodes(path):
    with np.load(path) as z:
        return [{k:z[f'{i}_{k}'] for k in ['frames','actions','reward','terminal','seed','truncated']} for i in range(len([k for k in z.files if k.endswith('_seed')]))]


@torch.no_grad()
def head_data(model,episodes,rng,limit=1024):
    data=padded(episodes,model.H);idx=windows(data,model.W)
    chosen=rng.choice(len(idx),min(limit,len(idx)),replace=False)
    real=[];imagined=[];targets=[]
    for s in range(0,len(chosen),16):
        js=chosen[s:s+16];f,a=batch(data,idx,js,model.W);res=model(f,a)
        real.append(res['z_target'].flatten(0,1));imagined.append(res['zhat'].flatten(0,1))
        y=[]
        for j in js:
            i,t=idx[j];e=data[i];lo=t+model.H-1;hi=t+model.W-1
            y.append(np.stack([e['reward'][lo:hi],e['terminal'][lo:hi]],1))
        targets.append(torch.tensor(np.stack(y),dtype=torch.float32).flatten(0,1))
    return torch.cat(real),torch.cat(imagined),torch.cat(targets)


def train_head(z,y,seed):
    torch.manual_seed(seed);head=nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.Linear(64,2))
    opt=torch.optim.AdamW(head.parameters(),lr=.001);rng=np.random.default_rng(seed)
    for _ in range(800):
        ix=torch.from_numpy(rng.integers(len(z),size=128));loss=F.binary_cross_entropy_with_logits(head(z[ix]),y[ix]);opt.zero_grad();loss.backward();opt.step()
    return head.eval()


@torch.no_grad()
def head_metrics(head,real,imagined,y):
    result={}
    for name,z in [('real',real),('predicted',imagined)]:
        prob=head(z).sigmoid();result[name]={}
        for i,label in enumerate(['reward','terminal']):
            result[name][label]=dict(brier=float((prob[:,i]-y[:,i]).square().mean()),positive_count=int(y[:,i].sum()),positive_mean=float(prob[y[:,i]>0,i].mean()) if y[:,i].any() else None,negative_mean=float(prob[y[:,i]==0,i].mean()))
    return result


def evaluate(model,head,seeds,name,out,cap=100):
    rows=[]
    for seed in seeds:
        policy=name if name in ['random','tracking'] else 'jepa'
        row,f,a=play(model,head,seed,policy,cap);row['policy']=name
        np.savez_compressed(out/f'{name}_{seed}.npz',frames=f,actions=a)
        rows.append(row)
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=1800);ap.add_argument('--out',default='blog_experiments/runs/breakout_continue_v1');args=ap.parse_args()
    out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(43);rng=np.random.default_rng(43)
    parent=ROOT/'blog_experiments/runs/breakout_pilot_600_v1/checkpoint.pt'
    saved=torch.load(parent,weights_only=False,map_location='cpu')
    cfg=Config();cfg.data.frame_size=70;cfg.data.frame_skip=1;cfg.model.action_frames=1;cfg.model.grad_checkpointing=False
    model=JEPA(cfg,stop_grad_target=True);model.load_state_dict(saved['model'])
    oldmodel=JEPA(cfg,stop_grad_target=True);oldmodel.load_state_dict(saved['model']);oldmodel.eval()
    oldhead=nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.Linear(64,2));oldhead.load_state_dict(saved['head']);oldhead.eval()
    protocol=dict(parent=str(parent.relative_to(ROOT)),additional_steps=args.steps,total_steps=600+args.steps,optimizer='fresh AdamW state (parent had no optimizer checkpoint)',lr=.0001,batch_size=8,train_seed=43,collection_noise=[1,.3,.1,.03,0],new_train_seeds=[10000,10159],validation_seeds=[20000,20019],dev_seeds=list(range(21000,21008)),evaluation_seeds=list(range(22000,22020)),legacy_seeds=[8000,8001,8002],episode_cap=100,collection_cap=150,start_padding='H-1 repeated initial frames and no-op actions, matching deployment',head_variants=['real_only','real_and_predicted'],head_selection='highest mean development return, then mean survival steps; real_only wins exact tie; final evaluation unused for selection',retained='70px RGB with trail, 3 history/5 future, 9.68M JEPA, stop-gradient, per-position SIGReg .1/64 projections, no hidden simulator input, unchanged 24-plan controller',limitations=['single training seed','few reset layouts; seed splits are not unseen-layout generalization','more data, reset padding and training duration change together'],sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'blog_experiments/breakout_pilot.py',ROOT/'aqmario/config.py',ROOT/'aqmario/model.py',ROOT/'aqmario/losses.py',parent]})
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    train=load_episodes(ROOT/'blog_experiments/runs/breakout_pilot_600_v1/train.npz')+collect_rallies(10000,160,150)
    val=collect_rallies(20000,20,150)
    for split,episodes in [('train',train),('validation',val)]:np.savez_compressed(out/f'{split}.npz',**{f'{i}_{k}':v for i,e in enumerate(episodes) for k,v in e.items()})
    data=padded(train,model.H);idx=windows(data,model.W);transitions=sum(len(e['actions']) for e in train)
    print('training transitions',transitions,'windows',len(idx),flush=True)
    model.eval();before=predict_metrics(model,padded(val,model.H),np.random.default_rng(99));model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=.0001);losses=[];start=time.time()
    for step in range(args.steps):
        f,a=batch(data,idx,rng.choice(len(idx),8),model.W);res=model(f,a)
        pred=F.mse_loss(res['zhat'],res['z_target']);reg=torch.stack([sigreg(res['z'][:,i],n_proj=64) for i in range(model.W)]).mean();loss=pred+.1*reg
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();assert torch.isfinite(loss)
        losses.append(dict(step=step+1,pred=pred.item(),sigreg=reg.item()))
        if (step+1)%100==0:
            print('update',step+1,'loss',round(loss.item(),4),'seconds',round(time.time()-start,1),flush=True)
        if (step+1)%600==0:torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),additional_steps=step+1),out/f'training_step{step+1}.pt')
    seconds=time.time()-start
    recalibrate_bn(model,[batch(data,idx,rng.choice(len(idx),8),model.W)[0] for _ in range(40)],max_batches=40);model.eval()
    after=predict_metrics(model,padded(val,model.H),np.random.default_rng(99))
    print('prediction',after,flush=True)
    real,imagined,y=head_data(model,train,np.random.default_rng(44));vreal,vpred,vy=head_data(model,val,np.random.default_rng(45),256)
    heads={'real_only':train_head(real,y,46),'real_and_predicted':train_head(torch.cat([real,imagined]),torch.cat([y,y]),46)}
    diagnostics={name:head_metrics(h,vreal,vpred,vy) for name,h in heads.items()}
    development={name:evaluate(model,h,protocol['dev_seeds'],'dev_'+name,out) for name,h in heads.items()}
    selected=max(heads,key=lambda name:(np.mean([r['return_'] for r in development[name]]),np.mean([r['steps'] for r in development[name]])))
    print('selected',selected,{name:[r['return_'] for r in rs] for name,rs in development.items()},flush=True)
    (out/'selection.json').write_text(json.dumps(dict(selected=selected,development=development,diagnostics=diagnostics),indent=2))
    torch.save(dict(model=model.state_dict(),head=heads[selected].state_dict(),all_heads={k:h.state_dict() for k,h in heads.items()},optimizer=opt.state_dict(),protocol=protocol,selected=selected),out/'checkpoint.pt')
    rows=[];seeds=protocol['legacy_seeds']+protocol['evaluation_seeds']
    for name,m,h in [('random',model,heads[selected]),('tracking',model,heads[selected]),('previous_jepa',oldmodel,oldhead),('jepa',model,heads[selected])]:
        rr=evaluate(m,h,seeds,name,out);rows+=rr;print(name,'returns',[r['return_'] for r in rr],flush=True)
    result=dict(before=before,after=after,training_seconds=seconds,training_transitions=transitions,training_positive_rewards=int(sum(e['reward'].sum() for e in train)),training_terminals=int(sum(e['terminal'].sum() for e in train)),selected_head=selected,development=development,head_diagnostics=diagnostics,evaluations=rows,losses=losses)
    (out/'results.json').write_text(json.dumps(result,indent=2));print('complete',out,flush=True)

if __name__=='__main__':main()
