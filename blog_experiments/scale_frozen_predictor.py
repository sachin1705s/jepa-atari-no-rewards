"""Bounded 2x2 predictor scaling: cache coverage x update count, fixed encoder/planner."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from breakout_pilot import ROOT,Config,JEPA,windows,action_tensor,env_for,render
from selfsupervised_breakout import pad_visual,reference_latents,metrics,load_visual_episodes
from continue_breakout import collect_rallies
from test_demo_seeded_planner import play

OUT=ROOT/'blog_experiments/runs/predictor_scaling_v1'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def layout(frame):return hashlib.sha256(frame.tobytes()).hexdigest()[:8]
def make_model(saved):
    cfg=Config();cfg.data.frame_size=70;cfg.data.frame_skip=1;cfg.model.action_frames=1;cfg.model.grad_checkpointing=False
    m=JEPA(cfg,stop_grad_target=True);m.load_state_dict(saved['model']);m.eval()
    for p in m.encoder.parameters():p.requires_grad_(False)
    return m

@torch.no_grad()
def cache_windows(model,episodes,selected):
    data=pad_visual(episodes);zs=[];aa=[];encoded={}
    for i,t in selected:
        if i not in encoded:
            frames=data[i]['frames'];encoded[i]=torch.cat([model.encoder(torch.from_numpy(frames[j:j+32])) for j in range(0,len(frames),32)])
        zs.append(encoded[i][t:t+model.W]);aa.append(data[i]['actions'][t:t+model.W-1])
    return torch.stack(zs),action_tensor(np.stack(aa))

def main():
    OUT.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(61)
    parent=ROOT/'blog_experiments/runs/breakout_frozen_predictor_v1/checkpoint.pt'
    cache=parent.parent/'latent_training_inputs.npz';reference=ROOT/'blog_experiments/runs/breakout_selfsupervised_v1/demonstrations.npz'
    protocol=dict(parent=str(parent.relative_to(ROOT)),seed=61,updates=[800,2400],batch_size=32,lr=.0003,optimizer='fresh AdamW for both data arms; 800 checkpoint is prefix of 2400 run',objective='future latent MSE; frames/actions only',frozen='encoder parameters and buffers, eval mode; architecture and local_demo planner unchanged',data_arms={'existing':'original 1024-window cache + unchanged 912 audited branches','expanded':'same original cache + 3072 new windows balanced by visible reset layout + unchanged 912 branches'},sampling='16 trajectory windows + 16 branch windows per step in both arms',collection_seeds=[40000,40399],collection_episodes=400,collection_cap=150,collection_noise=[1,.3,.1,.03,0],evaluation_seeds=list(range(35000,35020)),cap=100,planner='local_demo, 24 candidates, horizon5; exact same image goals',limits=['one continuation seed; two known reset layouts','predictor scaling only; encoder remains frozen','expanded-data arm changes both amount and layout balance of added windows','scripted/noisy collection; demonstration-guided control','fresh seeds do not imply unseen layouts'],sources={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),parent,cache,reference,ROOT/'blog_experiments/test_demo_seeded_planner.py',ROOT/'blog_experiments/selfsupervised_breakout.py',ROOT/'blog_experiments/continue_breakout.py',ROOT/'blog_experiments/breakout_pilot.py',ROOT/'aqmario/model.py']})
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    saved=torch.load(parent,weights_only=False,map_location='cpu');m=make_model(saved)
    episodes=collect_rallies(40000,400,150)
    # Persist only visual training inputs; reward/terminal values discarded.
    np.savez_compressed(OUT/'new_visual_episodes.npz',**{f'{i}_{k}':e[k] for i,e in enumerate(episodes) for k in ['frames','actions','seed']})
    idx=windows(pad_visual(episodes),m.W);groups={}
    for j,(i,t) in enumerate(idx):groups.setdefault(layout(episodes[i]['frames'][0]),[]).append(j)
    assert len(groups)==2
    rng=np.random.default_rng(62);selected=np.concatenate([rng.choice(groups[k],1536,replace=False) for k in sorted(groups)])
    print('collected',sum(len(e['actions']) for e in episodes),'transitions; encoding 3072 new windows',flush=True)
    zn,an=cache_windows(m,episodes,[idx[j] for j in selected])
    coverage={k:dict(episodes=sum(layout(e['frames'][0])==k for e in episodes),transitions=sum(len(e['actions']) for e in episodes if layout(e['frames'][0])==k),available_windows=len(v),selected_windows=1536) for k,v in groups.items()}
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2))
    with np.load(cache) as z:zo=torch.from_numpy(z['original_latents']);ao=torch.from_numpy(z['original_actions']);zb=torch.from_numpy(z['branch_latents']);ab=torch.from_numpy(z['branch_actions'])
    np.savez_compressed(OUT/'new_latent_inputs.npz',latents=zn.numpy(),actions=an.numpy(),selected_indices=selected)
    with np.load(reference) as z:refs=[dict(frames=z[f'{i}_frames'],actions=z[f'{i}_actions']) for i in range(2)]
    rz=reference_latents(m,refs);val=load_visual_episodes(ROOT/'blog_experiments/runs/breakout_continue_v1/validation.npz')
    result=dict(coverage=coverage,validation={},evaluations=[],training_seconds={},losses={})
    def evaluate(name,model):
        result['validation'][name]=metrics(model,val)
        rows=[]
        for seed in protocol['evaluation_seeds']:
            row,f,a,logs=play(model,refs,rz,seed,'local_demo');row['arm']=name;row['layout']=layout(f[0]);rows.append(row)
            np.savez_compressed(OUT/f'{name}_{seed}.npz',frames=f,actions=a)
            (OUT/f'{name}_{seed}_decisions.json').write_text(json.dumps(logs))
        result['evaluations']+=rows
        print(name,'scores',[r['return_'] for r in rows],'mse',result['validation'][name]['prediction_mse'],flush=True)
        (OUT/'results.json').write_text(json.dumps(result,indent=2))
    evaluate('baseline',m)
    for arm,z,a in [('existing',zo,ao),('expanded',torch.cat([zo,zn]),torch.cat([ao,an]))]:
        model=make_model(saved);params=list(model.predictor.parameters())+list(model.action_encoder.parameters());opt=torch.optim.AdamW(params,lr=.0003);rng=np.random.default_rng(61);losses=[];elapsed=0
        for step in range(1,2401):
            start=time.time();i=torch.from_numpy(rng.integers(len(z),size=16));j=torch.from_numpy(rng.integers(len(zb),size=16));zz=torch.cat([z[i],zb[j]]);aa=torch.cat([a[i],ab[j]])
            pred=model.predictor(zz[:,:3],model.action_codes(aa));loss=F.mse_loss(pred,zz[:,3:]);assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step();elapsed+=time.time()-start;losses.append(loss.item())
            if step%400==0:print(arm,step,'loss',round(loss.item(),5),'training seconds',round(elapsed,1),flush=True)
            if step in protocol['updates']:
                name=f'{arm}_{step}';assert all(torch.equal(v,model.encoder.state_dict()[k]) for k,v in m.encoder.state_dict().items())
                torch.save(dict(model=model.state_dict(),inverse_head=saved['inverse_head'],optimizer=opt.state_dict(),protocol=protocol,arm=arm,additional_updates=step),OUT/f'{name}.pt')
                result['training_seconds'][name]=elapsed;result['losses'][name]=losses.copy();evaluate(name,model)
    assert digest(parent)==protocol['sources'][str(parent.relative_to(ROOT))]
    print('complete',OUT,flush=True)
if __name__=='__main__':main()
