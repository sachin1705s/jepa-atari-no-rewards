"""Frozen-model comparison: demonstration-seeded candidate search vs retrieval.
No reward/death/state labels enter candidate scoring; branches are diagnostics.
"""
import copy,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
import torch
from selfsupervised_breakout import reference_latents,goal_cost
from breakout_pilot import ROOT,Config,JEPA,ACTIONS,action_tensor,env_for,render


def candidate_plans(mode,demo,rng):
    demo=np.asarray(demo,dtype=int)
    if mode in ['uniform','uniform_with_demo']:
        plans=rng.choice(ACTIONS,(24,5));plans[:3]=ACTIONS[:,None]
        if mode=='uniform_with_demo':plans[0]=demo
        return plans
    if mode!='local_demo':raise ValueError(mode)
    plans=[demo.copy()]
    for pos in range(5):
        for a in ACTIONS:
            if a!=demo[pos]:
                plan=demo.copy();plan[pos]=a;plans.append(plan)
    pairs=[]
    for p,q in itertools.combinations(range(5),2):
        for a,b in itertools.product(ACTIONS,ACTIONS):
            if a!=demo[p] and b!=demo[q]:
                plan=demo.copy();plan[p]=a;plan[q]=b;pairs.append(plan)
    for i in rng.choice(len(pairs),13,replace=False):plans.append(pairs[i])
    return np.array(plans)


def branch_outcome(env,plan):
    branch=copy.deepcopy(env);reward=0;dead=False;steps=0
    for a in plan:
        r,dead=branch.act(int(a));reward+=r;steps+=1
        if dead:break
    return dict(reward=reward,dead=bool(dead),steps=steps)


@torch.no_grad()
def play(model,refs,rz,seed,policy,cap=100):
    e=env_for(seed);rng=np.random.default_rng(seed);frames=[render(e.state())];actions=[];total=0;progress=0;logs=[];start=time.time()
    ref=int(np.argmin([np.mean((r['frames'][0].astype(float)-frames[0])**2) for r in refs]))
    for t in range(cap):
        hist=np.stack(([frames[0]]*3+frames)[-3:]);past=([0]*2+actions)[-2:];z=model.encoder(torch.from_numpy(hist[None]))
        lo=max(0,progress-2);hi=min(len(rz[ref])-5,progress+11);progress=lo+int((rz[ref][lo:hi]-z[0,-1]).square().mean(1).argmin())
        demo=refs[ref]['actions'][progress:progress+5]
        if policy=='retrieval':chosen=demo;plans=None;cost=None;selection=None
        else:
            plans=candidate_plans(policy,demo,rng);seq=np.concatenate([np.tile(past,(24,1)),plans],1)
            predictions=model.predictor(z.expand(24,-1,-1),model.action_codes(action_tensor(seq)));target=rz[ref][progress+1:progress+6];cost=goal_cost(predictions,target).numpy();selection=int(cost.argmin());chosen=plans[selection]
        action=int(chosen[0]);override=action!=int(demo[0])
        # Simulator outcomes computed AFTER selection; never used to choose actions.
        diagnostics=dict(chosen=branch_outcome(e,chosen),demonstrated=branch_outcome(e,demo)) if override else None
        logs.append(dict(step=t,reference=ref,progress=progress,demonstrated_plan=demo.tolist(),selected_plan=chosen.tolist(),selection=selection,candidates=None if plans is None else plans.tolist(),costs=None if cost is None else cost.tolist(),first_action_override=override,branch_diagnostics=diagnostics))
        r,done=e.act(action);total+=r;actions.append(action);frames.append(render(e.state()))
        if done:break
    return dict(seed=seed,policy=policy,return_=total,steps=len(actions),terminated=bool(done),truncated=not done,seconds=time.time()-start,first_action_overrides=sum(x['first_action_override'] for x in logs)),np.array(frames),np.array(actions),logs


def main():
    out=ROOT/'blog_experiments/runs/demo_seeded_planner_v1';out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
    parent=ROOT/'blog_experiments/runs/breakout_frozen_predictor_v1/checkpoint.pt';reference=ROOT/'blog_experiments/runs/breakout_selfsupervised_v1/demonstrations.npz'
    cfg=Config();cfg.data.frame_size=70;cfg.data.frame_skip=1;cfg.model.action_frames=1;cfg.model.grad_checkpointing=False
    saved=torch.load(parent,weights_only=False,map_location='cpu');m=JEPA(cfg,stop_grad_target=True);m.load_state_dict(saved['model']);m.eval()
    with np.load(reference) as z:refs=[dict(frames=z[f'{i}_frames'],actions=z[f'{i}_actions']) for i in range(2)]
    rz=reference_latents(m,refs)
    protocol=dict(checkpoint=str(parent.relative_to(ROOT)),reference=str(reference.relative_to(ROOT)),model_training='none; frozen self-supervised JEPA, no reward/death head',seeds=list(range(34000,34020)),cap=100,policies=['retrieval','uniform','uniform_with_demo','local_demo'],candidate_count=24,horizon=5,local_candidates='demonstrated plan + all 10 single-action edits + 13 distinct random two-action edits',uniform_with_demo='same uniform bank with slot0 replaced by demonstrated plan',score='unchanged mean squared latent distance to next five reference images',selection='minimum predicted cost; first candidate wins exact tie',primary='local_demo versus retrieval and uniform; uniform_with_demo diagnoses simply including the reference plan',diagnostics='after selection only: true simulator outcomes of chosen/reference five-step plans when first actions differ',limits=['same two known reset layouts and scripted goals','one frozen model','five-step diagnostic branches differ from receding-horizon execution','no margin/threshold tuning or additional training'],sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),parent,reference,ROOT/'blog_experiments/selfsupervised_breakout.py',ROOT/'blog_experiments/breakout_pilot.py']})
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    # Compatibility check: old planner behavior must reproduce on an existing seed.
    _,f,a,_=play(m,refs,rz,33000,'uniform')
    with np.load(ROOT/'blog_experiments/runs/breakout_frozen_predictor_v1/goal_jepa_33000.npz') as z:assert np.array_equal(f,z['frames']) and np.array_equal(a,z['actions'])
    rows=[];diagnostics={}
    for policy in protocol['policies']:
        overrides=[]
        for seed in protocol['seeds']:
            row,f,a,logs=play(m,refs,rz,seed,policy);rows.append(row);np.savez_compressed(out/f'{policy}_{seed}.npz',frames=f,actions=a)
            (out/f'{policy}_{seed}_decisions.json').write_text(json.dumps(logs))
            overrides.extend(x['branch_diagnostics'] for x in logs if x['first_action_override'])
        diagnostics[policy]=dict(overrides=len(overrides),chosen_dies_demo_survives=sum(x['chosen']['dead'] and not x['demonstrated']['dead'] for x in overrides),chosen_survives_demo_dies=sum(not x['chosen']['dead'] and x['demonstrated']['dead'] for x in overrides))
        rr=[r for r in rows if r['policy']==policy];print(policy,'returns',[r['return_'] for r in rr],diagnostics[policy],flush=True)
    summary={policy:dict(mean_score=float(np.mean([r['return_'] for r in rows if r['policy']==policy])),mean_steps=float(np.mean([r['steps'] for r in rows if r['policy']==policy])),cap_reached=sum(r['truncated'] for r in rows if r['policy']==policy)) for policy in protocol['policies']}
    (out/'results.json').write_text(json.dumps(dict(summary=summary,diagnostics=diagnostics,evaluations=rows,old_planner_compatibility=True),indent=2));assert hashlib.sha256(parent.read_bytes()).hexdigest()==protocol['sources'][str(parent.relative_to(ROOT))];print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
