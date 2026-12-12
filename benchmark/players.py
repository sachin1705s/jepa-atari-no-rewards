"""Players. Each exposes act(game, step, rng) -> action id and start(game) at episode begin.
Scripted players read only the observable state (MinAtar channels; the Mario text map). The JEPA player
is the unchanged demonstration-guided local_demo planner from the Breakout work, generalised to any
action set. The LLM player asks an OpenAI-compatible endpoint for one action name per decision.
"""
import hashlib,itertools,json,time
import numpy as np
from benchmark import games as G

class Player:
    name='';kind=''
    def start(self,game):pass
    def act(self,game,step,rng):raise NotImplementedError
    def episode_stats(self):return {}
    def config(self):return dict(name=self.name,kind=self.kind)

class RandomPlayer(Player):
    name='random';kind='random'
    def act(self,game,step,rng):return int(rng.choice(game.actions))

# ---- scripted heuristics -------------------------------------------------------------------------
def breakout_scripted(game):
    s=game.state();ball=np.argwhere(s[:,:,1]);paddle=np.argwhere(s[:,:,0])
    if not len(ball) or not len(paddle):return 0
    b=ball[0,1];p=paddle[0,1];return 1 if b<p else 3 if b>p else 0

def freeway_scripted(game):
    """Move up when the lane above is clear for the next few steps; step back if a car is about to hit."""
    s=game.state();chicken=np.argwhere(s[:,:,0])
    if not len(chicken):return 0
    pos=int(chicken[0][0])
    def danger(row,horizon):
        if row<=0 or row>=9:return False
        cars=np.argwhere(s[row,:,1])
        for (c,) in cars:
            trail=[cc for cc in range(10) if s[row,cc,2:7].any()];speed=[k-1 for k in range(2,7) if s[row,:,k].any()]
            if not trail or not speed:return True
            d=1 if (c-trail[0])%10==1 else -1;period=speed[0]+1
            for k in range(horizon+1):
                if (c+d*(k//period))%10==4 or c==4:return True
        return False
    if not danger(pos-1,4) and not danger(pos,2):return 2
    if danger(pos,1) and not danger(pos+1,2) and pos<9:return 4
    return 0

def space_invaders_scripted(game):
    s=game.state();cannon=np.argwhere(s[:,:,0])
    if not len(cannon):return 0
    c=int(cannon[0][1]);eb=np.argwhere(s[:,:,5]);aliens=np.argwhere(s[:,:,1])
    threats=[r for r,cc in eb if cc==c and r>=5]
    if threats:
        left_ok=c>0 and not any(cc==c-1 and r>=5 for r,cc in eb);right_ok=c<9 and not any(cc==c+1 and r>=5 for r,cc in eb)
        return 1 if left_ok and (c>=5 or not right_ok) else 3 if right_ok else 5
    if len(aliens):
        cols=sorted(set(int(cc) for _,cc in aliens));nearest=min(cols,key=lambda x:abs(x-c))
        if nearest==c:return 5
        return 1 if nearest<c else 3
    return 5

class MarioScripted:
    """Run right. From the ground only (a jump pressed in the air is wasted and blocks the next one), start
    a jump held for `hold` decisions then released, when an obstacle or gap is within two columns or an
    enemy is within two columns at Mario's height; otherwise wait for a nearer enemy to approach."""
    hold=5;release=2
    def __init__(self):self.timer=0;self.cool=0
    def __call__(self,game):
        g=game.tiles();m=np.argwhere(g=='M')
        if self.timer>0:self.timer-=1;return 4
        if self.cool>0:self.cool-=1;return 3
        if len(m):
            r,c=m[0];grounded=r+1<13 and g[r+1,c]=='#'
            if not grounded:return 3
            obstacle=any(g[r,cc]=='#' for cc in range(c+1,min(16,c+3)))
            gap=any(not any(g[rr,cc]=='#' for rr in range(r+1,13)) for cc in range(c+1,min(16,c+3)))
            enemy=[cc-c for cc in range(c+1,min(16,c+6)) if (g[r-1:r+2,cc]=='E').any()]
            if obstacle or gap or (enemy and enemy[0]<=2):self.timer=self.hold-1;self.cool=self.release;return 4
            if enemy:return 0
        return 3

class ScriptedPlayer(Player):
    name='scripted';kind='scripted'
    def start(self,game):self.fn={'breakout':breakout_scripted,'freeway':freeway_scripted,'space_invaders':space_invaders_scripted,'mario':MarioScripted()}[game.name]
    def act(self,game,step,rng):return int(self.fn(game))

# ---- LLM player ----------------------------------------------------------------------------------
SYSTEM='You are playing a video game, one decision per message. Reply with exactly one action name from the list and nothing else.'
def prompt_hash():return hashlib.sha256((SYSTEM+LLMPlayer.TEMPLATE).encode()).hexdigest()[:12]

class LLMPlayer(Player):
    TEMPLATE='{rules}\nAvailable actions: {actions}.\nStep {step} of at most {cap}. Score so far: {score}.\nRecent actions and rewards: {history}.\n{observation}\nWhich action now? Reply with one action name.'
    def __init__(self,client,label,vision=False,history=5,max_tokens=12):
        self.client=client;self.label=label;self.vision=vision;self.history=history;self.max_tokens=max_tokens;self.name=('vlm:' if vision else 'llm:')+label;self.kind='vlm' if vision else 'llm'
    def start(self,game):self.recent=[];self.transcript=[];self.invalid=0;self.seconds=0.0
    def act(self,game,step,rng):
        hist=', '.join(f'{game.action_name(a)} (+{r:g})' for a,r in self.recent[-self.history:]) or 'none yet'
        text=self.TEMPLATE.format(rules=game.rules,actions=', '.join(game.action_names[a] for a in game.actions),step=step,cap=game.cap,score=f'{game.score():g}',history=hist,observation=('The current screen is attached as an image.' if self.vision else game.describe()))
        content=[dict(type='text',text=text)]
        if self.vision:
            from benchmark.llm_client import image_part
            content.append(image_part(game.screen() if hasattr(game,'screen') else game.rgb()))
        reply=self.client.chat([dict(role='system',content=SYSTEM),dict(role='user',content=content if self.vision else text)],max_tokens=self.max_tokens,seed=step)
        a=game.parse_action(reply['text']);valid=a is not None
        if not valid:self.invalid+=1;a=game.actions[0]
        self.seconds+=reply['seconds'];self.transcript.append(dict(step=step,prompt=text,reply=reply['text'],valid=valid,action=int(a),seconds=round(reply['seconds'],3),usage=reply['usage']))
        return int(a)
    def record(self,a,r):self.recent.append((a,r))
    def episode_stats(self):return dict(invalid_actions=self.invalid,llm_seconds=round(self.seconds,2),decisions=len(self.transcript),prompt_tokens=sum(int(t['usage'].get('prompt_tokens',0)) for t in self.transcript),completion_tokens=sum(int(t['usage'].get('completion_tokens',0)) for t in self.transcript))
    def config(self):return dict(name=self.name,kind=self.kind,model=self.client.model,endpoint=self.client.base_url,vision=self.vision,temperature=0,max_tokens=self.max_tokens,history=self.history,prompt_template=prompt_hash())

# ---- JEPA player ---------------------------------------------------------------------------------
def candidate_plans(demo,actions,rng,horizon=5):
    """Same construction as blog_experiments/test_demo_seeded_planner.candidate_plans('local_demo'): the
    demonstrated plan, every single-slot edit, and thirteen distinct random two-slot edits."""
    demo=np.asarray(demo,dtype=int);actions=list(actions);plans=[demo.copy()]
    for pos in range(horizon):
        for a in actions:
            if a!=demo[pos]:plan=demo.copy();plan[pos]=a;plans.append(plan)
    pairs=[]
    for p,q in itertools.combinations(range(horizon),2):
        for a,b in itertools.product(actions,actions):
            if a!=demo[p] and b!=demo[q]:plan=demo.copy();plan[p]=a;plan[q]=b;pairs.append(plan)
    for i in rng.choice(len(pairs),13,replace=False):plans.append(pairs[i])
    return np.array(plans)

class JEPAPlayer(Player):
    """Demonstration-guided planning with a frozen self-supervised JEPA (frames+actions only). The planner
    tracks progress along the matched demonstration by nearest latent in a local window, then compares
    24 candidate plans by predicted latent distance to the next five demonstration images."""
    kind='jepa'
    def __init__(self,checkpoint,demos,label='jepa',horizon=5):
        import torch
        from scale_frozen_predictor import make_model
        from selfsupervised_breakout import reference_latents
        self.torch=torch;self.checkpoint=str(checkpoint);self.demos_path=str(demos);self.label=label;self.name=label;self.horizon=horizon
        self.model=make_model(torch.load(checkpoint,weights_only=False,map_location='cpu'))
        with np.load(demos) as z:
            n=len([k for k in z.files if k.endswith('_actions')]);self.refs=[dict(frames=z[f'{i}_frames'],actions=z[f'{i}_actions']) for i in range(n)]
        self.rz=reference_latents(self.model,self.refs)
    def start(self,game):self.frames=[];self.actions=[];self.ref=None;self.progress=0;self.overrides=0;self.decisions=0
    def action_tensor(self,game,ids):return self.torch.from_numpy(game.action_vector(ids)).unsqueeze(-2)
    def act(self,game,step,rng):
        torch=self.torch;frame=game.rgb()
        if self.ref is None:
            self.frames=[frame];self.ref=int(np.argmin([np.mean((r['frames'][0].astype(float)-frame)**2) for r in self.refs]))
        with torch.no_grad():
            hist=np.stack(([self.frames[0]]*3+self.frames)[-3:]);z=self.model.encoder(torch.from_numpy(hist[None]))
            rz=self.rz[self.ref];past=([0]*2+self.actions)[-2:]
            lo=max(0,self.progress-2);hi=min(len(rz)-self.horizon,self.progress+11);self.progress=lo+int((rz[lo:hi]-z[0,-1]).square().mean(1).argmin())
            demo=self.refs[self.ref]['actions'][self.progress:self.progress+self.horizon]
            plans=candidate_plans(demo,game.actions,rng,self.horizon);seq=np.concatenate([np.tile(past,(len(plans),1)),plans],1)
            pred=self.model.predictor(z.expand(len(plans),-1,-1),self.model.action_codes(self.action_tensor(game,seq)))
            target=rz[self.progress+1:self.progress+1+self.horizon];cost=(pred-target[None]).square().mean((1,2))
            a=int(plans[int(cost.argmin()),0])
        self.overrides+=a!=int(demo[0]);self.decisions+=1;return a
    def record(self,a,r,game):self.actions.append(int(a));self.frames.append(game.rgb())
    def episode_stats(self):return dict(first_action_overrides=self.overrides,decisions=self.decisions,final_progress=self.progress,reference=self.ref)
    def config(self):return dict(name=self.name,kind=self.kind,checkpoint=self.checkpoint,demonstrations=self.demos_path,planner='local_demo: demonstrated plan + single edits + 13 random two-slot edits; min latent distance to next five demonstration images',horizon=self.horizon,candidates=1+len(self.refs[0]['actions'][:0])+0)

def freeway_goal(frame,rows=1):
    """Scripted image goal for Freeway: the same frame with the chicken drawn `rows` grid rows higher (default one).
    Observation-only edit (the chicken colour is the palette entry the scripted heuristic also reads);
    nothing from the simulator state, and nothing enters any training loss."""
    chicken=G.Freeway.palette[0];cell=G.SIZE//10*int(rows)
    mask=np.all(frame==chicken,axis=-1);goal=frame.copy();goal[mask]=0
    up=np.zeros_like(mask);up[:-cell]=mask[cell:];goal[up]=chicken;return goal

GOALS={'freeway':(freeway_goal,2)}  # game -> (goal image builder, base action the candidate bank is built around)

class JEPASelfGoalPlayer(Player):
    """Layout-free demonstration-guided control: the goal latent is the frozen encoder's embedding of a
    scripted edit of the CURRENT frame, so no recorded demonstration (and no layout match) is needed.
    Same frozen world model and the same local_demo candidate bank, built around a constant base action."""
    kind='jepa'
    def __init__(self,checkpoint,game_name,label='jepa_selfgoal',horizon=5):
        import torch
        from scale_frozen_predictor import make_model
        self.torch=torch;self.checkpoint=str(checkpoint);self.game_name=game_name;self.label=label;self.name=label;self.horizon=horizon
        self.goal_fn,self.base=GOALS[game_name];self.model=make_model(torch.load(checkpoint,weights_only=False,map_location='cpu'))
    def start(self,game):self.frames=[];self.actions=[];self.overrides=0;self.decisions=0
    def action_tensor(self,game,ids):return self.torch.from_numpy(game.action_vector(ids)).unsqueeze(-2)
    def act(self,game,step,rng):
        torch=self.torch;frame=game.rgb()
        if not self.frames:self.frames=[frame]
        with torch.no_grad():
            hist=np.stack(([self.frames[0]]*3+self.frames)[-3:]);z=self.model.encoder(torch.from_numpy(hist[None]))
            goal=self.model.encoder(torch.from_numpy(self.goal_fn(frame)[None,None]))[0,0]
            past=([0]*2+self.actions)[-2:];demo=np.full(self.horizon,self.base)
            plans=candidate_plans(demo,game.actions,rng,self.horizon);seq=np.concatenate([np.tile(past,(len(plans),1)),plans],1)
            pred=self.model.predictor(z.expand(len(plans),-1,-1),self.model.action_codes(self.action_tensor(game,seq)))
            cost=(pred-goal[None,None]).square().mean((1,2));a=int(plans[int(cost.argmin()),0])
        self.overrides+=a!=self.base;self.decisions+=1;return a
    def record(self,a,r,game):self.actions.append(int(a));self.frames.append(game.rgb())
    def episode_stats(self):return dict(first_action_overrides=self.overrides,decisions=self.decisions)
    def config(self):return dict(name=self.name,kind=self.kind,checkpoint=self.checkpoint,goal=f'{self.game_name}: scripted image edit of the current frame (chicken one row up), encoded by the frozen encoder; the same goal latent for all horizon steps',base_action=int(self.base),planner='local_demo bank around the constant base action; min predicted latent distance to the goal latent',horizon=self.horizon)

# ---- Demo-free planner (protocol v2) --------------------------------------------------------------------
def load_jepa_checkpoint(path):
    """v2 checkpoints (train_jepa_v2: carry their args) or v1 ones (70px, RGB). Returns (model, spec)."""
    import torch
    saved=torch.load(path,weights_only=False,map_location='cpu')
    if 'args' in saved:
        from train_jepa_v2 import make_model_v2
        m,a=make_model_v2(saved);return m,dict(diff=bool(a.diff),frame_size=int(a.frame_size) if saved['protocol']['game']=='mario' else G.SIZE,version=2,step=saved.get('step'))
    from scale_frozen_predictor import make_model
    return make_model(saved),dict(diff=False,frame_size=G.SIZE,version=1,step=None)

def free_bank(actions,horizon,n,last_best,rng):
    """Candidate sequences generated without any demonstration: one constant sequence per action, single
    edits of last step's best plan (warm start), then random sequences up to n."""
    actions=list(actions);plans=[np.full(horizon,a) for a in actions]
    if last_best is not None:
        for pos in range(horizon):
            for a in actions:
                if a!=last_best[pos]:p=last_best.copy();p[pos]=a;plans.append(p)
    plans=plans[:n]
    while len(plans)<n:plans.append(rng.choice(actions,horizon))
    return np.array(plans)

class JEPAFreePlayer(Player):
    """Demo-free, goal-directed latent planning: encode the recent frames, imagine every candidate action
    sequence with the frozen predictor, score the imagined latents with an explicit objective, execute the
    first action, replan. Loads a checkpoint and (tier 1) a progress head; never a demonstration, a progress
    pointer, or any simulator field. Ablations keep the same code path and only change one thing."""
    kind='jepa'
    def __init__(self,checkpoint,game_name,tier=0,head=None,bank=24,horizon=5,ablation='none',label=None,survival=None,survival_weight=10.0,goal_rows=1):
        import torch
        self.torch=torch;self.checkpoint=str(checkpoint);self.game_name=game_name;self.tier=int(tier);self.bank=int(bank);self.horizon=int(horizon);self.ablation=ablation;self.head_path=str(head) if head else None
        self.survival_path=str(survival) if survival else None;self.survival_weight=float(survival_weight);self.goal_rows=int(goal_rows)
        assert survival is None or self.tier in (1,2),'the survival term is defined on top of the tier-1 progress head (tier 1s) or the tier-2 x head'
        assert self.tier!=2 or survival is not None,'tier 2 needs the death head'
        assert ablation in ('none','null','shuffle','persistence','random'),ablation
        self.model,self.spec=load_jepa_checkpoint(checkpoint);self.H=self.model.H
        assert self.horizon==getattr(self.model,'P',self.horizon),f'horizon {self.horizon} but the predictor fills exactly {self.model.P} future slots (fixed window); a longer horizon needs a stage-1 run with that pred_horizon'
        self.name=label or f'jepa_free_t{self.tier}{"s" if (survival and self.tier==1) else ""}_b{self.bank}'+('' if self.horizon==5 else f'_h{self.horizon}')+('' if self.goal_rows==1 else f'_g{self.goal_rows}')+('' if ablation=='none' else f'_{ablation}')
        if survival:
            saved=torch.load(survival,weights_only=False,map_location='cpu');assert saved['report'].get('signal')==('death' if self.tier==2 else 'lost'),(survival,self.tier)
            self.survival=torch.nn.Sequential(torch.nn.Linear(192,64),torch.nn.GELU(),torch.nn.Linear(64,1));self.survival.load_state_dict(saved['head']);self.survival.eval()
        if self.tier==0:
            from benchmark.progress import mario_goal
            goals={**{g:fn for g,(fn,_) in GOALS.items()},'mario':mario_goal};assert game_name in goals,f'no tier-0 goal for {game_name}'
            fn=goals[game_name];self.goal_fn=(lambda f:fn(f,rows=self.goal_rows)) if game_name=='freeway' else fn
            assert game_name=='freeway' or self.goal_rows==1,'goal rows apply to the Freeway goal only'
        else:
            saved=torch.load(head,weights_only=False,map_location='cpu');self.head=torch.nn.Sequential(torch.nn.Linear(192,64),torch.nn.GELU(),torch.nn.Linear(64,1));self.head.load_state_dict(saved['head']);self.head.eval()
    def frame(self,game):return game.view(self.spec['frame_size']) if (game.name=='mario' and self.spec['frame_size']!=G.SIZE) else game.rgb()
    def start(self,game):self.frames=[];self.last_best=None;self.decisions=0;self.seconds=0.0;self.chosen=[]
    def encode(self,frames):
        f=self.torch.from_numpy(np.stack(frames))[None]
        if self.spec['diff']:
            from train_jepa_v2 import with_diff
            f=with_diff(f)
        return self.model.encoder(f)
    def act(self,game,step,rng):
        torch=self.torch;t0=time.time();cur=self.frame(game)
        if not self.frames:self.frames=[cur]
        with torch.no_grad():
            hist=([self.frames[0]]*self.H+self.frames)[-self.H:];z=self.encode(hist)
            plans=free_bank(game.actions,self.horizon,self.bank,self.last_best,rng);n=len(plans)
            past=([game.actions[0]]*(self.H-1)+[int(a) for a in self.chosen])[-(self.H-1):];seq=np.concatenate([np.tile(past,(n,1)),plans],1)
            if self.ablation=='null':seq=np.zeros_like(seq)+game.actions[0];a_in=torch.zeros(n,seq.shape[1],1,6)  # every candidate imagines the same, action-free future
            else:a_in=torch.from_numpy(game.action_vector(seq)).unsqueeze(-2)
            pred=self.model.predictor(z.expand(n,-1,-1),self.model.action_codes(a_in))
            if self.ablation=='shuffle':pred=pred.roll(1,0)
            if self.ablation=='persistence':pred=z[:,-1:].expand(n,self.horizon,-1)
            if self.tier==0:goal=self.encode([self.goal_fn(cur)])[0,0];cost=(pred-goal[None,None]).square().mean((1,2))
            else:
                cost=-self.head(pred)[...,0].sum(1)
                if self.survival_path:cost=cost+self.survival_weight*torch.sigmoid(self.survival(pred)[...,0]).sum(1)  # tier 1s: expected loss events over the horizon, weighted
            cost=cost+torch.from_numpy(rng.random(n)*1e-6).float()  # random tie-break, pre-registered
            pick=int(rng.integers(n)) if self.ablation=='random' else int(cost.argmin())
        self.last_best=plans[pick].copy();a=int(plans[pick,0]);self.chosen.append(a);self.decisions+=1;self.seconds+=time.time()-t0;return a
    def record(self,a,r,game):self.frames.append(self.frame(game))
    def episode_stats(self):
        hist={str(a):int(sum(1 for c in self.chosen if c==a)) for a in sorted(set(self.chosen))}
        return dict(decisions=self.decisions,planning_seconds=round(self.seconds,2),action_histogram=hist)
    def config(self):return dict(name=self.name,kind=self.kind,checkpoint=self.checkpoint,checkpoint_version=self.spec['version'],checkpoint_step=self.spec['step'],frame_size=self.spec['frame_size'],diff_input=self.spec['diff'],tier=self.tier,head=self.head_path,bank=self.bank,horizon=self.horizon,ablation=self.ablation,survival=self.survival_path,survival_weight=self.survival_weight,goal_rows=self.goal_rows,objective=('tier 0: mean latent distance to the encoder of a scripted image edit of the current frame' if self.tier==0 else (f'tier 2 (SUPERVISED evaluator): negative summed RAM-x head plus {self.survival_weight:g} x summed sigmoid of the simulator death head over the imagined horizon' if self.tier==2 else ('tier 1: negative summed progress-head output over the imagined horizon' if not self.survival_path else f'tier 1s: negative summed progress-head output plus {self.survival_weight:g} x summed sigmoid of the frames-only loss head over the imagined horizon'))),inputs=('frames only at decision time; the heads were trained on simulator fields (labelled, reported apart)' if self.tier==2 else 'frames only; no demonstration, pointer, RAM, reward or termination'),candidates='constants + single edits of last best + random fill; random tie-break')
