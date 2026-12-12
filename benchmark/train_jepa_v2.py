"""Stage 1 of the demo-free plan (journal 21 / protocol v2): train a visual JEPA for one game, frames and
actions only, with the variants the plan names, and judge every checkpoint by validation GATES before
any planning. Same model family as train_jepa_game.py (ViT-Tiny/14 encoder, 192-d latent, 6-layer AdaLN
predictor, 3 context frames, 5 predicted) with these switches:
  --sigreg W        SIGReg weight (v1: 0.1)
  --inverse W       inverse-action cross-entropy weight on real and predicted adjacent latents (v1: 0.2)
  --contrast W      action-contrast hinge: predicted futures under the true actions and under different
                    actions must differ by at least the (detached) prediction error.  Frames+actions only.
  --diff            stack |frame_t - frame_{t-1}| on RGB (6 input channels): whatever moves is highlighted.
  --cov W           VICReg-style covariance penalty: squared off-diagonal entries of the latent covariance
                    (per frame slot, over the batch), the direct anti-collapse term.  Frames only.
  --context H       context frames (v1: 3)
  --no-stopgrad     train the target branch too (SIGReg alone against collapse, as aqmario/model.py argues)
  --frame-size S    Mario only: native screen resized to S x S (area); MinAtar is always the 70px composite.
  --skip K          Mario only: emulator frames per step (v1: 4)
  --levels / --val-levels   Mario only: training levels and validation levels (never the same)
  --ema M           protocol v3: momentum (EMA) teacher with decay M supplies the prediction targets (0 = off, the v2 behaviour)
  --moving W        protocol v3 amendment 6: changed-block map head (any frame size). Each real latent and each
                    predicted latent must say which --moving-cell px blocks of its frame changed since the frame
                    before; class-weighted BCE, so the few changed blocks (ball, paddles) count as much as the
                    many unchanged ones. Targets are differences of recorded frames only. 0 = off.
  Real Atari (protocol v3, --game atari_*): --frame-size and --skip apply; data = even episodes uniform
  random, odd episodes the screen-reading player of benchmark/atari_players.py with --scripted-noise.
  --scripted-clean (amendment 11): thirds instead: random, that player with --scripted-noise, that player with none.
Gate metrics on validation data every --ckpt-every updates: prediction / persistence / shuffled-action MSE,
first-action-vs-noop gap, effective rank, and (MinAtar) pixel-derived player and occupancy probes.
No reward, termination or position label enters any loss. Refuses to overwrite its output directory.
.venv/bin/python benchmark/train_jepa_v2.py --game freeway --out benchmark/runs/s1_freeway_sigreg1_v1 --sigreg 1.0
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from benchmark import games as G
from benchmark.players import ScriptedPlayer
from breakout_pilot import Config,JEPA,recalibrate_bn,sigreg,windows
from selfsupervised_breakout import pad_visual
from train_jepa_game import collect as collect_minatar,OFFSETS
from diag_freeway_latent import targets as pixel_targets,ridge_r2

GATES=dict(shuffled_over_true=1.5,gap_over_true=0.25,effective_rank=8.0,true_below_persistence=True)
MARIO_P=[.1,.2,.25,.15,.2,.05,.05]  # right-biased random policy over SIMPLE_MOVEMENT
ATARI_OFFSETS=dict(atari_pong=40000,atari_breakout=50000,atari_enduro=60000,atari_riverraid=70000);ATARI_CAP=1000  # protocol v3

def collect_atari(name,seed,count,cap,skip,size,noise,clean=False):
    """Protocol v3: even episodes uniform random, odd episodes the screen-reading player with `noise` random
    actions. Frames are the console screen area-resized to size x size; reward is archived for reporting only.
    clean=True (amendment 11): thirds instead: random, screen reader with `noise`, screen reader with no random."""
    from benchmark.atari_players import play
    game=G.make(name,frames_per_decision=skip);episodes=[]
    for i in range(count):
        kind,nz=(('random',noise),('scripted',noise),('scripted',0.0))[i%3] if clean else (('random' if i%2==0 else 'scripted'),noise)
        e=play(game,seed+i,cap,kind,nz,record=True,size=size);episodes.append(dict(frames=e['frames'],actions=e['actions'],reward=e['reward'],score=np.array(e['score']),seed=seed+i,truncated=not e['ended']))
    return episodes

def collect_mario(levels,seed,count,cap,skip,size,noise=.3):
    """Per level: even episodes right-biased random, odd episodes scripted with `noise` random actions.
    Frames are the native screen resized to size x size; reward/termination/x are archived for reporting only."""
    rng=np.random.default_rng(seed);episodes=[]
    for lv in levels:
        game=G.make('mario',level=lv,frames_per_decision=skip)
        for i in range(count):
            game.reset(seed+i);player=ScriptedPlayer();player.start(game);frames=[game.view(size)];acts=[];rewards=[];xs=[];done=False
            for t in range(cap):
                a=int(rng.choice(7,p=MARIO_P)) if i%2==0 or rng.random()<noise else player.act(game,t,rng)
                r,done=game.step(a);acts.append(a);rewards.append(r);xs.append(game.info()['x_pos']);frames.append(game.view(size))
                if done:break
            episodes.append(dict(frames=np.array(frames),actions=np.array(acts),reward=np.array(rewards),x=np.array(xs),level=lv,seed=seed+i,truncated=not done))
    return episodes

def with_diff(frames):
    """(B,W,H,W,3) uint8 -> (B,W,H,W,6): RGB plus |frame_t - frame_{t-1}| (zero for the first)."""
    f=frames.to(torch.int16);d=torch.zeros_like(f);d[:,1:]=(f[:,1:]-f[:,:-1]).abs();return torch.cat([frames,d.to(torch.uint8)],-1)

def batch(game,episodes,index,selected,W,diff):
    frames=[];ids=[]
    for j in selected:
        i,s=index[j];e=episodes[i];frames.append(e['frames'][s:s+W]);ids.append(e['actions'][s:s+W-1])
    ids=np.stack(ids);f=torch.from_numpy(np.stack(frames))
    return (with_diff(f) if diff else f),torch.from_numpy(game.action_vector(ids)).unsqueeze(-2),torch.from_numpy(ids.astype(np.int64))

def inverse_losses(inv,z,pred,ids,H):
    """`ids` are indices into game.actions (contiguous), not raw MinAtar ids."""
    real=F.cross_entropy(inv(torch.cat([z[:,:-1],z[:,1:]],-1)).flatten(0,1),ids.flatten())
    previous=torch.cat([z[:,H-1:H],pred[:,:-1]],1)
    imagined=F.cross_entropy(inv(torch.cat([previous,pred],-1)).flatten(0,1),ids[:,H-1:].flatten())
    return real,imagined

def arrival_mask(f,H):
    """Amendment 9 (Breakout, frames only): 1 for windows whose future frames (positions H..W-1) show the ball on
    row 8 or 9 of the 10x10 grid, i.e. the ball reaches the paddle row (bounce) or passes it (loss). f is
    (B,W,70,70,3|6) uint8; the RGB channels are read at the cell centres like progress.cells."""
    from benchmark.progress import cells
    x=f[...,:3].cpu().numpy();B,W=x.shape[:2];c=cells(x.reshape(-1,*x.shape[2:])).reshape(B,W,10,10,3);ball=np.all(c==np.array(G.Breakout.palette[1],dtype=c.dtype),-1)  # (B,W,10,10)
    return torch.from_numpy(ball[:,H:,8:,:].any((1,2,3))).to(f.device)

def weighted_pred_loss(zhat,z_target,arrival,weight):
    """Per-window prediction MSE, weighted 1 + weight x arrival, normalised by the sum of weights (weight 0 = plain mean)."""
    per=(zhat-z_target).square().mean((1,2));w=1.0+weight*arrival.to(per.dtype);return (per*w).sum()/w.sum()

def collect_all_scripted(gname,seed,count,cap,noise):
    """Amendment 9 collection policy: EVERY episode scripted with `noise` random actions (the v2 policy makes the
    even episodes fully random). Frames and actions only are kept for training."""
    rng=np.random.default_rng(seed);game=G.make(gname);episodes=[]
    for i in range(count):
        game.reset(seed+i);player=ScriptedPlayer();player.start(game);frames=[game.rgb()];acts=[];rewards=[];done=False
        for t in range(cap):
            a=int(rng.choice(game.actions)) if rng.random()<noise else player.act(game,t,rng)
            r,done=game.step(a);acts.append(a);rewards.append(r);frames.append(game.rgb())
            if done:break
        episodes.append(dict(frames=np.array(frames),actions=np.array(acts),reward=np.array(rewards),seed=seed+i,truncated=not done))
    return episodes

def motion_targets(f):
    """(B,W,70,70,C uint8) MinAtar frames -> (B,W-1,100) float: 1 where a 10x10 cell's colour changed since the
    previous frame. Read from the two recorded frames only (amendment 4)."""
    c=f[:,:,3::7,3::7,:3];return (c[:,1:]!=c[:,:-1]).any(-1).flatten(2).float()

def motion_loss(mot,z,f):
    """Class-weighted BCE from each real frame's latent (frames 1..W-1) to the changed-cell map."""
    y=motion_targets(f);pos=y.sum();pw=((y.numel()-pos)/pos.clamp_min(1.0)).clamp(1.0,100.0)
    return F.binary_cross_entropy_with_logits(mot(z[:,1:]),y,pos_weight=pw)

def moving_targets(f,cell,thr=16):
    """Amendment 6 (protocol v3). f (B,W,S,S,C) uint8 -> (B,W-1,(S//cell)^2) float: 1 where any pixel of a
    cell x cell block differs from the previous frame by more than thr on some RGB channel. Frames only."""
    x=f[...,:3].to(torch.int16);d=(x[:,1:]-x[:,:-1]).abs().amax(-1)>thr;B,T,S,_=d.shape;n=S//cell
    return d[:,:,:n*cell,:n*cell].reshape(B,T,n,cell,n,cell).any(5).any(3).flatten(2).float()

def moving_losses(head,z,zhat,f,H,cell):
    """Class-weighted BCE to the changed-block map: from every real latent of frames 1..W-1, and from every
    predicted latent (frames H..W-1). A constant output cannot go below the entropy of the changed/unchanged
    split, and the positive weight (unchanged/changed count, capped at 100) removes the cheap 'nothing moved'."""
    y=moving_targets(f,cell);pos=y.sum();pw=((y.numel()-pos)/pos.clamp_min(1.0)).clamp(1.0,100.0)
    return F.binary_cross_entropy_with_logits(head(z[:,1:]),y,pos_weight=pw),F.binary_cross_entropy_with_logits(head(zhat),y[:,H-1:],pos_weight=pw)

def cov_loss(z):
    """Mean squared off-diagonal covariance of z (B,D) over the batch, normalised by D."""
    zc=z-z.mean(0,keepdim=True);c=(zc.T@zc)/max(z.shape[0]-1,1);d=z.shape[1]
    return (c.square().sum()-c.diagonal().square().sum())/d

def contrast_loss(game,m,z,ids,pred,pred_mse,rng):
    """Alternative action ids that differ from the recorded ones at every predicted step; the predictor
    must imagine a future at least pred_mse (detached) away from the recorded-action future."""
    H=m.H;alt=ids.numpy().copy();acts=np.array(game.actions)
    for b in range(alt.shape[0]):
        for t in range(H-1,alt.shape[1]):
            choices=acts[acts!=alt[b,t]];alt[b,t]=rng.choice(choices)
    a_alt=torch.from_numpy(game.action_vector(alt)).unsqueeze(-2).to(z.device)
    pred_alt=m.predictor(z[:,:H],m.action_codes(a_alt));d=(pred-pred_alt).square().mean((1,2))
    return F.relu(pred_mse.detach()-d).mean(),d.mean()

@torch.no_grad()
def gate_metrics(game,m,episodes,diff,seed=99,n=128):
    """Validation gates. The 'gap' compares the first non-noop action with noop over the whole horizon."""
    data=pad_visual(episodes,m.H);idx=windows(data,m.W);rng=np.random.default_rng(seed);chosen=rng.choice(len(idx),min(n,len(idx)),replace=False)
    err=[];per=[];shuf=[];gap=[];zs=[];dev=next(m.parameters()).device
    for i in range(0,len(chosen),8):
        f,a,ids=batch(game,data,idx,chosen[i:i+8],m.W,diff);f=f.to(dev);a=a.to(dev);z=m.encoder(f);ctx=z[:,:m.H];tgt=z[:,m.H:]
        pred=m.predictor(ctx,m.action_codes(a));bad=m.predictor(ctx,m.action_codes(a.roll(1,0)))
        x=ids.numpy().copy();x[:,m.H-1:]=getattr(game,'gap_action',game.actions[1]);y=ids.numpy().copy();y[:,m.H-1:]=game.actions[0]
        px=m.predictor(ctx,m.action_codes(torch.from_numpy(game.action_vector(x)).unsqueeze(-2).to(dev)));py=m.predictor(ctx,m.action_codes(torch.from_numpy(game.action_vector(y)).unsqueeze(-2).to(dev)))
        err.append((pred-tgt).square().mean().item());per.append((ctx[:,-1:]-tgt).square().mean().item());shuf.append((bad-tgt).square().mean().item());gap.append((px-py).square().mean().item());zs.append(tgt.flatten(0,1).cpu())
    zc=torch.cat(zs);eig=torch.linalg.eigvalsh(torch.cov(zc.T)).clamp_min(0)
    out=dict(prediction_mse=float(np.mean(err)),persistence_mse=float(np.mean(per)),shuffled_action_mse=float(np.mean(shuf)),action_gap=float(np.mean(gap)),effective_rank=float(eig.sum().square()/(eig.square().sum()+1e-12)),windows=int(len(chosen)))
    out['shuffled_over_true']=out['shuffled_action_mse']/max(out['prediction_mse'],1e-9);out['gap_over_true']=out['action_gap']/max(out['prediction_mse'],1e-9)
    out['passes']=bool(out['shuffled_over_true']>=GATES['shuffled_over_true'] and out['gap_over_true']>=GATES['gap_over_true'] and out['effective_rank']>=GATES['effective_rank'] and out['prediction_mse']<out['persistence_mse'])
    if isinstance(game,G.MinAtarGame):out.update(pixel_probes(game,m,episodes,diff))
    return out

@torch.no_grad()
def pixel_probes(game,m,episodes,diff):
    """Report-only ridge probes latent -> pixel-derived player row/col and cell occupancy (diag_freeway_latent)."""
    half=len(episodes)//2;dev=next(m.parameters()).device
    def embed(es):
        fr=np.concatenate([e['frames'] for e in es]);out=[]
        for i in range(0,len(fr),64):
            f=torch.from_numpy(fr[i:i+64])[None]
            out.append(m.encoder((with_diff(f) if diff else f).to(dev))[0].cpu())
        return fr,torch.cat(out).numpy()
    ftr,ztr=embed(episodes[:half]);fte,zte=embed(episodes[half:]);rtr,ctr,otr=pixel_targets(game,ftr);rte,cte,ote=pixel_targets(game,fte)
    k=rtr>=0;k2=rte>=0;occ=ridge_r2(ztr,otr,zte,ote);active=ote.std(0)>0.05
    return dict(probe_player_row_r2=float(ridge_r2(ztr[k],rtr[k,None],zte[k2],rte[k2,None])[0]),probe_occupancy_r2=float(occ[active].mean()))

def build(game,args):
    cfg=Config();cfg.data.frame_size=args.frame_size if game.name=='mario' or game.name in G.ATARI_GAMES else 70;cfg.data.frame_skip=1;cfg.model.action_frames=1;cfg.model.grad_checkpointing=False;cfg.model.history_len=args.context;cfg.model.pred_horizon=int(getattr(args,'horizon',5));cfg.model.in_chans=6 if args.diff else 3;cfg.model.action_add=bool(getattr(args,'action_add',False))
    m=JEPA(cfg,stop_grad_target=not args.no_stopgrad,ema_target=float(getattr(args,'ema',0.) or 0.));inv=nn.Sequential(nn.Linear(384,192),nn.GELU(),nn.Linear(192,len(game.actions)));return cfg,m,inv

def make_model_v2(saved):
    """Rebuild a v2 checkpoint (any variant) for players and verifiers."""
    a=argparse.Namespace(**saved['args']);name=saved['protocol']['game'];game=G.make('mario',level=a.levels[0],frames_per_decision=a.skip) if name=='mario' else G.make(name,frames_per_decision=a.skip) if name in G.ATARI_GAMES else G.make(name)
    cfg,m,inv=build(game,a);m.load_state_dict(saved['model']);m.eval()
    for p in m.parameters():p.requires_grad_(False)
    return m,a

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--game',required=True);ap.add_argument('--out',required=True);ap.add_argument('--updates',type=int,default=3600);ap.add_argument('--warm',type=int,default=600);ap.add_argument('--batch',type=int,default=8);ap.add_argument('--episodes',type=int,default=96);ap.add_argument('--seed',type=int,default=48)
    ap.add_argument('--sigreg',type=float,default=.1);ap.add_argument('--inverse',type=float,default=.2);ap.add_argument('--contrast',type=float,default=0.);ap.add_argument('--cov',type=float,default=0.);ap.add_argument('--motion',type=float,default=0.,help='MinAtar only (amendment 4): weight of the changed-cell reconstruction head');ap.add_argument('--diff',action='store_true');ap.add_argument('--context',type=int,default=3);ap.add_argument('--horizon',type=int,default=5,help='amendment 7: predictor horizon P (window = context + horizon; the stage-3 player horizon must equal it; older checkpoints rebuild at 5)');ap.add_argument('--no-stopgrad',action='store_true');ap.add_argument('--action-add',action='store_true',help='amendment 5: add the action code to every predictor input token');ap.add_argument('--scripted-noise',type=float,default=.3,help='amendment 5: random-action rate of the scripted half of the collection (v2 default 0.3)');ap.add_argument('--arrival-weight',type=float,default=0.,help='amendment 9, Breakout only: prediction-MSE weight 1+W on windows whose future frames show the ball on row 8 or 9 (frames only)');ap.add_argument('--collection',default='half-random',choices=['half-random','all-scripted'],help='amendment 9: all-scripted = every episode scripted with --scripted-noise random actions');ap.add_argument('--ema',type=float,default=0.,help='protocol v3: EMA teacher decay (e.g. 0.999); 0 = no teacher');ap.add_argument('--moving',type=float,default=0.,help='protocol v3 amendment 6: weight of the changed-block map BCE on real and predicted latents (0 = off)');ap.add_argument('--moving-cell',type=int,default=5,help='amendment 6: block side in resized pixels')
    ap.add_argument('--frame-size',type=int,default=70);ap.add_argument('--skip',type=int,default=4);ap.add_argument('--levels',nargs='*',default=['1-1']);ap.add_argument('--val-levels',nargs='*',default=['1-1']);ap.add_argument('--cap',type=int,default=None);ap.add_argument('--ckpt-every',type=int,default=1200);ap.add_argument('--lr',type=float,default=3e-4);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--note',default='');ap.add_argument('--scripted-clean',action='store_true',help='amendment 11 (Atari): record in thirds: random, screen reader with --scripted-noise, screen reader with no random')
    args=ap.parse_args();out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(args.threads);torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');atari=args.game in G.ATARI_GAMES;cap=args.cap or (ATARI_CAP if atari else G.CAPS[args.game]);base=1000+(ATARI_OFFSETS if atari else OFFSETS)[args.game]
    if args.game=='mario':assert not set(args.levels)&set(args.val_levels),'validation levels must not be training levels'
    game=G.make('mario',level=args.levels[0],frames_per_decision=args.skip) if args.game=='mario' else G.make(args.game,frames_per_decision=args.skip) if atari else G.make(args.game);cfg,m,inv=build(game,args);m.to(dev);inv.to(dev)
    assert args.motion==0 or isinstance(game,G.MinAtarGame),'--motion is defined on the 10x10 MinAtar cell grid';assert args.arrival_weight==0 or args.game=='breakout','--arrival-weight reads the Breakout ball rows';mot=nn.Sequential(nn.Linear(192,128),nn.GELU(),nn.Linear(128,100)).to(dev)
    mov=nn.Sequential(nn.Linear(192,512),nn.GELU(),nn.Linear(512,(cfg.data.frame_size//args.moving_cell)**2)).to(dev) if args.moving>0 else None  # built only when used: an unused head would shift the torch RNG stream of earlier recipes
    sources=[Path(__file__),ROOT/'benchmark/games.py',ROOT/'benchmark/players.py',ROOT/'benchmark/train_jepa_game.py',ROOT/'benchmark/diag_freeway_latent.py',ROOT/'aqmario/model.py',ROOT/'aqmario/losses.py',ROOT/'aqmario/config.py',ROOT/'blog_experiments/breakout_pilot.py',ROOT/'blog_experiments/selfsupervised_breakout.py']+([ROOT/'benchmark/atari_players.py'] if atari else [])
    protocol=dict(protocol='benchmark/PROTOCOL_v3.md stage 1' if atari else 'benchmark/PROTOCOL_v2.md stage 1',game=args.game,args=vars(args),device=str(dev),objective=f'prediction MSE + {args.sigreg} SIGReg(64 proj) + {args.inverse} inverse-action CE + {args.contrast} action-contrast hinge + {args.cov} covariance penalty + {args.motion} changed-cell BCE (frames only)'+(' ; action code added to every predictor token' if args.action_add else '')+(f' ; predictor horizon {args.horizon} (window {args.context+args.horizon})' if args.horizon!=5 else '')+(f' ; targets from an EMA teacher, decay {args.ema:g}' if args.ema>0 else '')+(f' ; prediction MSE weighted 1+{args.arrival_weight:g} on windows with the ball on row 8 or 9 in the future frames (frames only)' if args.arrival_weight>0 else '')+(f' ; + {args.moving:g} x class-weighted BCE to the changed-block map ({args.moving_cell}px blocks, frame differences only) from real and from predicted latents' if args.moving>0 else ''),labels='frames and recorded input actions only; reward/termination/position archived for reporting, never in a loss',gates=GATES,selection='checkpoint with the largest shuffled-over-true ratio among those passing every gate on validation; none if none pass',
        collection=dict(train_seeds=[base,base+args.episodes-1],validation_seeds=[base+2000,base+2015],cap=cap,policy=(f'amendment 11 thirds: uniform random; the screen-reading player (benchmark/atari_players.py) with {int(round(100*args.scripted_noise))}% random actions; the same player with no random actions' if atari and args.scripted_clean else f'even episodes uniform random; odd episodes the screen-reading player (benchmark/atari_players.py) with {int(round(100*args.scripted_noise))}% random actions' if atari else f'every episode scripted with {int(round(100*args.scripted_noise))}% random actions (amendment 9 all-scripted)' if args.collection=='all-scripted' else f'even episodes random (right-biased for Mario); odd episodes scripted with {int(round(100*(args.scripted_noise if args.game!="mario" else .3)))}% random actions'),levels=args.levels,val_levels=args.val_levels,frame_size=cfg.data.frame_size,skip=args.skip if args.game=='mario' or atari else 1),
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},params=m.param_report(),started=time.strftime('%Y-%m-%d %H:%M:%S'),note=args.note)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    t0=time.time()
    if atari:train=collect_atari(args.game,base,args.episodes,cap,args.skip,args.frame_size,args.scripted_noise,args.scripted_clean);val=collect_atari(args.game,base+2000,16,cap,args.skip,args.frame_size,args.scripted_noise,args.scripted_clean)
    elif args.game=='mario':train=collect_mario(args.levels,base,args.episodes,cap,args.skip,args.frame_size);val=collect_mario(args.val_levels,base+2000,16,cap,args.skip,args.frame_size)
    else:
        assert args.collection=='half-random' or args.game!='mario';col=collect_all_scripted if args.collection=='all-scripted' else collect_minatar
        train=col(args.game,base,args.episodes,cap,noise=args.scripted_noise);val=col(args.game,base+2000,16,cap,noise=args.scripted_noise)
    print('collected',sum(len(e['actions']) for e in train),'train transitions,',sum(len(e['actions']) for e in val),'validation, in',round(time.time()-t0),'s',flush=True)
    for split,eps in [('train',train),('validation',val)]:np.savez_compressed(out/f'{split}.npz',**{f'{i}_{k}':(v if not isinstance(v,str) else np.array(v)) for i,e in enumerate(eps) for k,v in e.items()})
    data=pad_visual(train,m.H);idx=windows(data,m.W);m.eval();gates=[dict(step=0,**gate_metrics(game,m,val,args.diff))];m.train();print('gates@0',json.dumps(gates[0]),flush=True)
    lookup=torch.full((max(game.actions)+1,),-1,dtype=torch.long,device=dev);lookup[torch.tensor(game.actions,device=dev)]=torch.arange(len(game.actions),device=dev)  # raw id -> index for the inverse head
    params=list(m.parameters())+list(inv.parameters())+(list(mot.parameters()) if args.motion>0 else [])+(list(mov.parameters()) if mov is not None else []);opt=torch.optim.AdamW(params,lr=args.lr);losses=[];start=time.time()
    def checkpoint(step):
        recalibrate_bn(m,[batch(game,data,idx,rng.choice(len(idx),args.batch),m.W,args.diff)[0].to(dev) for _ in range(40)],max_batches=40);m.eval();g=dict(step=step,**gate_metrics(game,m,val,args.diff));gates.append(g);m.train()
        torch.save(dict(model={k:v.cpu() for k,v in m.state_dict().items()},inverse_head=inv.state_dict(),motion_head=(mot.state_dict() if args.motion>0 else None),moving_head=(mov.state_dict() if mov is not None else None),protocol=protocol,args=vars(args),step=step,gates=g),out/f'checkpoint_{step}.pt')
        (out/'gates.json').write_text(json.dumps(gates,indent=2));print('gates@%d'%step,json.dumps({k:(round(v,4) if isinstance(v,float) else v) for k,v in g.items()}),flush=True)
    for step in range(args.updates):
        if step==args.warm:
            for g in opt.param_groups:g['lr']=args.lr/3
        f,a,ids=batch(game,data,idx,rng.choice(len(idx),args.batch),m.W,args.diff);f=f.to(dev);a=a.to(dev);ids=ids.to(dev);r=m(f,a);pred=weighted_pred_loss(r['zhat'],r['z_target'],arrival_mask(f,m.H),args.arrival_weight) if args.arrival_weight>0 else F.mse_loss(r['zhat'],r['z_target']);reg=torch.stack([sigreg(r['z'][:,i],n_proj=64) for i in range(m.W)]).mean();ir,ip=inverse_losses(inv,r['z'],r['zhat'],lookup[ids],m.H)
        loss=pred+args.sigreg*reg+args.inverse*(ir+ip);rec=dict(step=step+1,pred=pred.item(),sigreg=reg.item(),inverse_real=ir.item(),inverse_predicted=ip.item())
        if args.contrast>0:c,d=contrast_loss(game,m,r['z'],ids.cpu(),r['zhat'],pred,rng);loss=loss+args.contrast*c;rec.update(contrast=c.item(),alt_distance=d.item())
        if args.cov>0:cv=torch.stack([cov_loss(r['z'][:,i]) for i in range(m.W)]).mean();loss=loss+args.cov*cv;rec.update(cov=cv.item())
        if args.motion>0:ml=motion_loss(mot,r['z'],f);loss=loss+args.motion*ml;rec.update(motion=ml.item())
        if mov is not None:mr,mi=moving_losses(mov,r['z'],r['zhat'],f,m.H,args.moving_cell);loss=loss+args.moving*(mr+mi);rec.update(moving_real=mr.item(),moving_predicted=mi.item())
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,1);opt.step();m.ema_update();assert torch.isfinite(loss);losses.append(rec)
        if (step+1)%200==0:print(args.game,step+1,'loss',round(loss.item(),4),'pred',round(pred.item(),4),'seconds',round(time.time()-start),flush=True)
        if (step+1)%args.ckpt_every==0 or step+1==args.updates:checkpoint(step+1)
    seconds=time.time()-start;passing=[g for g in gates if g['step']>0 and g['passes']];selected=max(passing,key=lambda g:g['shuffled_over_true'])['step'] if passing else None
    (out/'results.json').write_text(json.dumps(dict(gates=gates,selected_checkpoint=selected,selection_rule=protocol['selection'],training_seconds=seconds,training_windows=len(idx),training_transitions=sum(len(e['actions']) for e in train),losses=losses),indent=2))
    print('complete',out,'selected',selected,'final',json.dumps({k:(round(v,4) if isinstance(v,float) else v) for k,v in gates[-1].items()}),'seconds',round(seconds),flush=True)
if __name__=='__main__':main()
