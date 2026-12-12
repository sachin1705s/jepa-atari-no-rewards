"""PROTOCOL_v3 amendment 1: readout head (ball x, ball y, paddle y, ball drawn) on the frozen Pong latent,
and the object gate on real and imagined validation latents. Targets are pixel colours on replayed screens.
.venv/bin/python benchmark/atari_heads.py --run benchmark/runs/s1_atari_pong_combo_h8_v1 --checkpoint checkpoint_24000.pt --out benchmark/runs/s3_atari_pong_heads_v1
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch,torch.nn as nn
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from train_jepa_v2 import make_model_v2
from benchmark import games as G
from benchmark.atari_players import _where

def pong_targets(f):
    """(ball x, ball y, paddle y, ball drawn, paddle drawn) as screen fractions, from pixel colours only."""
    by,bx=_where(f,(236,236,236),34,194);py,px=_where(f,(92,186,92),34,194,136,148)
    return np.array([bx.mean()/160 if len(bx) else 0,by.mean()/210 if len(by) else 0,py.mean()/210 if len(py) else 0,float(0<len(by)<=16),float(len(py)>0)],np.float32)

def breakout_targets(f):
    """(ball x, ball y, paddle x, ball drawn, paddle drawn); the ball is read below the bricks only (rows 93-188)."""
    by,bx=_where(f,(200,72,72),93,188,8,152);py,px=_where(f,(200,72,72),189,193,8,152)
    return np.array([bx.mean()/160 if len(bx) else 0,by.mean()/210 if len(by) else 0,px.mean()/160 if len(px) else 0,float(0<len(by)<=16),float(len(px)>0)],np.float32)

def enduro_targets(f):
    """Amendment 7: (nearest car ahead x, its y, player x, car drawn, player drawn). A car is a run of 4+ non-ground
    pixels in rows 100-139 after the player's own grey is removed (the recording player's detector can fire on it)."""
    band=f[100:140,8:160];cols,counts=np.unique(band.reshape(-1,3),axis=0,return_counts=True);ground=cols[counts.argmax()];py,px=_where(f,(192,192,192),140,156,8,160)
    odd=(band!=ground).any(-1)&~(band==np.array((192,192,192),np.uint8)).all(-1);run=odd[:,:-3]&odd[:,1:-2]&odd[:,2:-1]&odd[:,3:];ys,xs=np.where(run)
    cx,cy=(xs[ys>=ys.max()-4].mean()+9.5,ys.max()+100) if len(ys) else (0,0)
    return np.array([cx/160,cy/210,px.mean()/160 if len(px) else 0,float(len(ys)>0),float(len(px)>0)],np.float32)

def riverraid_targets(f,look=30):
    """Amendment 9: (clear-lane centre x, lane width, jet x, lane found, jet drawn). The lane is the run of 8+ columns
    that are clear (water, fuel-depot colours, jet-yellow) in all `look` rows above the jet and contains the jet's column,
    else the nearest such run."""
    from benchmark.atari_players import _RR_WATER,_RR_JET,_RR_FUEL
    jy,jx=_where(f,tuple(_RR_JET),140,163,8,160)
    if len(jx)==0:return np.zeros(5,np.float32)
    me=jx.mean();top=int(jy.min());band=f[top-look:top,8:160];free=((band==_RR_WATER).all(-1)|(band==_RR_FUEL[0]).all(-1)|(band==_RR_FUEL[1]).all(-1)|(band==_RR_JET).all(-1)).all(0);idx=np.where(free)[0]
    runs=[r for r in np.split(idx,np.where(np.diff(idx)>1)[0]+1) if len(r)>=8] if len(idx) else []
    if not runs:return np.array([0,0,me/160,0,1],np.float32)
    r=min(runs,key=lambda r:0 if r[0]+8<=me<=r[-1]+8 else min(abs(r[0]+8-me),abs(r[-1]+8-me)))
    return np.array([((r[0]+r[-1])/2+8)/160,len(r)/160,me/160,1,1],np.float32)

def enduro_targets_v2(f):
    """Amendment 11: as enduro_targets, but a car pixel is any non-ground, non-grey pixel (max - min channel > 20) and a
    car needs only 2 adjacent ones, so distant cars and night tail lights count; road edges and the player's car are grey."""
    band=f[100:140,8:160].astype(np.int16);cols,counts=np.unique(band.reshape(-1,3),axis=0,return_counts=True);ground=cols[counts.argmax()];py,px=_where(f,(192,192,192),140,156,8,160)
    car=(band!=ground).any(-1)&((band.max(-1)-band.min(-1))>20);ys,xs=np.where(car[:,:-1]&car[:,1:])
    if len(ys):near=ys.max();cx=np.where(car[max(0,near-4):near+1])[1].mean()+8;cy=near+100
    else:cx=cy=0
    return np.array([cx/160,cy/210,px.mean()/160 if len(px) else 0,float(len(ys)>0),float(len(px)>0)],np.float32)

TARGETS_V2=dict(atari_enduro=enduro_targets_v2)  # selected with --targets-version 2
TARGETS=dict(atari_pong=pong_targets,atari_breakout=breakout_targets,atari_enduro=enduro_targets,atari_riverraid=riverraid_targets)
AXIS=dict(atari_pong=(1,210,'ball_y'),atari_breakout=(0,160,'ball_x'),atari_enduro=(0,160,'ball_x'),atari_riverraid=(0,160,'ball_x'))  # head output the paddle is compared with, pixels per unit, its name

def replay(run,part,name,skip,size,limit):
    """Replay recorded episodes from seed + actions; returns frames, actions, pixel targets, and whether every frame matched."""
    proto=json.loads((run/'protocol.json').read_text());base=proto['collection']['train_seeds'][0] if part=='train' else proto['collection']['validation_seeds'][0];game=G.make(name,frames_per_decision=skip);eps=[];ok=True
    with np.load(run/f'{part}.npz') as z:
        n=min(limit,len([k for k in z.files if k.endswith('_actions')]))
        for i in range(n):
            fr,ac=z[f'{i}_frames'],z[f'{i}_actions'];game.reset(base+i);t=[TARGETS[name](game.screen())];ok&=np.array_equal(game.view(size),fr[0])
            for j,a in enumerate(ac):game.step(int(a));t.append(TARGETS[name](game.screen()));ok&=np.array_equal(game.view(size),fr[j+1])
            eps.append(dict(frames=fr,actions=ac.astype(np.int64),targets=np.stack(t)))
    return eps,bool(ok)

def with_diff(fr):
    f=torch.from_numpy(fr);x=f.to(torch.int16);d=torch.zeros_like(x);d[1:]=(x[1:]-x[:-1]).abs();return torch.cat([f,d.to(torch.uint8)],-1)

@torch.no_grad()
def encode_episode(m,a,fr):
    f=with_diff(fr) if a.diff else torch.from_numpy(fr);return torch.cat([m.encoder(f[i:i+256].unsqueeze(0))[0] for i in range(0,len(f),256)])

def make_head():return nn.Sequential(nn.Linear(192,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,4))

def r2(pred,true):
    return float(1-((pred-true)**2).sum()/max(((true-true.mean())**2).sum(),1e-12))

def score(out,t):
    vis=t[:,3]>0;pad=t[:,4]>0;o=out.numpy();return dict(paddle_r2=r2(o[pad,2],t[pad,2]),ball_x_r2=r2(o[vis,0],t[vis,0]),ball_y_r2=r2(o[vis,1],t[vis,1]),paddle_y_r2=r2(o[pad,2],t[pad,2]),ball_drawn_accuracy=float(((o[:,3]>0)==vis).mean()),frames=int(len(t)),ball_frames=int(vis.sum()))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--checkpoint',required=True);ap.add_argument('--out',required=True);ap.add_argument('--episodes',type=int,default=48);ap.add_argument('--epochs',type=int,default=30);ap.add_argument('--seed',type=int,default=0);ap.add_argument('--windows',type=int,default=1024);ap.add_argument('--targets-version',type=int,default=1,choices=[1,2],help='2 = amendment 11 targets (Enduro)');ap.add_argument('--drawn-weight',type=float,default=0.1,help='weight of the drawn-logit term in the head fit');args=ap.parse_args()
    run=ROOT/args.run;out=ROOT/args.out;assert not out.exists(),f'{out} exists: every run gets a new versioned directory';out.mkdir(parents=True);torch.set_num_threads(4);torch.manual_seed(args.seed);t0=time.time()
    saved=torch.load(run/args.checkpoint,map_location='cpu',weights_only=False);m,a=make_model_v2(saved);name=saved['protocol']['game'];assert name in TARGETS;TARGETS.update({name:TARGETS_V2[name]} if args.targets_version==2 else {});ax,px,axname=AXIS[name];game=G.make(name,frames_per_decision=a.skip)
    sources=[Path(__file__),ROOT/'benchmark/games.py',ROOT/'benchmark/atari_players.py',ROOT/'benchmark/train_jepa_v2.py',ROOT/'aqmario/model.py'];ck=hashlib.sha256((run/args.checkpoint).read_bytes()).hexdigest()
    (out/'protocol.json').write_text(json.dumps(dict(protocol='benchmark/PROTOCOL_v3.md amendment 1',args=vars(args),checkpoint_sha256=ck,gate=dict(real_r2=0.5,imagined_step3_r2=0.25,on=[axname,'paddle'],forecast='amendment 5: imagined ball error below stays-put error at steps 1, 4, 8'),targets='pixel colours on replayed screens; no reward, score or emulator memory',sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
    train,ok1=replay(run,'train',name,a.skip,a.frame_size,args.episodes);val,ok2=replay(run,'validation',name,a.skip,a.frame_size,16)
    Z=torch.cat([encode_episode(m,a,e['frames']) for e in train]);T=torch.from_numpy(np.concatenate([e['targets'] for e in train]));head=make_head();opt=torch.optim.AdamW(head.parameters(),1e-3,weight_decay=1e-4);mu,sd=Z.mean(0),Z.std(0)+1e-6;g=torch.Generator().manual_seed(args.seed)
    def loss_of(z,t):
        o=head((z-mu)/sd);return (((o[:,0]-t[:,0])**2+(o[:,1]-t[:,1])**2)*t[:,3]).mean()+(((o[:,2]-t[:,2])**2)*t[:,4]).mean()+args.drawn_weight*nn.functional.binary_cross_entropy_with_logits(o[:,3],t[:,3])
    for ep in range(args.epochs):
        perm=torch.randperm(len(Z),generator=g)
        for i in range(0,len(perm),256):
            b=perm[i:i+256];l=loss_of(Z[b],T[b]);opt.zero_grad();l.backward();opt.step()
    head.eval();read=lambda z:head((z-mu)/sd).detach()
    Zv=[encode_episode(m,a,e['frames']) for e in val];Tv=np.concatenate([e['targets'] for e in val]);real=score(read(torch.cat(Zv)),Tv)
    # imagined: windows from validation with the recorded actions, context encoded as in training (first context frame has no difference channel)
    H,P=m.H,m.P;index=[(i,s) for i,e in enumerate(val) for s in range(len(e['frames'])-H-P+1)];rng=np.random.default_rng(args.seed);chosen=rng.choice(len(index),min(args.windows,len(index)),replace=False);outs=[[] for _ in range(P)];tg=[[] for _ in range(P)];now=[]
    with torch.no_grad():
        for b in range(0,len(chosen),32):
            pick=[index[j] for j in chosen[b:b+32]];ctx=torch.stack([m.encoder(with_diff(val[i]['frames'][s:s+H]).unsqueeze(0))[0] for i,s in pick]);ids=np.stack([val[i]['actions'][s:s+H+P-1] for i,s in pick])
            pred=m.predictor(ctx,m.action_codes(torch.from_numpy(game.action_vector(ids)).unsqueeze(-2)))
            now.append(np.stack([val[i]['targets'][s+H-1] for i,s in pick]))
            for k in range(P):outs[k].append(read(pred[:,k]));tg[k].append(np.stack([val[i]['targets'][s+H+k] for i,s in pick]))
    imagined=[dict(step=k+1,**score(torch.cat(outs[k]),np.concatenate(tg[k]))) for k in range(P)];s3=imagined[2];N=np.concatenate(now)
    for k in range(P):  # amendment 5: forecast error in pixels against "the ball stays where it is now", on windows where the ball is drawn now and at step k
        o=torch.cat(outs[k]).numpy();t=np.concatenate(tg[k]);both=(N[:,3]>0)&(t[:,3]>0);imagined[k].update(ball_forecast_error_px=float(np.abs(o[both,ax]-t[both,ax]).mean()*px),ball_stays_put_error_px=float(np.abs(N[both,ax]-t[both,ax]).mean()*px),forecast_windows=int(both.sum()))
    forecast=bool(all(imagined[k]['ball_forecast_error_px']<imagined[k]['ball_stays_put_error_px'] for k in (0,3,7)))
    gate=bool(real[axname+'_r2']>=0.5 and real['paddle_r2']>=0.5 and s3[axname+'_r2']>=0.25 and s3['paddle_r2']>=0.25)
    torch.save(dict(head=head.state_dict(),mu=mu,sd=sd,checkpoint=str(Path(args.run)/args.checkpoint),checkpoint_sha256=ck),out/'head.pt')
    res=dict(replay_exact=dict(train=ok1,validation=ok2),train_frames=int(len(Z)),real_validation=real,imagined_by_step=imagined,object_gate_passes=gate,forecast_check_passes=forecast,seconds=round(time.time()-t0,1));(out/'results.json').write_text(json.dumps(res,indent=2));print(json.dumps({k:v for k,v in res.items() if k!='imagined_by_step'}));[print(i['step'],axname,'r2',round(i[axname+'_r2'],3),'paddle r2',round(i['paddle_r2'],3),'forecast px',round(i['ball_forecast_error_px'],1),'stays-put px',round(i['ball_stays_put_error_px'],1)) for i in imagined]
if __name__=='__main__':main()
