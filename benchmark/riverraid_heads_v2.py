"""PROTOCOL_v3 amendment 19 (benchmark/PROTOCOL_v3_amendment19_riverraid_fixes.md): River Raid readout targets v2
and their head. A separate file so that benchmark/atari_heads.py (amendments 1-11, other games) keeps its hash;
amendment 9's targets (version 1) stay where they are, unchanged.

Targets, from console pixel colours only (no score, reward, lives or emulator memory), 14 numbers per frame:
  0 jet x | 1,2 water left/right edge at the jet's own rows | 3,4 the same 1-16 rows ahead | 5,6 the same 17-32 rows
  ahead | 7,8 nearest shootable object ahead: x, bottom row | 9 jet drawn | 10,11,12 water found in the three bands |
  13 object drawn.          x as a fraction of 160, rows as a fraction of 210; 9-13 are 0/1 (the head gives logits).
.venv/bin/python benchmark/riverraid_heads_v2.py --run benchmark/runs/s1_atari_riverraid_combo_h8_v1 --checkpoint checkpoint_12000.pt --out benchmark/runs/s3_atari_riverraid_heads_v2
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch,torch.nn as nn
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
NAME='atari_riverraid'
WATER=np.array((45,50,184),np.uint8);JET=np.array((232,232,74),np.uint8)
FUEL=(np.array((214,92,92),np.uint8),np.array((214,214,214),np.uint8));BANK=(np.array((110,156,66),np.uint8),np.array((53,95,24),np.uint8))
NEAR,FAR,MINRUN,MINOBJ=16,32,8,16
NAMES=['jet_x','left_own','right_own','left_near','right_near','left_far','right_far','object_x','object_y','jet_drawn','water_own','water_near','water_far','object_drawn']
# regression output -> (index of the 0/1 target that says it is defined, pixels per unit)
MASK={0:(9,160),1:(10,160),2:(10,160),3:(11,160),4:(11,160),5:(12,160),6:(12,160),7:(13,160),8:(13,210)}
FLAGS=[9,10,11,12,13];OUT=len(NAMES)

def jet_of(f):
    """(x centre, top row, bottom row) of the jet when it is drawn whole: 30-60 jet-yellow pixels in rows 140-162
    (explosions, respawn flashes and the empty screen fall outside that), else None."""
    ys,xs=np.where((f[140:163,8:160]==JET).all(-1))
    if not 30<=len(xs)<=60:return None
    return float(xs.mean()+8),int(ys.min()+140),int(ys.max()+140)

def field(f,top,bottom):
    """Play field rows 2..bottom, columns 8..159, as three masks. water: the water colour and jet-yellow (the jet and
    its missile). shootable: anything that is neither water nor bank green and has water somewhere to its left and
    somewhere to its right in its own row (ship, helicopter, jet, fuel depot; explosion debris too). solid: the rest
    (bank, houses, road, an unshot bridge). The house windows share the depot's white, so colour alone cannot tell a
    depot from a house; being inside the river does."""
    a=f[2:bottom+1,8:160];eq=lambda c:(a==c).all(-1);blue=eq(WATER);water=blue|eq(JET);bank=eq(BANK[0])|eq(BANK[1])
    inriver=np.logical_or.accumulate(blue,1)&np.logical_or.accumulate(blue[:,::-1],1)[:,::-1];shoot=~water&~bank&inriver
    return water,~water&~shoot,shoot

def edges(solid_rows,x):
    """Left and right edge (screen x) of the run of MINRUN+ columns free of `solid` in every row that contains the
    jet's column, else the nearest such run; None when there is none (a bridge spans the river)."""
    idx=np.where(~solid_rows.any(0))[0]
    runs=[r for r in np.split(idx,np.where(np.diff(idx)>1)[0]+1) if len(r)>=MINRUN] if len(idx) else []
    if not runs:return None
    r=min(runs,key=lambda r:0 if r[0]+8<=x<=r[-1]+8 else min(abs(r[0]+8-x),abs(r[-1]+8-x)));return float(r[0]+8),float(r[-1]+8)

def riverraid_targets_v2(f):
    t=np.zeros(OUT,np.float32);j=jet_of(f)
    if j is None:return t
    x,top,bottom=j;clear,solid,shoot=field(f,top,bottom);r=top-2;t[0]=x/160;t[9]=1  # r: field row of the jet's top row
    for k,(lo,hi) in enumerate(((r,bottom-2+1),(r-NEAR,r),(r-FAR,r-NEAR))):
        e=edges(solid[max(0,lo):hi],x) if hi>max(0,lo) else None
        if e:t[1+2*k],t[2+2*k]=e[0]/160,e[1]/160;t[10+k]=1
    ys,xs=np.where(shoot[:r])
    if len(ys):  # vertical clusters of shootable rows (gaps up to 3 rows), nearest first; one with fewer than MINOBJ pixels in its lowest 11 rows is explosion debris and is skipped
        rows=np.unique(ys)
        for c in reversed(np.split(rows,np.where(np.diff(rows)>3)[0]+1)):
            sel=(ys<=c[-1])&(ys>=max(c[0],c[-1]-10))
            if sel.sum()>=MINOBJ:t[7]=(xs[sel].mean()+8)/160;t[8]=(c[-1]+2)/210;t[13]=1;break
    return t

def replay(run,part,skip,size,limit):
    """Replay recorded episodes from seed + actions; frames come from the recording, targets from the replayed screens.
    `close` says whether every replayed frame is within 1 intensity level of the recorded one (the resize rounds
    differently on the machine that recorded them)."""
    from benchmark import games as G
    proto=json.loads((run/'protocol.json').read_text());base=proto['collection']['train_seeds'][0] if part=='train' else proto['collection']['validation_seeds'][0];game=G.make(NAME,frames_per_decision=skip);eps=[];close=True
    with np.load(run/f'{part}.npz') as z:
        n=min(limit,len([k for k in z.files if k.endswith('_actions')]))
        for i in range(n):
            fr,ac=z[f'{i}_frames'],z[f'{i}_actions'];game.reset(base+i);t=[riverraid_targets_v2(game.screen())];close&=bool(np.abs(game.view(size).astype(np.int16)-fr[0]).max()<=1)
            for j,a in enumerate(ac):game.step(int(a));t.append(riverraid_targets_v2(game.screen()));close&=bool(np.abs(game.view(size).astype(np.int16)-fr[j+1]).max()<=1)
            eps.append(dict(frames=fr,actions=ac.astype(np.int64),targets=np.stack(t)))
    return eps,close

def make_head():return nn.Sequential(nn.Linear(192,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,OUT))

def head_loss(o,t,flag_weight=1.0):
    l=sum((((o[:,i]-t[:,i])**2)*t[:,m]).mean() for i,(m,_) in MASK.items());return l+flag_weight*sum(nn.functional.binary_cross_entropy_with_logits(o[:,i],t[:,i]) for i in FLAGS)

def r2(pred,true):return float(1-((pred-true)**2).sum()/max(((true-true.mean())**2).sum(),1e-12))

def score(o,t):
    """R2 of each regression output on the frames where it is defined, accuracy of each flag."""
    out={}
    for i,(m,_) in MASK.items():
        on=t[:,m]>0;out[NAMES[i]+'_r2']=r2(o[on,i],t[on,i]) if on.sum()>1 else None
    for i in FLAGS:out[NAMES[i]+'_accuracy']=float(((o[:,i]>0)==(t[:,i]>0)).mean());out[NAMES[i]+'_share']=float((t[:,i]>0).mean())
    out['frames']=int(len(t));return out

def main():
    from train_jepa_v2 import make_model_v2
    from benchmark import games as G
    from benchmark.atari_heads import with_diff,encode_episode
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--checkpoint',required=True);ap.add_argument('--out',required=True);ap.add_argument('--episodes',type=int,default=48);ap.add_argument('--epochs',type=int,default=30);ap.add_argument('--seed',type=int,default=0);ap.add_argument('--windows',type=int,default=1024);ap.add_argument('--flag-weight',type=float,default=1.0);args=ap.parse_args()
    run=ROOT/args.run;out=ROOT/args.out;assert not out.exists(),f'{out} exists: every run gets a new versioned directory';out.mkdir(parents=True);torch.set_num_threads(4);torch.manual_seed(args.seed);t0=time.time()
    saved=torch.load(run/args.checkpoint,map_location='cpu',weights_only=False);m,a=make_model_v2(saved);assert saved['protocol']['game']==NAME;game=G.make(NAME,frames_per_decision=a.skip)
    sources=[Path(__file__),ROOT/'benchmark/atari_heads.py',ROOT/'benchmark/games.py',ROOT/'benchmark/train_jepa_v2.py',ROOT/'aqmario/model.py'];ck=hashlib.sha256((run/args.checkpoint).read_bytes()).hexdigest()
    (out/'protocol.json').write_text(json.dumps(dict(protocol='benchmark/PROTOCOL_v3_amendment19_riverraid_fixes.md',args=vars(args),checkpoint_sha256=ck,outputs=NAMES,targets='pixel colours on replayed console screens; no reward, score, lives or emulator memory',forecast='amendment 5 per target: imagined error below stays-put error at steps 1, 4, 8, on windows where the target is defined now and at that step',sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
    train,ok1=replay(run,'train',a.skip,a.frame_size,args.episodes);val,ok2=replay(run,'validation',a.skip,a.frame_size,16)
    Z=torch.cat([encode_episode(m,a,e['frames']) for e in train]);T=torch.from_numpy(np.concatenate([e['targets'] for e in train]));head=make_head();opt=torch.optim.AdamW(head.parameters(),1e-3,weight_decay=1e-4);mu,sd=Z.mean(0),Z.std(0)+1e-6;g=torch.Generator().manual_seed(args.seed)
    for ep in range(args.epochs):
        perm=torch.randperm(len(Z),generator=g)
        for i in range(0,len(perm),256):
            b=perm[i:i+256];l=head_loss(head((Z[b]-mu)/sd),T[b],args.flag_weight);opt.zero_grad();l.backward();opt.step()
    head.eval();read=lambda z:head((z-mu)/sd).detach()
    Zv=[encode_episode(m,a,e['frames']) for e in val];Tv=np.concatenate([e['targets'] for e in val]);real=score(read(torch.cat(Zv)).numpy(),Tv)
    H,P=m.H,m.P;index=[(i,s) for i,e in enumerate(val) for s in range(len(e['frames'])-H-P+1)];rng=np.random.default_rng(args.seed);chosen=rng.choice(len(index),min(args.windows,len(index)),replace=False);outs=[[] for _ in range(P)];tg=[[] for _ in range(P)];now=[]
    with torch.no_grad():
        for b in range(0,len(chosen),32):
            pick=[index[j] for j in chosen[b:b+32]];ctx=torch.stack([m.encoder(with_diff(val[i]['frames'][s:s+H]).unsqueeze(0))[0] for i,s in pick]);ids=np.stack([val[i]['actions'][s:s+H+P-1] for i,s in pick])
            pred=m.predictor(ctx,m.action_codes(torch.from_numpy(game.action_vector(ids)).unsqueeze(-2)));now.append(np.stack([val[i]['targets'][s+H-1] for i,s in pick]))
            for k in range(P):outs[k].append(read(pred[:,k]));tg[k].append(np.stack([val[i]['targets'][s+H+k] for i,s in pick]))
    N=np.concatenate(now);imagined=[]
    for k in range(P):
        o=torch.cat(outs[k]).numpy();t=np.concatenate(tg[k]);row=dict(step=k+1,**score(o,t))
        for i,(mk,px) in MASK.items():
            both=(N[:,mk]>0)&(t[:,mk]>0);row[NAMES[i]+'_forecast_px']=float(np.abs(o[both,i]-t[both,i]).mean()*px) if both.any() else None;row[NAMES[i]+'_stays_put_px']=float(np.abs(N[both,i]-t[both,i]).mean()*px) if both.any() else None;row[NAMES[i]+'_windows']=int(both.sum())
        imagined.append(row)
    forecast={NAMES[i]:bool(all(imagined[k][NAMES[i]+'_forecast_px']<imagined[k][NAMES[i]+'_stays_put_px'] for k in (0,3,7))) for i in MASK}
    torch.save(dict(head=head.state_dict(),mu=mu,sd=sd,checkpoint=str(Path(args.run)/args.checkpoint),checkpoint_sha256=ck,outputs=NAMES),out/'head.pt')
    res=dict(replay_within_1_level=dict(train=ok1,validation=ok2),train_frames=int(len(Z)),real_validation=real,imagined_by_step=imagined,forecast_check_passes=forecast,seconds=round(time.time()-t0,1));(out/'results.json').write_text(json.dumps(res,indent=2))
    print(json.dumps({k:v for k,v in res.items() if k!='imagined_by_step'},indent=1))
    for r in imagined:print(r['step'],' '.join(f"{NAMES[i]} {r[NAMES[i]+'_forecast_px']:.1f}/{r[NAMES[i]+'_stays_put_px']:.1f}" for i in MASK))
if __name__=='__main__':main()
