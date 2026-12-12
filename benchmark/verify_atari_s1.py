"""Independent check of a protocol-v3 stage-1 run (train_jepa_v2.py --game atari_*): source hashes still
match, every checkpoint loads, the four gates recomputed here from each checkpoint and validation.npz
(own loop over the same pre-registered 128 validation windows; train_jepa_v2.gate_metrics is not called)
reproduce gates.json, the selection rule re-applied gives the recorded checkpoint, and no label other
than frames/actions appears in the trainer's loss lines. Writes verification.json in the run directory.
.venv/bin/python benchmark/verify_atari_s1.py benchmark/runs/s1_atari_pong_combo_h8_v1
"""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from train_jepa_v2 import make_model_v2,GATES
from benchmark import games as G

def load_validation(path):
    with np.load(path) as z:
        n=len([k for k in z.files if k.endswith('_actions')]);return [dict(frames=z[f'{i}_frames'],actions=z[f'{i}_actions']) for i in range(n)]

@torch.no_grad()
def recompute(m,a,game,episodes,seed=99,n=128):
    H,W=m.H,m.W;data=[];index=[]
    for e in episodes:  # history padding: the first frame repeated H-1 times, noop actions
        data.append((np.concatenate([np.repeat(e['frames'][:1],H-1,0),e['frames']]),np.concatenate([np.zeros(H-1,dtype=int),e['actions']])))
    for i,(f,_) in enumerate(data):index+=[(i,s) for s in range(len(f)-W+1)]
    rng=np.random.default_rng(seed);chosen=rng.choice(len(index),min(n,len(index)),replace=False);err=[];per=[];shuf=[];gap=[];zs=[]
    def code(ids):return m.action_codes(torch.from_numpy(game.action_vector(ids)).unsqueeze(-2))
    for b in range(0,len(chosen),8):
        fr=np.stack([data[i][0][s:s+W] for i,s in (index[j] for j in chosen[b:b+8])]);ids=np.stack([data[i][1][s:s+W-1] for i,s in (index[j] for j in chosen[b:b+8])]).astype(np.int64)
        f=torch.from_numpy(fr)
        if a.diff:
            x=f.to(torch.int16);d=torch.zeros_like(x);d[:,1:]=(x[:,1:]-x[:,:-1]).abs();f=torch.cat([f,d.to(torch.uint8)],-1)
        z=m.encoder(f);ctx,tgt=z[:,:H],z[:,H:];right=ids.copy();right[:,H-1:]=game.gap_action;noop=ids.copy();noop[:,H-1:]=game.actions[0]
        pred=m.predictor(ctx,code(ids));bad=m.predictor(ctx,code(np.roll(ids,1,0)))
        err.append((pred-tgt).square().mean().item());per.append((ctx[:,-1:]-tgt).square().mean().item());shuf.append((bad-tgt).square().mean().item());gap.append((m.predictor(ctx,code(right))-m.predictor(ctx,code(noop))).square().mean().item());zs.append(tgt.flatten(0,1))
    eig=torch.linalg.eigvalsh(torch.cov(torch.cat(zs).T)).clamp_min(0);o=dict(prediction_mse=float(np.mean(err)),persistence_mse=float(np.mean(per)),shuffled_action_mse=float(np.mean(shuf)),action_gap=float(np.mean(gap)),effective_rank=float(eig.sum().square()/(eig.square().sum()+1e-12)))
    o['shuffled_over_true']=o['shuffled_action_mse']/max(o['prediction_mse'],1e-9);o['gap_over_true']=o['action_gap']/max(o['prediction_mse'],1e-9)
    o['passes']=bool(o['shuffled_over_true']>=GATES['shuffled_over_true'] and o['gap_over_true']>=GATES['gap_over_true'] and o['effective_rank']>=GATES['effective_rank'] and o['prediction_mse']<o['persistence_mse']);return o

def main():
    run=Path(sys.argv[1]);run=run if run.is_absolute() else ROOT/run;proto=json.loads((run/'protocol.json').read_text());res=json.loads((run/'results.json').read_text());torch.set_num_threads(4)
    assert proto['game'] in G.ATARI_GAMES;val=load_validation(run/'validation.npz');rows=[];ok=True
    for g in [g for g in res['gates'] if g['step']>0]:
        saved=torch.load(run/f"checkpoint_{g['step']}.pt",map_location='cpu',weights_only=False);m,a=make_model_v2(saved);game=G.make(proto['game'],frames_per_decision=a.skip);again=recompute(m,a,game,val)
        match=all(abs(again[k]-g[k])<=2e-3*max(1.0,abs(g[k])) for k in ['prediction_mse','persistence_mse','shuffled_action_mse','action_gap','effective_rank']) and again['passes']==g['passes'];ok&=match
        rows.append(dict(step=g['step'],recorded={k:g[k] for k in again},recomputed=again,match=bool(match)))
    passing=[r for r in rows if r['recomputed']['passes']];selected=max(passing,key=lambda r:r['recomputed']['shuffled_over_true'])['step'] if passing else None
    src=(ROOT/'benchmark/train_jepa_v2.py').read_text();loss_lines=[l.strip()[:160] for l in src.splitlines() if 'loss=' in l and 'losses' not in l and 'def ' not in l]
    rep=dict(run=str(run.relative_to(ROOT)) if ROOT in run.parents else str(run),game=proto['game'],source_changes=[p for p,h in proto['sources'].items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h],checkpoints=rows,gates_match=bool(ok),selected_recorded=res['selected_checkpoint'],selected_recomputed=selected,
             labels_in_loss=[w for w in ['reward','score','terminal','lives','x_pos','death'] if any(w in l for l in loss_lines)],validation_episodes=len(val),training_transitions=res['training_transitions'],training_seconds=res['training_seconds'],finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    rep['verified']=bool(ok and selected==res['selected_checkpoint'] and not rep['labels_in_loss']);(run/'verification.json').write_text(json.dumps(rep,indent=2))
    print(json.dumps({k:v for k,v in rep.items() if k!='checkpoints'},indent=1))
    for r in rows:print(r['step'],'match',r['match'],{k:round(v,4) if isinstance(v,float) else v for k,v in r['recomputed'].items()})
    print('VERIFIED' if rep['verified'] else 'FAILED');sys.exit(0 if rep['verified'] else 1)
if __name__=='__main__':main()
