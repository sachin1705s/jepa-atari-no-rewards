"""What does a MinAtar JEPA latent encode? Report-only linear probes from the frozen latent to two
PIXEL-DERIVED quantities (no simulator state): the player's row/column (palette colour of channel 0) and
the occupancy of every other grid cell (any non-player colour). Ridge probes are fit on half the
validation episodes and scored (R^2) on the other half; a PCA-of-pixels baseline with the same
dimension shows what a trivial linear embedding would give. Nothing here enters any loss or any player.
.venv/bin/python benchmark/diag_freeway_latent.py --run benchmark/runs/jepa_freeway_v1 --out benchmark/runs/diag_freeway_latent_v1
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments')]
from benchmark import games as G
from scale_frozen_predictor import make_model
from selfsupervised_breakout import load_visual_episodes

def cells(frame):
    """70px composite -> 10x10 grid of palette indices (-1 empty)."""
    g=frame[:,3::7,3::7]  # cell centres of every frame (N,10,10,3)
    return g

def targets(game,frames):
    pal=game.palette;player=pal[0]
    g=cells(frames)  # (N,10,10,3)
    pm=np.all(g==player,-1)  # player mask
    occ=np.any(g!=0,-1)&~pm  # other objects
    rows=np.where(pm.any(2).any(1),(pm.any(2)*np.arange(10)).max(1),-1).astype(float)
    cols=np.where(pm.any(1).any(1),(pm.any(1)*np.arange(10)).max(1),-1).astype(float)
    return rows,cols,occ.reshape(len(frames),-1).astype(np.float32)

def ridge_r2(Xtr,ytr,Xte,yte,lam=1.0):
    mu=Xtr.mean(0);sd=Xtr.std(0)+1e-6;Xtr=(Xtr-mu)/sd;Xte=(Xte-mu)/sd
    A=Xtr.T@Xtr+lam*np.eye(Xtr.shape[1]);W=np.linalg.solve(A,Xtr.T@(ytr-ytr.mean(0)))
    pred=Xte@W+ytr.mean(0);ss=((yte-yte.mean(0))**2).sum(0);res=((yte-pred)**2).sum(0)
    r2=1-res/np.maximum(ss,1e-9);return r2

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
    out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False);run=ROOT/args.run;proto=json.loads((run/'protocol.json').read_text());game=G.make(proto['game'])
    model=make_model(torch.load(run/'checkpoint.pt',weights_only=False,map_location='cpu'))
    eps=load_visual_episodes(run/'validation.npz');half=len(eps)//2
    def embed(es):
        fr=np.concatenate([e['frames'] for e in es]);
        with torch.no_grad():z=torch.cat([model.encoder(torch.from_numpy(fr[i:i+64])) for i in range(0,len(fr),64)]).numpy()
        return fr,z
    ftr,ztr=embed(eps[:half]);fte,zte=embed(eps[half:])
    rtr,ctr,otr=targets(game,ftr);rte,cte,ote=targets(game,fte)
    # pixel-PCA baseline with the latent's dimension
    px=ftr.reshape(len(ftr),-1).astype(np.float32)/255;mu=px.mean(0);U,S,Vt=np.linalg.svd(px-mu,full_matrices=False);k=ztr.shape[1];P=Vt[:k].T
    ptr=(px-mu)@P;pte=(fte.reshape(len(fte),-1).astype(np.float32)/255-mu)@P
    rep={}
    for name,(Xtr,Xte) in dict(latent=(ztr,zte),pixel_pca=(ptr,pte)).items():
        keep=(rtr>=0);keep2=(rte>=0)
        r_row=float(ridge_r2(Xtr[keep],rtr[keep,None],Xte[keep2],rte[keep2,None])[0]);r_col=float(ridge_r2(Xtr[keep],ctr[keep,None],Xte[keep2],cte[keep2,None])[0])
        occ=ridge_r2(Xtr,otr,Xte,ote);active=ote.std(0)>0.05
        rep[name]=dict(player_row_r2=r_row,player_col_r2=r_col,occupancy_r2_mean_active_cells=float(occ[active].mean()),occupancy_r2_median_active_cells=float(np.median(occ[active])),active_cells=int(active.sum()))
    eig=np.linalg.eigvalsh(np.cov(zte.T)).clip(0);rep['effective_rank_validation']=float(eig.sum()**2/(eig**2).sum())
    rep.update(game=proto['game'],run=args.run,checkpoint_sha256=hashlib.sha256((run/'checkpoint.pt').read_bytes()).hexdigest(),fit_frames=int(len(ftr)),test_frames=int(len(fte)),method='ridge lambda=1 on standardised features; targets derived from pixels only (palette colours at cell centres)',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),started=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out/'report.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=1))
if __name__=='__main__':main()
