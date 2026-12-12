"""Protocol v3 amendment 6: the changed-block map loss (--moving) and the 140px Pong recipe."""
import argparse,sys
from pathlib import Path
import numpy as np,pytest,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'benchmark'),str(ROOT/'blog_experiments')]

def _dot(positions,size=140):
    f=torch.zeros(1,len(positions),size,size,6,dtype=torch.uint8);f[...,:3]=40
    for t,(y,x) in enumerate(positions):f[0,t,y:y+2,x:x+2,:3]=236
    return f

def test_moving_targets_mark_only_the_blocks_a_small_object_left_and_entered():
    from train_jepa_v2 import moving_targets
    y=moving_targets(_dot([(10,10),(10,10),(32,71),(32,71)]),5);assert y.shape==(1,3,28*28)
    assert y[0,0].sum()==0 and y[0,2].sum()==0                      # nothing moved between identical frames
    on=set(y[0,1].nonzero().flatten().tolist());assert on=={2*28+2,6*28+14}  # old block (row 2, col 2) and new block (row 6, col 14)
    faint=_dot([(10,10),(10,10)]);faint[0,1,50,50,:3]=50;assert moving_targets(faint,5).sum()==0  # a 10/255 flicker is below the threshold
    assert moving_targets(torch.zeros(2,4,84,84,3,dtype=torch.uint8),5).shape==(2,3,16*16)  # 84 = 16 blocks of 5, remainder dropped

def test_moving_loss_cannot_be_minimised_by_a_constant_and_reaches_both_latents():
    from train_jepa_v2 import moving_targets,moving_losses
    torch.manual_seed(0);rng=np.random.default_rng(0);f=_dot([tuple(rng.integers(5,130,2)) for _ in range(11)]);H=3;y=moving_targets(f,5)
    class Const(torch.nn.Module):
        def __init__(s,c):super().__init__();s.c=c
        def forward(s,z):return torch.full((*z.shape[:-1],784),s.c)
    z=torch.zeros(1,11,192);zh=torch.zeros(1,8,192);floor=min(sum(moving_losses(Const(c),z,zh,f,H,5)).item() for c in np.linspace(-8,8,65))
    class Oracle(torch.nn.Module):
        def forward(s,z):return (y*40-20) if z.shape[1]==10 else (y[:,H-1:]*40-20)
    best=sum(moving_losses(Oracle(),z,zh,f,H,5)).item();assert best<1e-6 and floor>0.5  # every constant logit stays far above the informed answer
    head=torch.nn.Linear(192,784);z=torch.randn(1,11,192,requires_grad=True);zh=torch.randn(1,8,192,requires_grad=True);r,i=moving_losses(head,z,zh,f,H,5);(r+i).backward()
    assert z.grad[0,1:].abs().sum()>0 and z.grad[0,0].abs().sum()==0 and zh.grad.abs().sum()>0   # real frames 1..W-1 and every predicted latent get gradient

def test_moving_flag_is_off_by_default_and_recipe_a_builds_no_extra_head():
    src=(ROOT/'benchmark/train_jepa_v2.py').read_text()
    assert "ap.add_argument('--moving',type=float,default=0." in src and "if args.moving>0 else None" in src and "if mov is not None:mr,mi=moving_losses" in src
    assert all(w not in l for l in src.splitlines() if 'moving_losses(' in l or 'def moving_targets' in l for w in ('reward','score','lives'))

def test_140px_model_has_100_patches_and_the_same_parameter_layout():
    pytest.importorskip('ale_py')
    from train_jepa_v2 import build
    from benchmark import games as G
    ns=lambda s:argparse.Namespace(frame_size=s,context=3,horizon=8,diff=True,action_add=False,no_stopgrad=False,ema=0.0)
    g=G.make('atari_pong');_,m,_=build(g,ns(140));_,m84,_=build(g,ns(84))
    assert m.encoder.vit.patch_embed.num_patches==100 and m84.encoder.vit.patch_embed.num_patches==36 and m.encoder.vit.pos_embed.shape[1]==101
    assert m.param_report()['total']-m84.param_report()['total']==(100-36)*192
    z=m.encoder(torch.zeros(1,2,140,140,6,dtype=torch.uint8));assert z.shape==(1,2,192)
