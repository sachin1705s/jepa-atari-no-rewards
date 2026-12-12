"""Amendment 9: the frames-only arrival mask and weighted prediction loss, and the all-scripted collection policy."""
import sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
from train_jepa_v2 import arrival_mask,weighted_pred_loss,collect_all_scripted,with_diff
from benchmark import games as G
from benchmark.players import breakout_scripted

def _frame_with_ball(row,col):
    f=np.zeros((70,70,3),np.uint8);f[row*7:(row+1)*7,col*7:(col+1)*7]=G.Breakout.palette[1];return f

def test_arrival_mask_reads_future_ball_rows_only():
    H=3;blank=np.zeros((70,70,3),np.uint8)
    w_arrive=[blank]*H+[_frame_with_ball(3,4),_frame_with_ball(8,4)]+[blank]*3   # ball on row 8 in the future
    w_lost=[blank]*H+[blank]*4+[_frame_with_ball(9,1)]                            # ball on row 9 (lost) in the future
    w_none=[blank]*H+[_frame_with_ball(2,2)]*5                                     # ball high all window
    w_ctx=[_frame_with_ball(8,4)]*H+[_frame_with_ball(2,2)]*5                      # arrival only in the context
    f=torch.from_numpy(np.stack([np.stack(w) for w in (w_arrive,w_lost,w_none,w_ctx)]))
    assert arrival_mask(f,H).tolist()==[True,True,False,False]
    assert arrival_mask(with_diff(f),H).tolist()==[True,True,False,False]  # the diff channels are ignored

def test_weighted_loss_reduces_to_plain_mse_at_weight_zero_and_upweights_arrivals():
    zhat=torch.randn(4,8,16);zt=torch.randn(4,8,16);arr=torch.tensor([True,False,False,False])
    assert torch.allclose(weighted_pred_loss(zhat,zt,arr,0.0),torch.nn.functional.mse_loss(zhat,zt))
    per=(zhat-zt).square().mean((1,2));expect=(per[0]*5+per[1:].sum())/8
    assert torch.allclose(weighted_pred_loss(zhat,zt,arr,4.0),expect)

def test_all_scripted_collection_follows_the_scripted_player_at_zero_noise():
    eps=collect_all_scripted('breakout',1000,2,12,noise=0.0)
    assert len(eps)==2 and all(len(e['actions'])>0 for e in eps)
    for e in eps:
        g=G.make('breakout');g.reset(int(e['seed']))
        for a in e['actions']:assert int(a)==breakout_scripted(g);g.step(int(a))
