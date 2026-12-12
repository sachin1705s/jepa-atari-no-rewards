"""Amendment 9: River Raid readout targets and the planner's cost."""
import sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from benchmark.atari_heads import riverraid_targets,TARGETS,AXIS
from benchmark.riverraid_play import cost_of,NO_LANE
W,J,BANK=(45,50,184),(232,232,74),(110,156,66)
def screen(jet=80):
    f=np.zeros((210,160,3),np.uint8);f[2:163,8:160]=BANK;f[2:163,48:112]=W;f[146:160,jet-3:jet+4]=J;return f
def test_lane_is_the_river_and_jet_is_read():
    t=riverraid_targets(screen());assert t[3]==1 and t[4]==1 and abs(t[0]*160-79.5)<0.01 and abs(t[1]*160-64)<0.01 and abs(t[2]*160-80)<0.01
def test_no_jet_means_no_lane():
    f=screen();f[146:160]=np.where((f[146:160]==J).all(-1,keepdims=True),np.array(W,np.uint8),f[146:160]);t=riverraid_targets(f);assert t[3]==0 and t[4]==0
def test_bridge_means_no_lane():
    f=screen();f[130:136,8:160]=(120,120,120);t=riverraid_targets(f);assert t[3]==0 and t[4]==1
def test_own_missile_is_clear_and_enemy_splits_the_lane():
    f=screen();f[130:138,80]=J;assert abs(riverraid_targets(f)[1]*160-64)<0.01
    f=screen(60);f[125:132,84:92]=(0,0,0);t=riverraid_targets(f);assert abs(t[1]*160-36)<0.01 and t[0]*160<70
def test_registered():
    assert TARGETS['atari_riverraid'] is riverraid_targets and AXIS['atari_riverraid'][0]==0
def test_cost_charges_missing_lane_so_a_crash_is_never_free():
    o=torch.zeros(3,8,4);o[...,2]=0.5;o[0,:,0]=0.5;o[0,:,3]=1;o[1,:,0]=0.6;o[1,:,3]=1;o[2,:,3]=-1
    c=cost_of(o);assert c[0]==0 and abs(float(c[1])-8*0.01)<1e-6 and abs(float(c[2])-8*NO_LANE)<1e-6 and c[2]>c[1]
