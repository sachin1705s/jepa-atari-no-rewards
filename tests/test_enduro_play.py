"""Amendment 7: Enduro readout targets and the planner's cost."""
import sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from benchmark.atari_heads import enduro_targets,enduro_targets_v2,TARGETS,TARGETS_V2,AXIS
from benchmark.enduro_play import cost_of,MARGIN

def screen():
    f=np.zeros((210,160,3),np.uint8);f[100:157,8:160]=(0,68,0);f[142:154,76:92]=(192,192,192);return f
def test_no_car_reads_only_the_player():
    t=enduro_targets(screen());assert t[3]==0 and t[4]==1 and abs(t[2]*160-83.5)<0.01
def test_car_ahead_is_located():
    f=screen();f[120:126,40:48]=(200,72,72);t=enduro_targets(f);assert t[3]==1 and abs(t[0]*160-43.5)<1.5 and abs(t[1]*210-125)<0.01
def test_players_own_grey_is_not_a_car():
    f=screen();f[138:142,76:92]=(192,192,192);assert enduro_targets(f)[3]==0
def test_thin_road_edge_is_not_a_car():
    f=screen();f[100:140,30]=(120,120,120);assert enduro_targets(f)[3]==0
def test_registered():
    assert TARGETS['atari_enduro'] is enduro_targets and AXIS['atari_enduro'][0]==0
def test_cost_counts_only_drawn_cars_inside_the_margin():
    o=torch.zeros(3,8,4);o[...,2]=0.5;o[0,:,0]=0.5;o[0,:,3]=1  # car in the player's column, drawn
    o[1,:,0]=0.5;o[1,:,3]=-1                                    # same column, not drawn
    o[2,:,0]=0.5+2*MARGIN;o[2,:,3]=1                            # drawn, far to the side
    c=cost_of(o);assert c[0]>0 and c[1]==0 and c[2]==0 and abs(float(c[0])-8*MARGIN**2)<1e-6

def test_v2_counts_night_tail_lights_and_ignores_grey():
    f=screen();f[100:157,8:160]=(0,0,0);f[142:154,76:92]=(192,192,192);f[110:112,60:62]=(184,70,162);f[110:112,64:66]=(184,70,162)  # two 2 px tail lights
    f[100:140,30]=(142,142,142);f[136:140,70:90]=(192,192,192)  # a grey road edge and the top of the player's car
    assert enduro_targets(f)[3]==0;t=enduro_targets_v2(f);assert t[3]==1 and abs(t[0]*160-62.5)<0.01 and abs(t[1]*210-111)<0.01 and TARGETS_V2['atari_enduro'] is enduro_targets_v2
def test_v2_agrees_with_v1_on_a_day_car():
    f=screen();f[120:126,40:48]=(200,72,72);a=enduro_targets(f);b=enduro_targets_v2(f);assert a[3]==b[3]==1 and abs(a[0]-b[0])*160<0.5 and a[1]==b[1]
