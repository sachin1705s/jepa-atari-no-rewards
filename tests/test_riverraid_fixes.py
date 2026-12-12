"""Amendment 19: River Raid readout targets v2, goal v2, plan bank, fuel gauge of player v2."""
import sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from benchmark.riverraid_heads_v2 import riverraid_targets_v2 as T2,NAMES,OUT,make_head,head_loss
from benchmark.riverraid_play_v2 import cost_v2,bank_of,CRASH,MARGIN,BANK_WEIGHT
from benchmark.riverraid_player_v2 import fuel_level,NEEDLE
from benchmark.atari_heads import riverraid_targets,TARGETS
W,J,BANK,GREY=(45,50,184),(232,232,74),(110,156,66),(142,142,142)
I={n:i for i,n in enumerate(NAMES)}
def screen(jet=80,left=48,right=112):
    f=np.zeros((210,160,3),np.uint8);f[163:]=GREY;f[2:163,8:160]=BANK;f[2:163,left:right]=W;f[146:156,jet-2:jet+3]=J;return f  # 50 jet pixels: a whole jet is 30-60
def test_jet_and_edges_in_all_three_bands():
    t=T2(screen());assert t[I['jet_drawn']]==1 and abs(t[I['jet_x']]*160-80)<0.01
    for b in ('own','near','far'):assert t[I['water_'+b]]==1 and abs(t[I['left_'+b]]*160-48)<0.01 and abs(t[I['right_'+b]]*160-111)<0.01
def test_narrowing_ahead_moves_only_the_far_band():
    f=screen();f[146-32:146-16,48:70]=BANK;t=T2(f);assert abs(t[I['left_far']]*160-70)<0.01 and abs(t[I['left_near']]*160-48)<0.01 and abs(t[I['left_own']]*160-48)<0.01
def test_no_jet_means_all_zero():
    f=screen();f[146:156][(f[146:156]==np.array(J,np.uint8)).all(-1)]=W;assert not T2(f).any()
def test_object_in_the_river_is_read_and_a_house_is_not():
    f=screen();assert T2(f)[I['object_drawn']]==0
    f[100:108,20:30]=(214,214,214);assert T2(f)[I['object_drawn']]==0  # house window on the bank: depot white, but no water to its left
    f[60:70,90:98]=(0,0,0);t=T2(f);assert t[I['object_drawn']]==1 and abs(t[I['object_x']]*160-93.5)<0.01 and abs(t[I['object_y']]*210-69)<0.01
def test_debris_is_skipped_and_the_next_object_up_is_taken():
    f=screen();f[60:70,90:98]=(0,0,0);f[120,60]=(200,200,0);f[122,64]=(200,200,0);t=T2(f);assert t[I['object_drawn']]==1 and abs(t[I['object_y']]*210-69)<0.01
def test_own_missile_is_water_and_bridge_removes_the_band():
    f=screen();f[100:140,80]=J;t=T2(f);assert t[I['object_drawn']]==0 and t[I['water_near']]==1
    f=screen();f[146-12:146-6,8:160]=GREY;t=T2(f);assert t[I['water_near']]==0 and t[I['water_far']]==1 and t[I['object_drawn']]==0
def test_version_1_is_untouched():
    assert TARGETS['atari_riverraid'] is riverraid_targets and len(riverraid_targets(screen()))==5
def plan(jet=80,obj=None,alive=True,left=48,right=111):
    o=torch.zeros(8,OUT);o[:,I['jet_x']]=jet/160;o[:,I['jet_drawn']]=1 if alive else -1
    for b in ('own','near','far'):o[:,I['left_'+b]]=left/160;o[:,I['right_'+b]]=right/160;o[:,I['water_'+b]]=1
    o[:,I['object_drawn']]=-1
    if obj is not None:o[:,I['object_x']]=obj/160;o[:,I['object_drawn']]=1
    return o
def test_goal_prefers_lining_up_and_charges_banks_and_crashes():
    c=cost_v2(torch.stack([plan(80,80),plan(80,95),plan(80,None),plan(52,None),plan(80,80,alive=False),plan(40,None)]))
    assert c[0]==0 and abs(float(c[1])-8*15**2)<1e-2 and c[2]==0
    assert abs(float(c[3])-8*BANK_WEIGHT*3*(MARGIN-4)**2)<1e-1  # 4 px from the left edge in three bands
    assert float(c[4])==8*CRASH and float(c[5])==8*CRASH and c[4]>=c[1]  # a crash is never cheaper than staying alive; beyond the edge is capped at the crash charge
def test_goal_caps_the_aim_term_so_far_objects_do_not_outweigh_a_bank():
    c=cost_v2(torch.stack([plan(80,160),plan(80,121)]));assert c[0]==c[1]==8*40**2
def test_bank_keeps_constant_plans_first_and_respects_min_hold():
    rng=np.random.default_rng(0);b=bank_of(rng,[1,11,12],8,64,2);assert b.shape==(64,8) and (b[0]==1).all() and (b[1]==11).all() and (b[2]==12).all()
    runs=lambda p:[len(r) for r in np.split(p,np.where(np.diff(p)!=0)[0]+1)]
    assert all(min(runs(p)[:-1] or [2])>=2 for p in b)
    b1=bank_of(np.random.default_rng(0),[1,11,12,13,16,17],8,64,1);assert (b1[5]==17).all() and set(np.unique(b1))<= {1,11,12,13,16,17} and any(1 in runs(p)[:-1] for p in b1)
def test_fuel_needle_is_read_from_its_own_colour_and_rows():
    f=screen();assert fuel_level(f)==1.0
    f[179:189,84:86]=NEEDLE;assert abs(fuel_level(f)-(84.5-69.5)/30)<1e-6
    f=screen();f[165:175,60:70]=J;assert fuel_level(f)==1.0  # score digits (jet yellow, rows 163-175) are not the gauge
def test_head_has_one_output_per_target_and_its_loss_ignores_undefined_targets():
    h=make_head();o=h(torch.zeros(4,192));assert o.shape==(4,OUT)
    t=torch.zeros(4,OUT);a=head_loss(torch.zeros(4,OUT),t);t2=t.clone();t2[:,I['object_x']]=0.9;assert abs(float(a)-float(head_loss(torch.zeros(4,OUT),t2)))<1e-7
