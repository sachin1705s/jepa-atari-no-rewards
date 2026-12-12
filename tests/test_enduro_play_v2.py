"""Amendment 20: the Enduro planner's hold length and brake buttons, without loading a model."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from benchmark.enduro_play_v2 import EnduroPlannerV2,BRAKE
from benchmark.enduro_play import EnduroPlanner
class M:P=8;H=3
class A:frame_size=84
class Game:
    action_names={0:'noop',1:'fire',2:'right',3:'left',4:'down',5:'downright',6:'downleft',7:'rightfire',8:'leftfire'}
    def view(self,size):return np.zeros((size,size,3),np.uint8)
def make(min_hold,brake):
    p=EnduroPlannerV2.__new__(EnduroPlannerV2);p.m=M();p.a=A();p.bank=64;p.shuffled=False;p.min_hold=min_hold;p.brake=brake;p.start(Game(),0);return p
runs=lambda q:[len(r) for r in np.split(q,np.where(np.diff(q)!=0)[0]+1)]
def test_default_is_amendment_7s_bank():
    p=make(2,False);b=p.plans();assert p.moves==[1,7,8] and b.shape==(64,8) and (b[0]==1).all() and all(min(runs(q)[:-1] or [2])>=2 for q in b)
    base=EnduroPlanner.__new__(EnduroPlanner);base.m=M();base.a=A();base.bank=64;base.min_hold=2;base.start(Game(),0);assert np.array_equal(base.plans(),b)
def test_one_step_holds_appear_with_min_hold_1():
    assert any(1 in runs(q)[:-1] for q in make(1,False).plans())
def test_brake_adds_three_buttons_after_the_first_three():
    p=make(1,True);b=p.plans();assert p.moves==[1,7,8,4,5,6] and (b[0]==1).all() and (b[5]==6).all() and set(np.unique(b))<={1,7,8,4,5,6} and len(BRAKE)==3
