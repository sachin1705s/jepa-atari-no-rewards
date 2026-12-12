"""Amendment 17: the River Raid diagnostic's pixel readers."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from benchmark.diag_riverraid import jet_of,fuel_of,cause_of,lane_of,changed_share,summarise,NEEDLE_EMPTY,NEEDLE_FULL
W,J,BANK,NEEDLE=(45,50,184),(232,232,74),(110,156,66),(252,252,84)
def screen(jet=80,needle=99):
    f=np.zeros((210,160,3),np.uint8);f[2:163,8:160]=BANK;f[2:163,48:112]=W;f[146:160,jet-1:jet+2]=J;f[179:189,needle:needle+2]=NEEDLE;return f
def test_jet_is_read_whole_and_not_when_exploding():
    j=jet_of(screen());assert j is not None and abs(j[0]-80)<0.01 and j[1]==146 and j[2]==159
    f=screen();f[146:160]=np.where((f[146:160]==J).all(-1,keepdims=True),np.array(W,np.uint8),f[146:160]);f[150,80]=J;assert jet_of(f) is None
def test_fuel_reads_the_needle_not_the_score_digits():
    f=screen(needle=99);f[165:173,81:103]=J  # the score is drawn in the jet's yellow just above the gauge
    assert abs(fuel_of(f)-1.0)<0.01 and abs(fuel_of(screen(needle=84))-(84.5-NEEDLE_EMPTY)/(NEEDLE_FULL-NEEDLE_EMPTY))<0.01 and fuel_of(screen(needle=60))==0.0
def test_cause_bank_object_fuel_unknown():
    f=screen(jet=109);assert cause_of(f,jet_of(f),0.8)=='bank'
    f=screen();f[136:142,78:86]=(0,0,0);assert cause_of(f,jet_of(f),0.8)=='object'
    f=screen();assert cause_of(f,jet_of(f),0.8)=='unknown' and cause_of(f,jet_of(f),0.01)=='fuel'
def test_nearest_thing_wins():
    f=screen(jet=107);f[100:104,100:108]=(0,0,0);assert cause_of(f,jet_of(f),0.8)=='bank'  # bank 2 px beside, object 40+ rows ahead
def test_lane_matches_the_river():
    f=screen();c,w=lane_of(f,jet_of(f));assert abs(c-79.5)<0.01 and w==64
def test_changed_share_counts_blocks():
    a=np.zeros((3,20,20,3),np.uint8);a[1,0,0]=255;a[2]=a[1];mean,med=changed_share(a,5);assert abs(mean-(1/16)/2)<1e-9
def test_summarise_counts_causes_and_points():
    g=lambda s,c:dict(score=s,decisions=10,ended=True,lives_lost=[dict(decision=1,fuel=0.5,jet_x=80.0,cause=c)],events={'30':2,'80':1},steer_share=0.5,fire_share=1.0,slow_share=0.0,lane_offset_px=3.0,lane_width_px=60.0,jet_x_std=1.0,fuel_min=0.5,fuel_mean=0.7)
    s=summarise([g(100.0,'bank'),g(300.0,'object')]);assert s['mean']==200 and s['std']==100 and s['lives_lost_by_cause']=={'bank':1,'object':1} and s['points_per_game']=={'ship':60.0,'fuel_depot':80.0}
