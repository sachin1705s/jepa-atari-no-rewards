"""Amendment 15 part C: the lost-life diagnostic's pixel reads, labels and summary."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'benchmark')]
from benchmark import diag_breakout_lives as D
RED=(200,72,72)
def screen(ball=None,pad=80):
    f=np.zeros((210,160,3),np.uint8);f[57:63,8:152]=RED  # a red brick row above row 93 must not be read as the ball
    if pad is not None:f[189:193,pad-8:pad+8]=RED
    if ball is not None:f[ball[1]:ball[1]+4,ball[0]:ball[0]+2]=RED
    return f
def test_reads_ball_and_paddle_from_pixels():
    bx,by,px,w=D.read(screen((40,120),pad=100));assert abs(bx-40.5)<1e-6 and abs(by-121.5)<1e-6 and abs(px-99.5)<1e-6 and w==16
def test_no_ball_and_bricks_are_not_a_ball():
    bx,by,px,w=D.read(screen(None));assert bx is None and by is None and w==16
def test_ball_overlapping_paddle_rows_does_not_move_the_paddle():
    f=screen(None,pad=100);f[186:190,30:32]=RED;bx,by,px,w=D.read(f);assert abs(px-99.5)<1e-6 and w==16 and bx is not None
def test_labels():
    base=dict(returns_this_life=0,decisions_since_serve=24,miss_gap_px=11.0)
    assert D.classify(base)=='at_the_serve'
    assert D.classify(dict(base,returns_this_life=2,decisions_since_serve=90,miss_gap_px=8.0))=='near_miss'
    assert D.classify(dict(base,returns_this_life=2,decisions_since_serve=90,miss_gap_px=8.5))=='far_miss'
    assert D.classify(dict(base,decisions_since_serve=60,miss_gap_px=3.0))=='near_miss'  # no return but long after the serve
    assert D.classify(dict(base,miss_gap_px=None))=='ball_not_seen'
def test_replay_matches_a_recorded_game_and_counts_five_lives():
    import json
    r=json.loads((ROOT/'benchmark/runs/s3_atari_breakout_play_v5/results.json').read_text())['rows']['jepa'][0]
    g=D.analyse(r['seed'],r['actions']);assert g['score']==r['score'] and g['decisions']==r['decisions'] and g['lives_lost']==5 and g['brick_hits']>0
    assert all(l['paddle_width'] in (8,16) for l in g['lives']) and [l['decision'] for l in g['lives']]==sorted(l['decision'] for l in g['lives'])
    s=D.summarise([g]);assert sum(s['labels'].values())==5 and abs(sum(s['label_share'].values())-1)<1e-9
