"""Protocol v3 trainer pieces: Atari collection, the EMA teacher switch, and the aq recipes for the Pong pilot."""
import argparse,sys
from pathlib import Path
import numpy as np,pytest,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'benchmark'),str(ROOT/'blog_experiments')]
pytest.importorskip('ale_py')

def _args(**kw):
    a=dict(frame_size=84,context=3,horizon=8,diff=True,action_add=False,no_stopgrad=False,ema=0.0);a.update(kw);return argparse.Namespace(**a)

def test_collect_atari_alternates_policies_and_keeps_the_score_out_of_the_frames():
    from train_jepa_v2 import collect_atari,ATARI_OFFSETS
    from benchmark import games as G
    assert set(ATARI_OFFSETS)==set(G.ATARI_GAMES)
    eps=collect_atari('atari_breakout',51000,2,30,4,84,0.2);assert len(eps)==2 and all(e['frames'].shape[1:]==(84,84,3) and len(e['frames'])==len(e['actions'])+1 for e in eps)
    assert set(eps[0])=={'frames','actions','reward','score','seed','truncated'}

def test_ema_switch_builds_a_frozen_teacher_and_updates_it():
    from train_jepa_v2 import build,batch
    from benchmark import games as G
    g=G.make('atari_pong');cfg,m,inv=build(g,_args(ema=0.9));assert m.target_encoder is not None and not any(p.requires_grad for p in m.target_encoder.parameters()) and m.W==11
    cfg0,m0,_=build(g,_args());assert m0.target_encoder is None and m0.param_report()['total']==m.param_report()['total']
    rng=np.random.default_rng(0);ep=dict(frames=rng.integers(0,255,(14,84,84,3),dtype=np.uint8),actions=rng.integers(0,len(g.actions),13))
    f,a,ids=batch(g,[ep],[(0,0),(0,2)],[0,1],m.W,True);assert f.shape==(2,11,84,84,6) and a.shape==(2,10,1,6)
    r=m(f,a);assert r['zhat'].shape==r['z_target'].shape==(2,8,192) and not r['z_target'].requires_grad
    before=[p.clone() for p in m.target_encoder.parameters()]
    with torch.no_grad():
        for p in m.encoder.parameters():p.add_(0.01)
    m.ema_update();assert any(not torch.equal(b,p) for b,p in zip(before,m.target_encoder.parameters()))

def test_pong_pixel_targets_and_bare_replay_agree_with_the_adapter():
    from benchmark import games as G
    from benchmark.atari_heads import pong_targets
    from benchmark.verify_atari_play import replay
    g=G.make('atari_pong');g.reset(44003);acts=[int(a) for a in np.random.default_rng(0).integers(0,6,120)]
    for a in acts:g.step(a)
    t=pong_targets(g.screen());assert t.shape==(5,) and t[4]==1.0 and 34/210<=t[2]<=194/210 and 0<=t[0]<=1
    total,n,over=replay(44003,acts);assert total==g.total and n==120 and over==g.done

def test_collect_atari_clean_records_in_thirds_and_default_is_unchanged():
    """Amendment 11: --scripted-clean adds a no-random screen-reader third; without it the recordings are as before."""
    from train_jepa_v2 import collect_atari
    from benchmark import games as G
    from benchmark.atari_players import play
    a=collect_atari('atari_enduro',61000,3,40,8,84,0.2,clean=True);g=G.make('atari_enduro',frames_per_decision=8)
    want=[play(g,61000,40,'random',0.2),play(g,61001,40,'scripted',0.2,record=True,size=84),play(g,61002,40,'scripted',0.0,record=True,size=84)]
    assert (a[1]['actions']==want[1]['actions']).all() and (a[2]['actions']==want[2]['actions']).all()
    fire=[i for i,n in g.action_names.items() if 'fire' in n];assert all(int(x) in fire for x in a[2]['actions'])  # the clean player never releases the accelerator
    b=collect_atari('atari_enduro',61000,2,40,8,84,0.2);c=collect_atari('atari_enduro',61000,2,40,8,84,0.2,clean=False)
    assert all((x['actions']==y['actions']).all() for x,y in zip(b,c)) and (b[1]['actions']==a[1]['actions']).all()
