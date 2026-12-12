"""Real Atari adapters (round 3): deterministic resets, exact emulator branching, joystick-bit action codes."""
import sys
from pathlib import Path
import numpy as np,pytest
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'benchmark')]
pytest.importorskip('ale_py')
from benchmark import games as G
NAMES=list(G.ATARI_GAMES)

def test_atari_games_do_not_enter_the_v1_v2_registries():
    assert not set(NAMES)&set(G.GAMES) and not set(NAMES)&set(G.SEEDS) and set(NAMES)==set(G.ATARI_SEEDS)

@pytest.mark.parametrize('name',NAMES)
def test_reset_is_deterministic_and_frames_are_the_console_screen(name):
    rng=np.random.default_rng(1);g=G.make(name);g.reset(G.ATARI_SEEDS[name][0]);acts=[int(rng.integers(len(g.actions))) for _ in range(40)];a=[g.screen().copy()]
    for x in acts:g.step(x);a.append(g.screen().copy())
    h=G.make(name);h.reset(G.ATARI_SEEDS[name][0]);b=[h.screen().copy()]
    for x in acts:h.step(x);b.append(h.screen().copy())
    assert a[0].shape==(210,160,3) and g.rgb().shape==(70,70,3) and g.view(140).shape==(140,140,3)
    assert all(np.array_equal(x,y) for x,y in zip(a,b)) and g.total==h.total and g.steps==40

@pytest.mark.parametrize('name',NAMES)
def test_snapshot_restore_and_branching_leave_the_game_where_it_was(name):
    from diag_atari_action_pixels import branch,first_visible
    g=G.make(name);g.reset(G.ATARI_SEEDS[name][1]);rng=np.random.default_rng(2)
    for _ in range(60):g.step(int(rng.integers(len(g.actions))))
    before=(g.screen().copy(),g.total,g.steps,g.info());fr=branch(g,3,70);again=branch(g,3,70);fv=first_visible(g,16)
    assert len(fr)==len(g.actions) and all((x is None and y is None) or np.array_equal(x,y) for x,y in zip(fr,again))
    assert np.array_equal(g.screen(),before[0]) and (g.total,g.steps,g.info())==before[1:] and (fv is None or 1<=fv<=16)
    g.step(0);twin=G.make(name);twin.reset(G.ATARI_SEEDS[name][1]);rng=np.random.default_rng(2)
    for _ in range(60):twin.step(int(rng.integers(len(twin.actions))))
    twin.step(0);assert np.array_equal(g.screen(),twin.screen())

@pytest.mark.parametrize('name',NAMES)
def test_action_vector_is_joystick_bits(name):
    g=G.make(name);v=g.action_vector(np.array(g.actions));assert v.shape==(len(g.actions),6) and not v[0].any() and (v[:,5]==0).all()
    assert len({tuple(r) for r in v})==len(g.actions)  # every action has its own code
    for a in g.actions:
        n=g.action_names[a];assert [b for b,x in zip(G.ATARI_BITS,v[a]) if x]==[b for b in G.ATARI_BITS if b in n]
    assert g.parse_action('I choose '+g.action_names[len(g.actions)-1])==len(g.actions)-1

def test_gap_action_is_right_so_the_gap_gate_measures_a_real_move():
    for name in NAMES:
        g=G.make(name);assert g.action_names[g.gap_action]=='right' and g.gap_action!=0

@pytest.mark.parametrize('name',NAMES)
def test_screen_reading_players_return_valid_actions_and_record_aligned_episodes(name):
    from benchmark.atari_players import play,SCRIPTED
    g=G.make(name);e=play(g,G.ATARI_SEEDS[name][2],40,'scripted',0.2,record=True,size=84);again=play(g,G.ATARI_SEEDS[name][2],40,'scripted',0.2,record=True,size=84)
    assert e['frames'].shape==(e['decisions']+1,84,84,3) and e['frames'].dtype==np.uint8 and len(e['actions'])==len(e['reward'])==e['decisions']
    assert set(e['actions'])<=set(g.actions) and np.array_equal(e['frames'],again['frames']) and np.array_equal(e['actions'],again['actions'])
    assert int(SCRIPTED[name](g)) in g.actions

def test_breakout_and_enduro_players_beat_random_play():
    from benchmark.atari_players import play
    for name,skip in [('atari_breakout',4),('atari_enduro',8)]:
        g=G.make(name,frames_per_decision=skip);s=play(g,7000,600,'scripted')['score'];r=play(g,7000,600,'random')['score'];assert s>r,(name,s,r)
