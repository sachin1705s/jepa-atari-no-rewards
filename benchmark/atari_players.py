"""Rule-following players for the four real Atari games (round 3), used to RECORD training data and as the
"scripted" reference row. Each reads only the console screen (`game.screen()`, colours and positions of
pixels); none reads emulator memory, reward or lives. They are deliberately simple: the point is longer and
more varied recordings than random play gives, not strong play.
"""
import numpy as np

def _idx(game,name):
    for a,n in game.action_names.items():
        if n==name:return a
    raise KeyError(name)
def _where(f,color,r0,r1,c0=0,c1=160):
    ys,xs=np.where((f[r0:r1,c0:c1]==np.array(color,np.uint8)).all(-1));return ys+r0,xs+c0

def pong_scripted(game):
    """Move the green paddle (right side) toward the ball's row. In Pong 'right' moves the paddle up and 'left' down."""
    f=game.screen();by,bx=_where(f,(236,236,236),34,194);py,px=_where(f,(92,186,92),34,194,136,148)
    if len(by)==0 or len(py)==0:return _idx(game,'noop')
    d=by.mean()-py.mean()
    return _idx(game,'noop') if abs(d)<4 else _idx(game,'left' if d>0 else 'right')

def breakout_scripted(game):
    """Launch the ball when none is in flight; otherwise keep the paddle under it."""
    f=game.screen();by,bx=_where(f,(200,72,72),93,188,8,152);py,px=_where(f,(200,72,72),189,193,8,152)
    if len(bx)==0:return _idx(game,'fire')
    if len(px)==0:return _idx(game,'noop')
    d=bx.mean()-px.mean()
    return _idx(game,'noop') if abs(d)<4 else _idx(game,'right' if d>0 else 'left')

def enduro_scripted(game):
    """Hold the accelerator; steer away from the nearest car ahead that overlaps the player's column.
    A car is a run of 4+ adjacent pixels in a row that differ from that row band's commonest colour
    (the ground), which skips the one-pixel road edges and works in every weather palette."""
    f=game.screen();band=f[100:140,8:160];flat=band.reshape(-1,3);cols,counts=np.unique(flat,axis=0,return_counts=True);ground=cols[counts.argmax()]
    py,px=_where(f,(192,192,192),140,156,8,160);me=px.mean() if len(px) else 84.0
    odd=(band!=ground).any(-1);run=odd[:,:-3]&odd[:,1:-2]&odd[:,2:-1]&odd[:,3:];ys,xs=np.where(run)
    if len(ys):
        near=ys.max();cx=xs[ys>=near-4].mean()+8+1.5
        if abs(cx-me)<16:return _idx(game,'leftfire' if cx>=me else 'rightfire')
    return _idx(game,'fire')

_RR_WATER=np.array((45,50,184),np.uint8);_RR_JET=np.array((232,232,74),np.uint8);_RR_FUEL=(np.array((214,92,92),np.uint8),np.array((214,214,214),np.uint8));_RR_BANK=(np.array((110,156,66),np.uint8),np.array((53,95,24),np.uint8))
def riverraid_scripted(game):
    """Aim at the nearest thing in the water ahead and shoot it; fly over fuel depots instead of shooting them.
    Everything is read from pixel colours: water, the yellow jet, the two bank greens, the red/white depot, and the
    yellow needle of the fuel gauge. Anything else that touches water is an enemy (ship, helicopter, jet); anything
    else that does not (bridge, houses) is treated like bank. The jet steers to the column of the lowest enemy on
    screen (to the lowest depot instead when the gauge is under 60% and the depot is nearer), limited to columns it
    can slide to without touching bank at its own height; with nothing to aim at it takes the column with the most
    clear water ahead. It fires unless the next thing in its own column is a depot, and slows down over a depot
    while the tank is not full. No memory between frames."""
    f=game.screen();jy,jx=_where(f,tuple(_RR_JET),140,163,8,160)
    if len(jx)==0:return _idx(game,'fire')
    me=int(round(jx.mean()))-8;jh=int(jy.max())+1-int(jy.min());a=f[2:int(jy.max())+1,8:160].copy();a[-jh:][(a[-jh:]==_RR_JET).all(-1)]=_RR_WATER;eq=lambda c:(a==c).all(-1)
    fuel=eq(_RR_FUEL[0])|eq(_RR_FUEL[1]);bank=eq(_RR_BANK[0])|eq(_RR_BANK[1]);free=eq(_RR_WATER)|eq(_RR_JET)|fuel;H,n=free.shape
    def ahead(block):  # per column: rows of clear space counted up from the jet's bottom row
        b=block[::-1];return np.where(b.any(0),b.argmax(0),H)
    near=free.copy()
    for i in range(1,5):near[:,i:]|=free[:,:-i];near[:,:-i]|=free[:,i:]
    other=~free&~bank;enemy=other&near;solid=bank|(other&~near);d0=ahead(solid);d=d0.copy()
    for i in range(1,7):d[i:]=np.minimum(d[i:],d0[:-i]);d[:-i]=np.minimum(d[:-i],d0[i:])
    d=np.minimum(d,110);lo=hi=me
    while lo>0 and d[lo-1]>jh+6:lo-=1
    while hi<n-1 and d[hi+1]>jh+6:hi+=1
    x=lo+int((d[lo:hi+1]-2.0*np.abs(np.arange(lo,hi+1)-me)).argmax())
    gy,gx=_where(f,tuple(_RR_JET),163,176,8,160);level=1.0 if len(gx)==0 else float(np.clip((gx.mean()-60)/40,0,1))
    ey,ex=np.where(enemy);fy,fx=np.where(fuel&near);target=None
    if len(ey):target=int(round(ex[ey>=ey.max()-10].mean()))
    if level<0.6 and len(fy) and (target is None or fy.max()>ey.max()):target=int(round(fx[fy>=fy.max()-10].mean()))
    if target is not None:x=int(np.clip(target,lo,hi))
    col=a[:H-jh,max(0,me-2):me+3];rows=np.where((~((col==_RR_WATER).all(-1)|(col==_RR_JET).all(-1))).any(1))[0]
    fire=not (len(rows) and fuel[rows.max(),max(0,me-2):me+3].any());slow=ahead(fuel)[max(0,me-3):me+4].min()<jh+12 and level<0.95
    name=('down' if slow else '')+('' if abs(x-me)<2 else 'right' if x>me else 'left')+('fire' if fire else '')
    return _idx(game,name or 'noop')

SCRIPTED=dict(atari_pong=pong_scripted,atari_breakout=breakout_scripted,atari_enduro=enduro_scripted,atari_riverraid=riverraid_scripted)

def play(game,seed,cap,policy,noise=0.0,record=False,size=None):
    """One episode. policy 'random' or 'scripted' (with `noise` share of random actions). Returns score, decisions,
    and (record=True) frames at `size`, actions and rewards. The reward is archived for reporting only."""
    rng=np.random.default_rng(seed);game.reset(seed);fn=SCRIPTED[game.name];frames=[game.view(size)] if record else None;acts=[];rewards=[];done=False
    for t in range(cap):
        a=int(rng.integers(len(game.actions))) if policy=='random' or rng.random()<noise else int(fn(game))
        r,done=game.step(a);acts.append(a);rewards.append(r)
        if record:frames.append(game.view(size))
        if done:break
    out=dict(score=float(game.total),decisions=len(acts),ended=bool(done),seed=int(seed))
    if record:out.update(frames=np.array(frames),actions=np.array(acts),reward=np.array(rewards,np.float32))
    return out
