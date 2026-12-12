"""Pixel-derived progress signals and scripted image goals for the demo-free planner (protocol v2).
Every function here reads FRAMES ONLY (the player's own observation): no simulator state, RAM, reward
or termination flag. They supervise the tier-1 progress heads and build the tier-0 goal images.
MinAtar frames are the 70px composite (10x10 cells of 7px); Mario frames are the area-resized screen.
"""
import numpy as np
from benchmark import games as G

def cells(frames):
    """(N,70,70,3) composite -> (N,10,10,3) palette colours at cell centres."""
    return frames[:,3::7,3::7]

def freeway_progress(frames):
    """Rows climbed: 9 - chicken row (0 when the chicken is at the bottom, 9 at the top). -1 if unseen."""
    pm=np.all(cells(frames)==G.Freeway.palette[0],-1);seen=pm.any((1,2))
    row=(pm.any(2)*np.arange(10)).max(1);return np.where(seen,9-row,0).astype(np.float32)

def breakout_progress(frames):
    """Bricks removed: 30 minus brick-coloured cells (the wall is 3 rows of 10)."""
    brick=np.all(cells(frames)==G.Breakout.palette[3],-1).sum((1,2));return (30-brick).astype(np.float32)

def space_invaders_progress(frames):
    """Aliens removed: 24 minus alien-coloured cells (the block starts as 4 rows of 6)."""
    alien=np.all(cells(frames)==G.SpaceInvaders.palette[1],-1).sum((1,2));return (24-alien).astype(np.float32)

def mario_scroll(prev,cur,max_shift=None,band=(0.45,0.85)):
    """Horizontal scroll between two frames (pixels, positive = the view moved right), by the shift that
    minimises mean absolute difference over a middle band of rows (below the HUD, above the ground)."""
    h=cur.shape[0];r0,r1=int(h*band[0]),int(h*band[1]);a=prev[r0:r1].astype(np.int16);b=cur[r0:r1].astype(np.int16);ms=max_shift or max(2,h//28)
    best=0;err=None
    for s in range(-ms,ms+1):
        if s>=0:d=np.abs(a[:,s:]-b[:,:a.shape[1]-s]).mean() if s<a.shape[1] else 1e9
        else:d=np.abs(a[:,:s]-b[:,-s:]).mean()
        if err is None or d<err-1e-9:err=d;best=s
    return int(best)

def mario_progress(frames):
    """Cumulative estimated scroll since the first frame, in pixels of the given frame size."""
    out=np.zeros(len(frames),np.float32)
    for i in range(1,len(frames)):out[i]=out[i-1]+mario_scroll(frames[i-1],frames[i])
    return out

PROGRESS=dict(freeway=freeway_progress,breakout=breakout_progress,space_invaders=space_invaders_progress,mario=mario_progress)

def breakout_lost(frames):
    """Frames-only loss signal (protocol v2 amendment 2): 1 where the ball is drawn on the bottom row. In
    MinAtar Breakout a returned ball is never drawn on row 9 (it bounces to its previous row), so the ball on
    row 9 is exactly the frame where it passed the paddle. Read from the pixels of the recorded frame only."""
    ball=np.all(cells(frames)==G.Breakout.palette[1],-1);return ball[:,9,:].any(1).astype(np.float32)

def space_invaders_lost(frames):
    """Frames-only loss signal: 1 at frame t where an alien bullet drawn on row 8 column k at t-1 is gone at t
    while the cannon stands at column k and no bullet is drawn on row 9 column k (the cannon is painted over
    the bullet that hit it), or an alien is drawn on the bottom row. Two consecutive recorded frames, nothing
    from the simulator. Frame 0 is never marked."""
    c=cells(frames);P=G.SpaceInvaders.palette;cannon=np.all(c==P[0],-1);alien=np.all(c==P[1],-1);eb=np.all(c==P[5],-1)
    out=np.zeros(len(frames),np.float32)
    hit=(eb[:-1,8,:]&cannon[1:,9,:]&~eb[1:,9,:]).any(1);out[1:]=hit
    return np.maximum(out,alien[:,9,:].any(1).astype(np.float32))

LOST=dict(breakout=breakout_lost,space_invaders=space_invaders_lost)  # games with a frames-only loss signal (tier 1s)

def mario_goal(frame,k=None):
    """Tier-0 goal image: the same frame with the view scrolled right by k pixels (content moves left; the
    rightmost columns repeat the edge). k defaults to one cell of the 16-px tile grid at this frame size."""
    k=k or max(2,frame.shape[1]//16);g=np.empty_like(frame);g[:,:-k]=frame[:,k:];g[:,-k:]=frame[:,-1:];return g
