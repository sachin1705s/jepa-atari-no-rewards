"""PROTOCOL_v3 amendment 15 part C: where Breakout lives are lost. Replays recorded games of atari_play.py
runs in a bare ale-py emulator (as verify_atari_play.py does) and, at every lost life, records from screen
pixels only where the ball and the paddle were. Report only: nothing here enters a model or a planner.
The lives counter is read for bookkeeping (to know when a life ended).
.venv/bin/python benchmark/diag_breakout_lives.py --out benchmark/runs/diag_breakout_lives_v1 \
    --games benchmark/runs/s3_atari_breakout_play_v5:jepa benchmark/runs/s3_atari_breakout_play_v6:jepa benchmark/runs/s3_atari_breakout_play_v6:scripted
"""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
RED=np.array((200,72,72),np.uint8)  # ball and paddle colour, the same rule as breakout_targets in atari_heads.py
SKIP=4          # frames per decision
NEAR_PX=8.0     # a miss whose gap beyond the paddle's edge is at most this is "near"
FAST_PX=7.0     # ball vertical speed (px per decision) at or above this is "fast" (the game speeds the ball up: 3.5, 5.5, 7.7 seen)
EARLY=30        # a life lost within this many decisions of its serve with no paddle return is "at the serve"

def read(f):
    """(ball x, ball y, paddle x, paddle width) in console pixels, None where not drawn. Ball: rows 93-188
    (below the bricks only), columns 8-152; paddle: rows 189-193."""
    ys,xs=np.where((f[93:188,8:152]==RED).all(-1));py,px=np.where((f[189:193,8:152]==RED).all(-1))
    ball=(float(xs.mean())+8,float(ys.mean())+93) if 0<len(xs)<=16 else (None,None)
    pad=(None,0)
    if len(px):  # the paddle is the longest run of adjacent red columns in its rows (the ball can overlap these rows)
        cols=sorted(set(px.tolist()));runs=[[cols[0]]]
        for c in cols[1:]:
            if c==runs[-1][-1]+1:runs[-1].append(c)
            else:runs.append([c])
        run=max(runs,key=len);pad=((run[0]+run[-1])/2+8,len(run))
    return ball[0],ball[1],pad[0],pad[1]

def classify(life):
    """Plain-word label for one lost life, from the recorded fields only."""
    if life['miss_gap_px'] is None:return 'ball_not_seen'
    if life['returns_this_life']==0 and life['decisions_since_serve'] is not None and life['decisions_since_serve']<=EARLY:return 'at_the_serve'
    return 'near_miss' if life['miss_gap_px']<=NEAR_PX else 'far_miss'

def trace(seed,actions):
    """Replay one game. Returns (score, decisions, game over, per-frame track, per-decision lives, names)."""
    import ale_py,ale_py.roms
    if hasattr(ale_py,'LoggerMode'):ale_py.ALEInterface.setLoggerMode(ale_py.LoggerMode.Error)
    ale=ale_py.ALEInterface();ale.setInt('random_seed',int(seed));ale.setFloat('repeat_action_probability',0.0);ale.setInt('frame_skip',1);ale.loadROM(ale_py.roms.get_rom_path('breakout'));codes=ale.getMinimalActionSet();names=[c.name.lower() for c in codes]
    for _ in range(seed%30):ale.act(codes[0])
    total=0.0;n=0;track=[];lives=[]
    for a in actions:
        if ale.game_over():break
        for _ in range(SKIP):
            r=ale.act(codes[a]);total+=r;track.append((n,)+read(ale.getScreenRGB())+(float(r),int(ale.lives())))
            if ale.game_over():break
        n+=1;lives.append(int(ale.lives()))
    return total,n,bool(ale.game_over()),track,lives,names

def analyse(seed,actions):
    total,n,over,track,lives,names=trace(seed,actions)
    out=[];start=0;prev=5;returns=0;hits=0;waiting=0;game_returns=0
    # walk the frames life by life; a life ends at the frame where the lives counter drops
    seg=[]
    for i,t in enumerate(track):
        seg.append(t)
        if t[6]<prev or i==len(track)-1:
            lost=t[6]<prev;prev=t[6]
            vis=[(j,s) for j,s in enumerate(seg) if s[1] is not None]
            serve=vis[0][1][0] if vis else None
            dec_wait=len({s[0] for s in (seg[:vis[0][0]] if vis else seg)});waiting+=dec_wait
            # events inside this life, in order, from the visible ball's motion
            events=[];last=None;ret=0;vx=None;vy=None
            for j,s in vis:
                if last is not None:
                    pj,ps=last;gapf=j-pj
                    if gapf>SKIP*2 and ps[2]<110:events.append(('bricks',s[0]))  # ball went above row 93 and came back
                    elif gapf==1:
                        dx=s[1]-ps[1];dy=s[2]-ps[2]
                        if vx is not None and dx*vx<0 and (s[1]<16 or s[1]>144):events.append(('wall',s[0]))
                        if vy is not None and vy>0 and dy<0 and ps[2]>170:events.append(('paddle',s[0]));ret+=1
                        vx=dx if dx!=0 else vx;vy=dy if dy!=0 else vy
                    else:vx=None;vy=None
                else:vx=None;vy=None
                last=(j,s)
            game_returns+=ret;hits+=sum(1 for s in seg if s[5]>0)
            if lost:
                rec=dict(life_lost=len(out)+1,decision=int(t[0]),serve_decision=None if serve is None else int(serve),decisions_since_serve=None if serve is None else int(t[0]-serve),decisions_waiting_to_serve=int(dec_wait),returns_this_life=int(ret),action_share_this_life={names[a]:float(np.mean(np.array(actions[seg[0][0]:t[0]+1])==a)) for a in range(len(names))},last_bounce=(events[-1][0] if events else ('serve' if vis else 'unknown')))
                if vis:
                    j,s=vis[-1];tail=[v for v in vis if v[0]>j-3*SKIP-1]
                    steps=[(b[1][1]-a_[1][1],b[1][2]-a_[1][2]) for a_,b in zip(tail,tail[1:]) if b[0]-a_[0]==1]
                    rec.update(last_seen_decision=int(s[0]),ball_x=s[1],ball_y=s[2],paddle_x=s[3],paddle_width=s[4],
                        distance_px=None if s[3] is None else abs(s[1]-s[3]),signed_distance_px=None if s[3] is None else s[1]-s[3],
                        miss_gap_px=None if s[3] is None else max(0.0,abs(s[1]-s[3])-s[4]/2),
                        ball_dx_per_decision=float(np.mean([abs(d[0]) for d in steps])*SKIP) if steps else None,ball_dy_per_decision=float(np.mean([abs(d[1]) for d in steps])*SKIP) if steps else None,
                        reached_paddle_row=bool(s[2]>=180))
                    # paddle motion over the last 2 decisions before the ball was last seen, relative to the ball
                    back=[v[1] for v in vis if j-2*SKIP<=v[0]<=j and v[1][3] is not None]
                    if len(back)>=2 and s[3] is not None:
                        move=back[-1][3]-back[0][3];want=s[1]-back[0][3]
                        rec['paddle_motion']='still' if abs(move)<1 else ('toward' if move*want>0 else 'away')
                        rec['paddle_travel_px']=float(move);rec['distance_2_decisions_before_px']=float(abs(want));rec['under_ball_2_decisions_before']=bool(abs(want)<=back[0][4]/2)
                    else:rec['paddle_motion']='unknown'
                else:rec.update(miss_gap_px=None,distance_px=None,paddle_motion='unknown')
                d1=rec.get('last_seen_decision',rec['decision']);rec['last_8_actions']=[names[a] for a in actions[max(0,d1-7):d1+1]];idle=0
                for a in reversed(actions[:d1+1]):
                    if names[a] in ('left','right'):break
                    idle+=1
                rec['idle_decisions_before_ball_last_seen']=int(idle);rec['label']=classify(rec);out.append(rec)
            seg=[]
    dec_ball=len({t[0] for t in track if t[1] is not None})
    return dict(seed=int(seed),score=float(total),decisions=int(n),ended=over,lives_lost=len(out),brick_hits=int(hits),paddle_returns=int(game_returns),share_waiting_to_serve=waiting/max(1,n),share_ball_seen_below_bricks=dec_ball/max(1,n),
        action_share={names[a]:float(np.mean(np.array(actions[:n])==a)) for a in range(len(names))},lives=out)

def summarise(games):
    L=[l for g in games for l in g['lives']];n=max(1,len(L));seen=[l for l in L if l['miss_gap_px'] is not None]
    lab={k:sum(l['label']==k for l in L) for k in ('at_the_serve','near_miss','far_miss','ball_not_seen')}
    mot={k:sum(l['paddle_motion']==k for l in L) for k in ('toward','away','still','unknown')}
    bounce={k:sum(l['last_bounce']==k for l in L) for k in ('serve','paddle','wall','bricks','unknown')}
    sp=[l['ball_dy_per_decision'] for l in seen if l.get('ball_dy_per_decision') is not None]
    return dict(games=len(games),mean_score=float(np.mean([g['score'] for g in games])),lives_lost=len(L),labels=lab,label_share={k:v/n for k,v in lab.items()},paddle_motion=mot,last_bounce=bounce,
        median_miss_gap_px=float(np.median([l['miss_gap_px'] for l in seen])) if seen else None,median_distance_px=float(np.median([l['distance_px'] for l in seen])) if seen else None,
        fast_ball_share=float(np.mean([s>=FAST_PX for s in sp])) if sp else None,median_ball_dy_per_decision=float(np.median(sp)) if sp else None,ball_right_of_paddle=sum((l.get('signed_distance_px') or 0)>0 for l in seen),ball_left_of_paddle=sum((l.get('signed_distance_px') or 0)<0 for l in seen),median_idle_decisions=float(np.median([l['idle_decisions_before_ball_last_seen'] for l in L])) if L else None,idle_6_or_more=sum(l['idle_decisions_before_ball_last_seen']>=6 for l in L),left_the_ball=sum(bool(l.get('under_ball_2_decisions_before')) for l in L),stood_still_whole_life=sum(l['action_share_this_life'].get('left',0)+l['action_share_this_life'].get('right',0)==0 for l in L),
        mean_paddle_returns_per_game=float(np.mean([g['paddle_returns'] for g in games])),mean_returns_per_life=float(np.mean([l['returns_this_life'] for l in L])) if L else None,
        mean_share_waiting_to_serve=float(np.mean([g['share_waiting_to_serve'] for g in games])),mean_decisions=float(np.mean([g['decisions'] for g in games])),
        mean_action_share={k:float(np.mean([g['action_share'][k] for g in games])) for k in games[0]['action_share']})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--games',nargs='+',required=True,help='run_dir:row, e.g. benchmark/runs/s3_atari_breakout_play_v5:jepa');args=ap.parse_args()
    out=ROOT/args.out;assert not out.exists(),f'{out} exists: every run gets a new versioned directory';out.mkdir(parents=True)
    inputs={};groups={}
    for spec in args.games:
        run,row=spec.split(':');p=ROOT/run/'results.json';inputs[spec]=hashlib.sha256(p.read_bytes()).hexdigest();rows=json.loads(p.read_text())['rows'][row];games=[]
        for r in rows:
            g=analyse(r['seed'],r['actions']);assert g['score']==r['score'] and g['decisions']==r['decisions'] and g['ended']==r['ended'],(spec,r['seed'],g['score'],r['score']);games.append(g);print(spec,r['seed'],g['score'],g['lives_lost'],[l['label'] for l in g['lives']],flush=True)
        groups[spec]=dict(summary=summarise(games),games=games)
    (out/'protocol.json').write_text(json.dumps(dict(protocol='benchmark/PROTOCOL_v3_amendment15_breakout_lock.md part C',args=vars(args),inputs_sha256=inputs,thresholds=dict(near_px=NEAR_PX,fast_px_per_decision=FAST_PX,early_decisions=EARLY,frames_per_decision=SKIP),
        reads='screen pixels only (ball and paddle colour (200,72,72)); the lives counter is read to find the frame a life ended; report only',sources={'benchmark/diag_breakout_lives.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}),indent=2))
    (out/'results.json').write_text(json.dumps(dict(groups=groups),indent=1))
    for k,v in groups.items():print(k,json.dumps(v['summary']))
if __name__=='__main__':main()
