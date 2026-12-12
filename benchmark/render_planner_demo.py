"""Demo recording, not a result: each of the four Atari games played by its current model, with the planner's
imagined futures drawn beside the game screen, then tiled 2x2. Nothing here is scored or verified; the actions of
every recorded game are saved so a clip can be replayed.

Left of each cell: the real console screen. Right: the next 8 decisions as the model imagines them, read by the
readout head from imagined latents: every candidate plan's path for the thing the agent controls (faint), the plan
it picked (bold), and where it expects the thing it watches (ball, car ahead, target) under the picked plan.

.venv/bin/python benchmark/render_planner_demo.py --out benchmark/runs/demo_planner_v1 [--mode sequence|grid --seconds 5.5]
sequence (default): a title card, then the four games back to back; grid: the four games tiled 2x2.
"""
import argparse,json,subprocess,sys
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from benchmark import games as G
from benchmark.atari_play import Planner
from benchmark.enduro_play import EnduroPlanner,cost_of
from benchmark.riverraid_play_v2 import PlannerV2,cost_v2

SW,SH=480,630;PW=480;HEAD=64;W,H=SW+PW,SH+HEAD  # one cell: screen 160x210 x3, panel, title strip
FONT='/System/Library/Fonts/SFNS.ttf'
def font(n):
    try:return ImageFont.truetype(FONT,n)
    except OSError:return ImageFont.load_default()

class Rec:
    """Wraps the readout head and keeps its last outputs: (plans, steps, D) on imagined latents, (D,) on the real frame."""
    def __init__(self,head):self.head=head;self.plans=None;self.real=None
    def __call__(self,x):
        o=self.head(x)
        if o.dim()==3:self.plans=o.detach()
        else:self.real=o.detach()
        return o
    def eval(self):return self

# Per game: how to build the planner and how to read "me" (what the agent controls) and "it" (what it watches)
# from the head outputs, as screen fractions along the control axis. vertical=True: the control axis is screen y.
def pong(heads):return Planner(heads,goal='v2',min_hold=1)
def breakout(heads):return Planner(heads,goal='v2',min_hold=1)
def enduro(heads):return EnduroPlanner(heads)
def riverraid(heads):return PlannerV2(heads,min_hold=1,slow=True)
SPEC=dict(
 atari_pong=dict(title='Pong',make=pong,heads='benchmark/runs/s3_atari_pong_heads_v3',seed=44000,vertical=True,me=2,it=1,it_flag=None,
   ground=(144,72,17),me_col=(92,186,92),it_col=(236,236,236),me_name='paddle',it_name='ball',note='140 px model',repeat=1),
 atari_breakout=dict(title='Breakout',make=breakout,heads='benchmark/runs/s3_atari_breakout_heads_v3_exploratory_ckpt24000',seed=45100,vertical=False,me=2,it=0,it_flag=None,
   ground=(0,0,0),me_col=(200,72,72),it_col=(236,236,236),me_name='paddle',it_name='ball',note='140 px model',repeat=1),
 atari_enduro=dict(title='Enduro',make=enduro,heads='benchmark/runs/s3_atari_enduro_heads_ckpt24000_v1',seed=46000,vertical=False,me=2,it=0,it_flag=3,
   ground=(40,40,40),me_col=(236,236,236),it_col=(240,170,60),me_name='own car',it_name='car ahead',note='140 px model',repeat=2),
 atari_riverraid=dict(title='River Raid',make=riverraid,heads='benchmark/runs/s3_atari_riverraid_heads_v2',seed=47000,vertical=False,me=0,it=7,it_flag=13,
   ground=(45,50,184),me_col=(232,232,74),it_col=(236,236,236),me_name='jet',it_name='target',note='84 px model, retrain in progress',repeat=1))

def best_of(name,planner,rec):
    """Index of the picked plan, recomputed exactly as the planner does; None when it did not plan this decision."""
    if rec.plans is None:return None
    if name=='atari_enduro':c=cost_of(rec.plans);return int((c<=c.min()).nonzero()[0])
    if name=='atari_riverraid':c=cost_v2(rec.plans);return int((c<=c.min()).nonzero()[0])
    return None if getattr(planner,'last',None) is None else int(planner.last['best'])

def panel(spec,rec,best,button):
    """The imagined-futures panel as an RGB array (SH, PW, 3)."""
    g=spec['ground'];bg=tuple(int(v*0.28) for v in g);im=Image.new('RGB',(PW,SH),bg);d=ImageDraw.Draw(im,'RGBA');P=8;pad=46
    vert=spec['vertical']
    def xy(step,frac):  # step 0 = now ... 8; frac along the control axis
        t=step/P
        return (pad+t*(PW-2*pad),frac*SH) if vert else (frac*PW,SH-pad-t*(SH-2*pad-30))
    for k in range(P+1):  # step guides
        a,b=(xy(k,0),xy(k,1));d.line([a,b],fill=(255,255,255,26 if k else 70),width=1)
        lab='now' if k==0 else str(k);p=xy(k,0.0 if vert else 0.0)
        d.text((p[0]-8,6) if vert else (6,p[1]-9),lab,font=font(13),fill=(255,255,255,110))
    if best is None or rec.plans is None:
        d.text((PW/2,SH/2),'nothing to plan on this frame',font=font(18),fill=(255,255,255,150),anchor='mm')
        d.text((PW/2,SH/2+28),f'button: {button}',font=font(15),fill=(255,255,255,110),anchor='mm');return np.asarray(im)
    o=rec.plans.numpy();now=rec.real.numpy() if rec.real is not None else None;me=o[...,spec['me']].clip(-.05,1.05)
    start=float(now[spec['me']]) if now is not None else float(me[best,0])
    for i in range(len(me)):  # every candidate, faint
        if i!=best:d.line([xy(0,start)]+[xy(k+1,me[i,k]) for k in range(P)],fill=spec['me_col']+(38,),width=2)
    pts=[xy(0,start)]+[xy(k+1,me[best,k]) for k in range(P)];d.line(pts,fill=spec['me_col']+(255,),width=5,joint='curve')
    for p in pts[1:]:d.ellipse([p[0]-4,p[1]-4,p[0]+4,p[1]+4],fill=spec['me_col']+(255,))
    it=o[best,:,spec['it']].clip(-.05,1.05);flag=o[best,:,spec['it_flag']]>0 if spec['it_flag'] is not None else np.ones(P,bool)
    prev=None
    for k in range(P):
        if not flag[k]:prev=None;continue
        p=xy(k+1,it[k])
        if prev:d.line([prev,p],fill=spec['it_col']+(150,),width=2)
        d.rectangle([p[0]-6,p[1]-6,p[0]+6,p[1]+6],outline=spec['it_col']+(255,),width=2);prev=p
    # legend
    y=SH-26;d.line([(14,y),(40,y)],fill=spec['me_col']+(255,),width=5);d.text((46,y),f"{spec['me_name']}: picked plan",font=font(14),fill=(255,255,255,220),anchor='lm')
    d.line([(196,y),(222,y)],fill=spec['me_col']+(80,),width=2);d.text((228,y),'63 others',font=font(14),fill=(255,255,255,170),anchor='lm')
    d.rectangle([318,y-6,330,y+6],outline=spec['it_col']+(255,),width=2);d.text((338,y),f"expected {spec['it_name']}",font=font(14),fill=(255,255,255,220),anchor='lm')
    return np.asarray(im)

def cell(spec,screen,pan,info):
    im=Image.new('RGB',(W,H),(14,14,16));im.paste(Image.fromarray(screen).resize((SW,SH),Image.NEAREST),(0,HEAD));im.paste(Image.fromarray(pan),(SW,HEAD));d=ImageDraw.Draw(im)
    d.text((16,HEAD/2),spec['title'],font=font(26),fill=(245,245,245),anchor='lm');d.text((16+font(26).getlength(spec['title'])+14,HEAD/2+3),spec['note'],font=font(15),fill=(150,150,155),anchor='lm')
    d.text((SW+14,HEAD/2-10),'what the model imagines: next 8 decisions',font=font(15),fill=(200,200,205),anchor='lm');d.text((SW+14,HEAD/2+11),info,font=font(13),fill=(140,140,146),anchor='lm')
    d.line([(SW,HEAD),(SW,H)],fill=(90,90,96),width=2);return np.asarray(im)

def frames_of(name,decisions,skip=0):
    """Yield (cell frame, log) for `decisions` decisions of one game, after playing `skip` decisions unrecorded."""
    spec=SPEC[name];torch.set_num_threads(4);planner=spec['make'](ROOT/spec['heads']);rec=Rec(planner.head);planner.head=rec;game=G.make(name);log=[];seed=spec['seed'];n=0;seen=0
    while n<decisions:
        game.reset(seed);planner.start(game,seed);acts=[]
        while not game.done and n<decisions:
            rec.plans=None;a=planner.act(game,acts);best=best_of(name,planner,rec);button=game.action_names[a]
            if seen>=skip:
                pan=panel(spec,rec,best,button);frame=cell(spec,game.screen(),pan,f'seed {seed}  decision {len(acts)+1}  button: {button}')
                for _ in range(spec['repeat']):yield frame
                n+=1
            game.step(a);acts.append(a);planner.seen(game);seen+=1
        log.append(dict(seed=seed,actions=acts,score=float(game.total),ended=bool(game.done)));print(name,seed,len(acts),game.total,flush=True);seed+=1
    LOGS[name]=log
LOGS={}

def title_card(lines):
    """lines: (text, size, grey level) from top to bottom, centred."""
    im=Image.new('RGB',(W,H),(14,14,16));d=ImageDraw.Draw(im);y=H/2-sum(sz*1.7 for _,sz,_ in lines)/2
    for text,sz,g in lines:d.text((W/2,y+sz*0.85),text,font=font(sz),fill=(g,g,g),anchor='mm');y+=sz*1.7
    return np.asarray(im)

def finish(raw,final):
    """Re-encode to H.264 on a 1920x1080 canvas."""
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(raw),'-vf','scale=-2:1080,pad=1920:1080:(ow-iw)/2:0:color=0x0E0E10','-c:v','libx264','-pix_fmt','yuv420p','-crf','18',str(final)],check=True);raw.unlink()

SKIP=dict(atari_pong=70,atari_breakout=60,atari_enduro=150,atari_riverraid=15)  # decisions played before recording starts, so a clip opens mid-play
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--mode',default='sequence',choices=['sequence','grid']);ap.add_argument('--seconds',type=float,default=5.5,help='per game (sequence) or in total (grid)');ap.add_argument('--title-seconds',type=float,default=3.0);ap.add_argument('--games',nargs='+',default=list(SPEC));args=ap.parse_args()
    out=Path(args.out);out=out if out.is_absolute() else ROOT/out;assert not out.exists(),f'{out} exists: every run gets a new versioned directory';out.mkdir(parents=True);fps=15;n=int(round(args.seconds*fps))
    def writer(p):return cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),fps,(W,H))
    if args.mode=='sequence':
        raw=out/'raw.mp4';vw=writer(raw)
        card=title_card([('We trained a 10M world model to predict what happens next,',29,245),('well enough to play games.',29,245),('',8,0),('It was never shown a reward, so the same recipe trains each game from scratch.',19,185),('',8,0),('Left: the game.  Right: what the model imagines.',17,135)])
        for _ in range(int(args.title_seconds*fps)):vw.write(cv2.cvtColor(card,cv2.COLOR_RGB2BGR))
        for name in args.games:
            for f in frames_of(name,n//SPEC[name]['repeat'],SKIP[name]):vw.write(cv2.cvtColor(f,cv2.COLOR_RGB2BGR))
        vw.release();finish(raw,out/'planner_demo.mp4');print(out/'planner_demo.mp4')
    else:
        paths=[]
        for name in args.games:
            p=out/f'{name}.mp4';vw=writer(p)
            for f in frames_of(name,n//SPEC[name]['repeat'],SKIP[name]):vw.write(cv2.cvtColor(f,cv2.COLOR_RGB2BGR))
            vw.release();paths.append(p)
        subprocess.run(['ffmpeg','-y','-loglevel','error']+sum((['-i',str(p)] for p in paths),[])+['-filter_complex','[0:v][1:v][2:v][3:v]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,scale=1920:-2[v]','-map','[v]','-c:v','libx264','-pix_fmt','yuv420p','-crf','20','-shortest',str(out/'four_games_planner_grid.mp4')],check=True);print(out/'four_games_planner_grid.mp4')
    (out/'games.json').write_text(json.dumps(dict(note='demo recording, not a verified result',skip=SKIP,heads={k:SPEC[k]['heads'] for k in LOGS},games=LOGS)))
if __name__=='__main__':main()
