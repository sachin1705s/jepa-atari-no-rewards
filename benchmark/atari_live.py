"""Watch the Pong model play live in a browser. Every screen is produced as the planner decides; nothing
is pre-recorded and nothing is saved. Beside the game the page draws what the model imagines for the
next 8 decisions: every candidate paddle path, the one it picked, and where it expects the ball.
.venv/bin/python benchmark/atari_live.py [--goal v2 --min-hold 1]   then open http://127.0.0.1:8765
A new seed each game (from --seed); a game is cut at --cap decisions so the page never sits in one rally."""
import argparse,json,sys,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from benchmark import games as G
from benchmark.atari_play import Planner
STATE=dict(png=b'',info={})

def loop(args):
    torch.set_num_threads(4);planner=Planner(ROOT/args.heads,goal=args.goal,min_hold=args.min_hold);game=G.make('atari_pong');seed=args.seed;n=0
    while True:
        game.reset(seed);planner.start(game,seed);acts=[];n+=1;won=lost=0
        while not game.done and len(acts)<args.cap:
            t=time.time();a=planner.act(game,acts);ms=1000*(time.time()-t);before=game.total;game.step(a);acts.append(a);planner.seen(game);d=game.total-before;won+=d>0;lost+=d<0
            L=planner.last;STATE['png']=cv2.imencode('.png',cv2.cvtColor(game.screen(),cv2.COLOR_RGB2BGR))[1].tobytes()
            STATE['info']=dict(game=n,seed=seed,decision=len(acts),cap=args.cap,button={'noop':'hold','right':'up','left':'down'}[game.action_names[a]],ms=round(ms),won=int(won),lost=int(lost),paths=[[round(float(v),1) for v in p] for p in L['paddle']],best=L['best'],ball=[round(float(v),1) for v in L['ball']],ball_seen=L['ball_seen'])
            time.sleep(max(0,4/60-(time.time()-t)))
        seed+=1

PAGE=r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pong, played by the model</title>
<style>
:root{--field:#904811;--deep:#1d0e03;--line:#5a2d0a;--wall:#ececec;--them:#d5824a;--us:#5cba5c;--ink:#f3e6d8;--dim:#b89a80}
*{box-sizing:border-box}html,body{margin:0;height:100%}
body{background:var(--deep);color:var(--ink);font:15px/1.45 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;display:grid;grid-template-rows:auto 1fr auto;min-height:100vh}
header{display:flex;align-items:baseline;gap:18px;flex-wrap:wrap;padding:18px 28px 6px}
h1{font-size:19px;font-weight:650;margin:0;letter-spacing:.01em}
header p{margin:0;color:var(--dim)}
main{display:flex;flex-wrap:wrap;align-items:flex-start;padding:10px 28px 0}
.stage{display:flex;height:min(74vh,760px)}
#screen{height:100%;flex:none;aspect-ratio:160/210;image-rendering:pixelated;display:block;background:var(--field)}
#ahead{height:100%;width:calc(min(74vh,760px)*0.62);flex:none;display:block;background:#241104;border-left:2px dashed var(--line)}
.cap{grid-column:1/-1;display:grid;grid-template-columns:auto 1fr;color:var(--dim);font-size:13px;padding-top:8px}
.cap span:first-child{width:calc(min(74vh,760px)*160/210)}
aside{padding:0 0 0 34px;display:grid;gap:22px;align-content:start;min-width:230px}
.pad{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;max-width:250px}
.pad b{font-weight:600;text-align:center;padding:9px 0;border:1px solid var(--line);border-radius:4px;color:var(--dim)}
.pad b.on{background:var(--us);border-color:var(--us);color:#0d2a0d}
dl{margin:0;display:grid;grid-template-columns:auto 1fr;gap:6px 16px;align-items:baseline}
dt{color:var(--dim)}dd{margin:0;font-variant-numeric:tabular-nums;font-size:17px}
.key{display:grid;gap:7px;color:var(--dim);font-size:13.5px}
.key i{display:inline-block;width:26px;height:0;border-top:3px solid;vertical-align:middle;margin-right:9px}
footer{padding:14px 28px 20px;color:var(--dim);font-size:13px;max-width:900px}
@media (max-width:820px){aside{padding:22px 0 0}.stage,#screen,#ahead{height:60vw}#screen{width:auto}#ahead{width:37vw}.cap span:first-child{width:calc(60vw*160/210)}}
</style>
<header><h1>Pong, played by the model</h1><p>Green paddle: the model. Orange: the console.</p></header>
<main>
 <div>
  <div class="stage"><img id="screen" src="/stream" alt="The Pong screen, live"><canvas id="ahead" aria-label="The next 8 decisions as the model imagines them"></canvas></div>
  <div class="cap"><span>now</span><span>the next 8 decisions, as the model imagines them</span></div>
 </div>
 <aside>
  <div><div class="pad"><b id="b-up">up</b><b id="b-hold">hold</b><b id="b-down">down</b></div></div>
  <dl>
   <dt>Game</dt><dd id="game">–</dd>
   <dt>Points</dt><dd><span id="won" style="color:var(--us)">0</span> won, <span id="lost" style="color:var(--them)">0</span> lost</dd>
   <dt>Decision</dt><dd id="dec">–</dd>
   <dt>Time to decide</dt><dd id="ms">–</dd>
  </dl>
  <div class="key">
   <span><i style="border-color:rgba(92,186,92,.35)"></i>64 paddle paths it tried</span>
   <span><i style="border-color:#5cba5c"></i>the path it picked</span>
   <span><i style="border-color:#ececec;border-top-style:dotted"></i>where it expects the ball</span>
  </div>
 </aside>
</main>
<footer>The model sees only the screen. It has never been shown the score. Each decision it imagines 64 button plans 8 steps ahead and presses the first button of the plan that keeps its paddle closest to the ball.</footer>
<script>
const c=document.getElementById('ahead'),x=c.getContext('2d'),$=i=>document.getElementById(i);
function draw(s){
  const r=c.getBoundingClientRect(),k=devicePixelRatio||1;if(c.width!==Math.round(r.width*k)||c.height!==Math.round(r.height*k)){c.width=Math.round(r.width*k);c.height=Math.round(r.height*k)}
  const W=c.width,H=c.height,Y=v=>v/210*H,X=i=>(i+1)/8.6*W;x.clearRect(0,0,W,H);
  x.fillStyle='rgba(236,236,236,.16)';x.fillRect(0,Y(24),W,Y(10));x.fillRect(0,Y(194),W,Y(16));
  x.strokeStyle='rgba(90,45,10,.9)';x.lineWidth=k;for(let i=0;i<8;i++){x.beginPath();x.moveTo(X(i),Y(34));x.lineTo(X(i),Y(194));x.stroke()}
  if(!s.paths)return;
  x.lineWidth=1.2*k;x.strokeStyle='rgba(92,186,92,.22)';for(const p of s.paths){x.beginPath();p.forEach((v,i)=>i?x.lineTo(X(i),Y(v)):x.moveTo(X(i),Y(v)));x.stroke()}
  const b=s.paths[s.best];x.lineWidth=3.5*k;x.strokeStyle='#5cba5c';x.lineJoin='round';x.beginPath();b.forEach((v,i)=>i?x.lineTo(X(i),Y(v)):x.moveTo(X(i),Y(v)));x.stroke();
  x.fillStyle='#5cba5c';x.fillRect(X(7)-3*k,Y(b[7])-Y(8),6*k,Y(16));
  if(s.ball_seen){x.fillStyle='#ececec';s.ball.forEach((v,i)=>{x.fillRect(X(i)-3*k,Y(v)-3*k,6*k,6*k)})}
}
async function tick(){try{const s=await (await fetch('/state')).json();draw(s);
  for(const n of ['up','hold','down'])$('b-'+n).className=s.button===n?'on':'';
  $('game').textContent=s.game?`${s.game} (seed ${s.seed})`:'–';$('won').textContent=s.won??0;$('lost').textContent=s.lost??0;$('dec').textContent=s.decision?`${s.decision} of at most ${s.cap}`:'–';$('ms').textContent=s.ms!=null?`${s.ms} ms`:'–'}catch(e){}
  setTimeout(tick,70)}
tick();
</script></html>"""

class H(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_GET(self):
        if self.path=='/stream':
            self.send_response(200);self.send_header('Content-Type','multipart/x-mixed-replace; boundary=f');self.end_headers()
            try:
                while True:
                    j=STATE['png'];self.wfile.write(b'--f\r\nContent-Type: image/png\r\nContent-Length: '+str(len(j)).encode()+b'\r\n\r\n'+j+b'\r\n');time.sleep(1/20)
            except (BrokenPipeError,ConnectionResetError):pass
        elif self.path=='/state':
            b=json.dumps(STATE['info']).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(b)
        else:
            b=PAGE.encode();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.end_headers();self.wfile.write(b)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--heads',default='benchmark/runs/s3_atari_pong_heads_v1');ap.add_argument('--goal',default='v2');ap.add_argument('--min-hold',type=int,default=1);ap.add_argument('--seed',type=int,default=900000);ap.add_argument('--cap',type=int,default=3000);ap.add_argument('--port',type=int,default=8765);args=ap.parse_args()
    threading.Thread(target=loop,args=(args,),daemon=True).start();print(f'open http://127.0.0.1:{args.port}',flush=True);ThreadingHTTPServer(('127.0.0.1',args.port),H).serve_forever()
