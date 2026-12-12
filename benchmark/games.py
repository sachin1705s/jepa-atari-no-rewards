"""Game adapters with one interface. Players only see what `rgb()` / `describe()` return.
MinAtar games: 10x10 boolean channels composited to 70x70 RGB (Breakout uses the exact pilot palette so
the existing JEPA checkpoint applies). Mario: nes-py emulator, four frames per decision.
"""
import hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
for p in [str(ROOT),str(ROOT/'tmp/deadline-minatar'),str(ROOT/'blog_experiments')]:
    if p not in sys.path:sys.path.insert(0,p)

SIZE=70
SEEDS=dict(breakout=list(range(35000,35010)),freeway=list(range(41000,41010)),space_invaders=list(range(42000,42010)),mario=list(range(43000,43010)))
CAPS=dict(breakout=300,freeway=300,space_invaders=300,mario=400)
MARIO_LEVEL_LENGTH=3161

def upsample(rgb10,size=SIZE):
    i=np.arange(size)*10//size
    return rgb10[i[:,None],i[None,:]]

def layout_key(frame):return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()[:8]

class Game:
    name='';actions=[];action_names={};cap=0;metric=''
    def reset(self,seed):raise NotImplementedError
    def step(self,a):raise NotImplementedError
    def rgb(self):raise NotImplementedError
    def describe(self):raise NotImplementedError
    def score(self):return float(self.total)
    def info(self):return {}
    def action_name(self,a):return self.action_names[int(a)]
    def action_vector(self,ids):
        """(...,6) float32 JEPA action input. Default: one-hot action id in six slots (MinAtar games)."""
        ids=np.asarray(ids,dtype=np.int64);out=np.zeros(ids.shape+(6,),np.float32);np.put_along_axis(out,ids[...,None],1.0,axis=-1);return out
    def parse_action(self,text):
        """First action name found in `text`, case-insensitive; None when no name is present."""
        names=sorted(self.action_names.items(),key=lambda kv:-len(kv[1]));words=[w.strip('.,:;!"\'()[]*`') for w in text.lower().replace('_',' ').split()]
        for w in words:
            for a,n in names:
                if w==n:return a
        for a,n in names:
            if n in text.lower():return a
        return None

class MinAtarGame(Game):
    env_name='';palette=None;draw_order=None;ramping=None
    def __init__(self):
        from minatar import Environment
        kw={} if self.ramping is None else dict(difficulty_ramping=self.ramping)
        self.env=Environment(self.env_name,sticky_action_prob=0,**kw);self.total=0;self.steps=0;self.done=False
        if self.draw_order is None:self.draw_order=list(range(len(self.palette)))
    def reset(self,seed):
        self.env.seed(int(seed));self.env.reset();self.total=0;self.steps=0;self.done=False
    def step(self,a):
        assert int(a) in self.actions,a
        r,done=self.env.act(int(a));self.total+=r;self.steps+=1;self.done=bool(done);return float(r),bool(done)
    def state(self):return self.env.state()
    def rgb(self):
        s=self.state();rgb=np.zeros((10,10,3),np.uint8)
        for c in self.draw_order:rgb[s[:,:,c]]=self.palette[c]
        return upsample(rgb)
    def grid(self,symbols):
        s=self.state();g=np.full((10,10),'.',dtype='<U1')
        for c,sym in symbols:g[s[:,:,c]]=sym
        return '\n'.join(' '.join(row) for row in g)

class Breakout(MinAtarGame):
    name='breakout';env_name='breakout';actions=[0,1,3];action_names={0:'noop',1:'left',3:'right'};cap=CAPS['breakout'];metric='bricks'
    palette=np.array([[40,210,90],[255,255,255],[65,90,170],[240,100,40]],np.uint8);draw_order=[3,2,0,1]  # identical to breakout_pilot.render
    rules='MinAtar Breakout. A ball bounces around a 10x10 grid; you move a paddle on the bottom row left or right to return it. Each brick hit scores 1. If the ball passes the paddle the game ends.'
    def describe(self):
        s=self.state();ball=np.argwhere(s[:,:,1]);paddle=np.argwhere(s[:,:,0]);trail=np.argwhere(s[:,:,2])
        text=['Grid (row 0 is the top, column 0 is the left; P paddle, o ball, t where the ball was one step ago, # brick):',self.grid([(3,'#'),(2,'t'),(0,'P'),(1,'o')])]
        if len(ball):
            b=ball[0];text.append(f'Ball at row {b[0]}, column {b[1]}.')
            if len(trail):
                t=trail[0];dr=int(b[0]-t[0]);dc=int(b[1]-t[1]);text.append('Ball moving '+('down' if dr>0 else 'up' if dr<0 else 'level')+(' and right' if dc>0 else ' and left' if dc<0 else '')+'.')
        if len(paddle):text.append(f'Paddle at row 9, column {paddle[0][1]}.')
        return '\n'.join(text)

class Freeway(MinAtarGame):
    name='freeway';env_name='freeway';actions=[0,2,4];action_names={0:'noop',2:'up',4:'down'};cap=CAPS['freeway'];metric='crossings'
    palette=np.array([[250,220,60],[220,60,60],[90,90,120],[100,100,135],[110,110,150],[120,120,165],[130,130,180]],np.uint8);draw_order=[2,3,4,5,6,1,0]
    rules='MinAtar Freeway. You are a chicken in column 4 that starts at the bottom row 9 and scores 1 each time it reaches the top row 0. Eight lanes of cars (rows 1 to 8) move left or right at different speeds and wrap around the grid. If a car touches the chicken it is sent back to row 9. You may move up or down roughly every third step; the game lasts a fixed time, so cross as often as you can.'
    def describe(self):
        s=self.state();chicken=np.argwhere(s[:,:,0]);cars=np.argwhere(s[:,:,1]);g=np.full((10,10),'.',dtype='<U1');lanes=[]
        for r,c in cars:
            trail=[cc for cc in range(10) if s[r,cc,2:7].any()];direction='?'
            if trail:direction='right' if (c-trail[0])%10==1 else 'left'
            speed=[k for k in range(2,7) if s[r,:,k].any()];period=speed[0] if speed else 1
            for cc in trail:g[r,cc]='-'
            g[r,c]='>' if direction=='right' else '<' if direction=='left' else 'c'
            lanes.append(f'row {r}: car at column {c} moving {direction}, one cell every {period} steps')
        if len(chicken):g[chicken[0][0],chicken[0][1]]='C'
        text=['Grid (row 0 is the top, column 0 is the left; C chicken, > car moving right, < car moving left, - trail behind a car):','\n'.join(' '.join(row) for row in g)]+lanes
        if len(chicken):text.append(f'Chicken at row {chicken[0][0]}, column 4.')
        return '\n'.join(text)

class SpaceInvaders(MinAtarGame):
    name='space_invaders';env_name='space_invaders';ramping=True;actions=[0,1,3,5];action_names={0:'noop',1:'left',3:'right',5:'fire'};cap=CAPS['space_invaders'];metric='aliens'
    palette=np.array([[80,220,120],[200,200,200],[200,200,200],[200,200,200],[250,250,120],[250,80,80]],np.uint8);draw_order=[1,2,3,4,5,0]
    rules='MinAtar Space Invaders. You control a cannon on the bottom row 9 and can move left, right or fire a bullet straight up (one shot at a time). A block of aliens moves sideways and descends; each alien you shoot scores 1. Aliens shoot bullets down at you. If an alien bullet hits the cannon or an alien reaches your row, the game ends.'
    def describe(self):
        s=self.state();cannon=np.argwhere(s[:,:,0]);aliens=np.argwhere(s[:,:,1]);eb=np.argwhere(s[:,:,5]);fb=np.argwhere(s[:,:,4])
        direction='left' if s[:,:,2].any() else 'right' if s[:,:,3].any() else 'unknown'
        text=['Grid (row 0 is the top, column 0 is the left; A cannon, X alien, ! alien bullet, ^ your bullet):',self.grid([(1,'X'),(4,'^'),(5,'!'),(0,'A')]),f'{len(aliens)} aliens remain, moving {direction}.']
        if len(cannon):text.append(f'Cannon at row 9, column {cannon[0][1]}.')
        if len(eb):text.append('Alien bullets at '+', '.join(f'(row {r}, column {c})' for r,c in eb)+'.')
        if len(fb):text.append('Your bullet is in flight at '+', '.join(f'(row {r}, column {c})' for r,c in fb)+'.')
        return '\n'.join(text)

# Super Mario Bros 1-1. RAM layout for the text view is the standard one used by tile-based SMB agents:
# tile map at 0x0500 (two 13x16 pages), player x 0x6D/0x86, player screen y 0x03B8, enemy flags 0x0F..0x13,
# enemy x 0x6E/0x87.., enemy y 0xCF.. . These feed only the text description; score uses the env's info.
MARIO_ACTIONS=['noop','right','right+jump','right+run','right+jump+run','jump','left']
class Mario(Game):
    name='mario';actions=list(range(7));action_names=dict(enumerate(MARIO_ACTIONS));cap=CAPS['mario'];metric='progress';frames_per_decision=4
    rules=('Super Mario Bros, World 1-1. Move right to progress; jump over pipes, gaps and enemies (goombas, koopas). Running makes longer jumps. '
           'Holding jump for several decisions makes a higher jump; you must release jump (choose an action without jump) before you can jump again. '
           'Falling into a gap or touching an enemy from the side ends the game. Score is how far right you get.')
    def __init__(self,level='1-1',frames_per_decision=None):
        """Protocol v1 is level 1-1 at four emulator frames per decision (the defaults). Protocol v2 passes
        other levels and steps; the v1 recordings and verifier never see those arguments."""
        import gym_super_mario_bros
        from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
        from nes_py.wrappers import JoypadSpace
        assert [ '+'.join(a).replace('A','jump').replace('B','run').replace('NOOP','noop') for a in SIMPLE_MOVEMENT]==MARIO_ACTIONS
        self.level=str(level)
        if frames_per_decision is not None:self.frames_per_decision=int(frames_per_decision)
        self.env=JoypadSpace(gym_super_mario_bros.make(f'SuperMarioBros-{self.level}-v0'),SIMPLE_MOVEMENT);self.frame=None;self.last_info={};self.total=0;self.max_x=0;self.steps=0;self.done=False
    def reset(self,seed):
        self.frame=self.env.reset();self.total=0;self.max_x=0;self.steps=0;self.done=False;self.last_info={};self.noops=int(seed)%8
        for _ in range(self.noops):self._act(0)
        self.max_x=self.last_info.get('x_pos',0);self.steps=0;self.total=0;self.flag=False
    def _act(self,a):
        assert not self.done,'episode is over; call reset'
        r=0
        for _ in range(self.frames_per_decision):
            self.frame,rr,done,info=self.env.step(int(a));r+=rr;self.last_info=info
            if done:break
        return r,done
    def step(self,a):
        assert int(a) in self.actions,a
        r,done=self._act(a);self.steps+=1;x=int(self.last_info['x_pos']);gain=max(0,x-self.max_x);self.max_x=max(self.max_x,x);self.flag=bool(self.last_info.get('flag_get'))
        self.total=self.max_x/MARIO_LEVEL_LENGTH+(1.0 if self.flag else 0.0);self.done=bool(done);return float(gain)/MARIO_LEVEL_LENGTH,bool(done)
    def rgb(self):
        f=self.frame;i=np.arange(SIZE)*f.shape[0]//SIZE;j=np.arange(SIZE)*f.shape[1]//SIZE
        return f[i[:,None],j[None,:]]
    def screen(self):return self.frame
    def view(self,size):
        """Native screen resized to size x size with area interpolation (protocol v2 training input)."""
        import cv2;return cv2.resize(self.frame,(int(size),int(size)),interpolation=cv2.INTER_AREA)
    BUTTONS=['right','left','jump','run','up','down']
    def action_vector(self,ids):
        """Six controller button bits (right, left, jump=A, run=B, up, down), as in the original Mario JEPA."""
        table=np.array([[1.0 if b in MARIO_ACTIONS[a].split('+') else 0.0 for b in self.BUTTONS] for a in range(7)],np.float32)
        return table[np.asarray(ids,dtype=np.int64)]
    def info(self):return dict(x_pos=int(self.last_info.get('x_pos',0)),y_pos=int(self.last_info.get('y_pos',0)),time=int(self.last_info.get('time',0)),flag=self.flag,max_x=int(self.max_x))
    def ram(self):return self.env.unwrapped.ram
    def tiles(self):
        """13x16 map of the visible screen: '#' solid tile, 'M' Mario, 'E' enemy, '.' empty."""
        ram=self.ram();left=int(ram[0x071A])*256+int(ram[0x071C]);g=np.full((13,16),'.',dtype='<U1')
        for col in range(16):
            xt=(left//16)+col;page=(xt//16)%2;c=xt%16
            for row in range(13):
                if ram[0x0500+page*208+row*16+c]:g[row,col]='#'
        def place(x,y,sym):
            col=(x-left)//16;row=(int(y)-16)//16  # sprite y is 16px above the tile row the feet stand on
            if 0<=col<16 and 0<=row<13:g[row,col]=sym
        for i in range(5):
            if ram[0x0F+i]:place(int(ram[0x6E+i])*256+int(ram[0x87+i]),ram[0xCF+i],'E')
        place(int(ram[0x6D])*256+int(ram[0x86]),ram[0x03B8],'M')
        return g
    def describe(self):
        g=self.tiles();m=np.argwhere(g=='M');i=self.info()
        text=['Screen map, 16 columns by 13 rows (row 0 top, column 0 left; # solid ground/block/pipe, M Mario, E enemy, . empty). Mario moves right across the columns; the screen scrolls with him:','\n'.join(' '.join(r) for r in g)]
        if len(m):
            r,c=m[0];ground_below=any(g[rr,c]=='#' for rr in range(r+1,13));text.append(f'Mario is at row {r}, column {c}'+(' standing above solid ground' if ground_below else ' with NO ground below (falling or over a gap)')+'.')
            ahead=[(cc-c) for cc in range(c+1,min(16,c+5)) if g[r,cc]=='#'];gap=[cc-c for cc in range(c+1,min(16,c+5)) if not any(g[rr,cc]=='#' for rr in range(r+1,13))];enemies=[cc-c for cc in range(c+1,min(16,c+7)) if (g[:,cc]=='E').any()]
            if ahead:text.append(f'An obstacle is {ahead[0]} column(s) ahead at your height.')
            if gap:text.append(f'A gap in the ground starts {gap[0]} column(s) ahead.')
            if enemies:text.append(f'An enemy is {enemies[0]} column(s) ahead.')
        text.append(f"Level position x={i['x_pos']} (goal 3161), time left {i['time']}.")
        return '\n'.join(text)

GAMES=dict(breakout=Breakout,freeway=Freeway,space_invaders=SpaceInvaders,mario=Mario)

# ---- Real Atari 2600 (round 3). Kept out of GAMES/SEEDS/CAPS so protocol v1/v2 defaults never see them. ----
ATARI_SEEDS=dict(atari_pong=list(range(44000,44010)),atari_breakout=list(range(45000,45010)),atari_enduro=list(range(46000,46010)),atari_riverraid=list(range(47000,47010)))
ATARI_BITS=['up','down','left','right','fire']
class Atari(Game):
    """A real Atari 2600 game through ale-py (the full 210x160 console screen, not a MinAtar grid).
    Deterministic: sticky actions off, emulator seeded per episode, and seed % 30 noop frames before the
    first decision so episodes do not all start on the same frame. Action ids index the game's minimal
    action set. `snapshot()` / `restore()` branch the emulator for diagnostics; players never call them."""
    rom='';metric='score';frames_per_decision=4;rules=''
    def __init__(self,frames_per_decision=None):
        import ale_py,ale_py.roms
        if frames_per_decision is not None:self.frames_per_decision=int(frames_per_decision)
        if hasattr(ale_py,'LoggerMode'):ale_py.ALEInterface.setLoggerMode(ale_py.LoggerMode.Error)
        self.ale=ale_py.ALEInterface();self.ale.setFloat('repeat_action_probability',0.0);self.ale.setInt('frame_skip',1);self.ale.setInt('random_seed',0);self.path=str(ale_py.roms.get_rom_path(self.rom));self.ale.loadROM(self.path)
        self.codes=list(self.ale.getMinimalActionSet());self.actions=list(range(len(self.codes)));self.action_names={i:c.name.lower() for i,c in enumerate(self.codes)}
        assert self.action_names[0]=='noop',self.action_names
        self.gap_action=next(i for i,n in self.action_names.items() if n=='right')  # gate 'first action vs noop': FIRE does nothing in Pong
        self.frame=None;self.total=0.0;self.steps=0;self.done=False;self.noops=0
    def reset(self,seed):
        self.ale.setInt('random_seed',int(seed)%(2**31-1));self.ale.loadROM(self.path);self.total=0.0;self.steps=0;self.done=False;self.noops=int(seed)%30
        for _ in range(self.noops):self.ale.act(self.codes[0])
        assert not self.ale.game_over();self.frame=self.ale.getScreenRGB()
    def _act(self,a):
        assert not self.done,'episode is over; call reset'
        r=0.0;done=False
        for _ in range(self.frames_per_decision):
            r+=float(self.ale.act(self.codes[int(a)]));done=bool(self.ale.game_over())
            if done:break
        self.frame=self.ale.getScreenRGB();return r,done
    def step(self,a):
        assert int(a) in self.actions,a
        r,done=self._act(a);self.steps+=1;self.total+=r;self.done=done;return r,done
    def rgb(self):
        f=self.frame;i=np.arange(SIZE)*f.shape[0]//SIZE;j=np.arange(SIZE)*f.shape[1]//SIZE
        return f[i[:,None],j[None,:]]
    def screen(self):return self.frame
    def view(self,size):
        """Console screen resized to size x size with area interpolation (the training input)."""
        import cv2;return cv2.resize(self.frame,(int(size),int(size)),interpolation=cv2.INTER_AREA)
    def action_vector(self,ids):
        """Joystick bits (up, down, left, right, fire) in the six-slot JEPA action input; slot six unused.
        Every Atari action is a combination of these five, so 18-action games fit the existing encoder."""
        table=np.array([[1.0 if b in self.action_names[a] else 0.0 for b in ATARI_BITS]+[0.0] for a in self.actions],np.float32)
        return table[np.asarray(ids,dtype=np.int64)]
    def info(self):return dict(lives=int(self.ale.lives()),frame=int(self.ale.getEpisodeFrameNumber()))
    def describe(self):return self.rules+' Actions: '+', '.join(self.action_names[a] for a in self.actions)+'.'
    def snapshot(self):return (self.ale.cloneState(),self.frame.copy(),self.total,self.steps,self.done)
    def restore(self,s):self.ale.restoreState(s[0]);self.frame=s[1].copy();self.total,self.steps,self.done=s[2],s[3],s[4]

class AtariPong(Atari):
    name='atari_pong';rom='pong';rules='Atari Pong. You are the right paddle; move it up and down to return the ball. A point is scored when the ball passes a paddle. First to 21.'
class AtariBreakout(Atari):
    name='atari_breakout';rom='breakout';rules='Atari Breakout. Press fire to launch the ball, move the paddle left and right to keep it in play and break bricks. Five lives.'
class AtariEnduro(Atari):
    name='atari_enduro';rom='enduro';rules='Atari Enduro. Drive forward (fire accelerates), steer left and right around the cars ahead. Score is cars passed.'
class AtariRiverRaid(Atari):
    name='atari_riverraid';rom='riverraid';rules='Atari River Raid. Fly up the river; steer left and right between the banks, avoid or shoot ships, helicopters and bridges, fly over fuel depots to refuel.'
# Road Runner was measured in diag_atari_action_pixels_v1 (unresponsive in over half of random-play states) and replaced by River Raid (journal 31-32).
ATARI_GAMES=dict(atari_pong=AtariPong,atari_breakout=AtariBreakout,atari_enduro=AtariEnduro,atari_riverraid=AtariRiverRaid)
def make(name,**kw):return (GAMES[name] if name in GAMES else ATARI_GAMES[name])(**kw)
