"""PROTOCOL_v3 amendment 20 (benchmark/PROTOCOL_v3_amendment20_enduro_1step.md): Enduro played exactly as
benchmark/enduro_play.py (amendment 7 goal, unchanged file) with two planner options: --min-hold (shortest button
hold in a random plan; 2 = amendment 7) and --brake (add down, downright, downleft to the plan bank).
.venv/bin/python benchmark/enduro_play_v2.py --heads benchmark/runs/s3_atari_enduro_heads_ckpt24000_v1 --out benchmark/runs/s3_atari_enduro_play_ckpt24000_1step_v1 --min-hold 1
"""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'blog_experiments'),str(ROOT/'benchmark')]
from benchmark import games as G
from benchmark.enduro_play import EnduroPlanner,play,NAME
BRAKE=('down','downright','downleft')

class EnduroPlannerV2(EnduroPlanner):
    """EnduroPlanner with a settable shortest hold (the base class reads self.min_hold in plans()) and, with brake,
    three more buttons; the constant plans stay first, so plan 0 is still "hold fire"."""
    def __init__(self,heads,bank=64,shuffled=False,min_hold=2,brake=False):
        super().__init__(heads,bank,shuffled=shuffled,min_hold=min_hold);self.brake=brake
    def start(self,game,seed):
        super().start(game,seed)
        if self.brake:self.moves=self.moves+[next(i for i,v in game.action_names.items() if v==k) for k in BRAKE]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--heads',required=True);ap.add_argument('--out',required=True);ap.add_argument('--players',nargs='+',default=['jepa','shuffled'],choices=['jepa','shuffled']);ap.add_argument('--seeds',type=int,nargs='+');ap.add_argument('--cap',type=int,default=2000);ap.add_argument('--bank',type=int,default=64);ap.add_argument('--min-hold',type=int,default=2);ap.add_argument('--brake',action='store_true');ap.add_argument('--clip-seed',type=int);args=ap.parse_args()
    out=ROOT/args.out;assert not out.exists(),f'{out} exists: every run gets a new versioned directory';out.mkdir(parents=True);torch.set_num_threads(4);heads=ROOT/args.heads;hp=json.loads((heads/'protocol.json').read_text());seeds=args.seeds or G.ATARI_SEEDS[NAME]
    probe=EnduroPlannerV2(heads,args.bank);assert probe.name==NAME;skip=int(probe.a.skip)
    sources=[Path(__file__),ROOT/'benchmark/enduro_play.py',ROOT/'benchmark/atari_play.py',ROOT/'benchmark/atari_heads.py',ROOT/'benchmark/games.py',ROOT/'benchmark/atari_players.py',ROOT/'benchmark/train_jepa_v2.py',ROOT/'aqmario/model.py']
    (out/'protocol.json').write_text(json.dumps(dict(protocol='benchmark/PROTOCOL_v3_amendment20_enduro_1step.md',game=NAME,frames_per_decision=skip,args=vars(args),seeds=seeds,checkpoint_sha256=hp['checkpoint_sha256'],head_sha256=hashlib.sha256((heads/'head.pt').read_bytes()).hexdigest(),goal='amendment 7, unchanged: sum over 8 imagined steps of [car drawn] x max(0, 16 px - |player x - car x|)^2; fire when no car is read on the current real frame; no score or reward',sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
    rows={};game=G.make(NAME,frames_per_decision=skip)
    for kind in args.players:
        planner=EnduroPlannerV2(heads,args.bank,shuffled=kind=='shuffled',min_hold=args.min_hold,brake=args.brake);rows[kind]=[]
        for s in seeds:
            keep=kind=='jepa' and s==(args.clip_seed or seeds[0]);r,screens=play(game,s,args.cap,kind,planner,keep);rows[kind].append(r);print(kind,s,r['score'],r['decisions'],r['ended'],r.get('planned_decisions'),round(r['seconds_per_decision'],3),flush=True)
            if keep:np.savez_compressed(out/f'screens_jepa_{s}.npz',screens=np.stack(screens))
            (out/'results.json').write_text(json.dumps(dict(rows=rows,summary={k:dict(mean=float(np.mean([x['score'] for x in v])),std=float(np.std([x['score'] for x in v])),games=len(v)) for k,v in rows.items()}),indent=1))
if __name__=='__main__':main()
