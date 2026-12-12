"""Chart for PROTOCOL_v3 amendment 17: River Raid score per player and where the points come from.
python3 benchmark/render_riverraid_players.py benchmark/runs/diag_riverraid_v1 benchmark/runs/riverraid_players_v1.png"""
import json,sys
from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
ROWS=[('random','Random\nbuttons','#9aa0a6'),('hold_fire','Hold fire,\nnever steer','#9aa0a6'),('shuffled','Planner,\nshuffled plan','#c58af9'),('jepa','JEPA planner\n(84 px model)','#7b3fe4'),('scripted','Screen reader\n+20% random','#f29d38'),('scripted_clean_cap1000','Screen reader\nno random','#d9730d')]
KINDS=[('ship','Ships (30)','#4c78a8'),('helicopter','Helicopters (60)','#72b7b2'),('fuel_depot','Fuel depots shot (80)','#e45756'),('jet','Jets (100)','#b279a2'),('bridge','Bridges (500)','#54a24b')]
def main():
    run=Path(sys.argv[1]);run=run if run.is_absolute() else ROOT/run;out=Path(sys.argv[2]);out=out if out.is_absolute() else ROOT/out
    assert json.loads((run/'verification.json').read_text())['verified'],'run is not verified';s=json.loads((run/'results.json').read_text())['summary']
    fig,(a,b)=plt.subplots(1,2,figsize=(15,6.2));x=range(len(ROWS))
    a.bar(x,[s[k]['mean'] for k,_,_ in ROWS],yerr=[s[k]['std'] for k,_,_ in ROWS],color=[c for _,_,c in ROWS],capsize=5,edgecolor='black',linewidth=.6)
    for i,(k,_,_) in enumerate(ROWS):a.text(i,s[k]['mean']+s[k]['std']+70,f"{s[k]['mean']:.0f}",ha='center',fontsize=12,fontweight='bold')
    a.set_xticks(list(x));a.set_xticklabels([n for _,n,_ in ROWS],fontsize=10);a.set_ylabel('Score (mean of 10 games, bars = standard deviation)',fontsize=11);a.set_title('River Raid: score per player\nseeds 47000-47009, cap 1,000 decisions, replay-verified',fontsize=12);a.set_ylim(0,4700);a.grid(axis='y',alpha=.3)
    bottom=[0.0]*len(ROWS)
    for key,label,col in KINDS:
        v=[s[k]['points_per_game'].get(key,0.0) for k,_,_ in ROWS];b.bar(x,v,bottom=bottom,color=col,label=label,edgecolor='black',linewidth=.4);bottom=[p+q for p,q in zip(bottom,v)]
    b.set_xticks(list(x));b.set_xticklabels([n for _,n,_ in ROWS],fontsize=10);b.set_ylabel('Points per game, by what was shot',fontsize=11);b.set_title('Where the points come from\n(the planner\'s goal is "stay in clear water": it does not aim at anything)',fontsize=12);b.legend(fontsize=10,loc='upper left');b.set_ylim(0,4700);b.grid(axis='y',alpha=.3)
    fig.tight_layout();fig.savefig(out,dpi=110);print(out)
if __name__=='__main__':main()
