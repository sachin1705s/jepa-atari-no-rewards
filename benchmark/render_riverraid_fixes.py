"""Chart for PROTOCOL_v3 amendment 19: River Raid on the old 84 px model, old goal against goal v2 in three planner
configurations, with yardsticks; and what each planner shot and how it lost lives. Only verified runs are drawn;
a run that is missing or unverified is left out and named in the title.
python3 benchmark/render_riverraid_fixes.py benchmark/runs/riverraid_fixes_v1.png"""
import json,sys
from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'benchmark/runs'
CONF=[('old goal\n(amendment 9)','s3_atari_riverraid_play_v1','diag_riverraid_v1'),('goal v2\nholds 2-4','s3_atari_riverraid_play_v2a','diag_riverraid_play_v2a_v1'),('goal v2\nholds 1-4','s3_atari_riverraid_play_v2b','diag_riverraid_play_v2b_v1'),('goal v2\nholds 1-4\n+ brake','s3_atari_riverraid_play_v2c','diag_riverraid_play_v2c_v1')]
def load(run):
    p=R/run
    if not (p/'results.json').exists() or not (p/'verification.json').exists() or not json.loads((p/'verification.json').read_text())['verified']:return None
    return json.loads((p/'results.json').read_text())['summary']
def main():
    out=Path(sys.argv[1]);out=out if out.is_absolute() else ROOT/out;base=load('diag_riverraid_v1');assert base,'amendment 17 run missing'
    fig,(a,b)=plt.subplots(1,2,figsize=(16,6.4));x=0;ticks=[];labels=[];missing=[]
    for name,run,diag in CONF:
        s=load(run)
        if s is None:missing.append(run);continue
        for k,col,off in (('shuffled','#c58af9',0),('jepa','#7b3fe4',1)):
            a.bar(x+off*0.8,s[k]['mean'],0.8,yerr=s[k]['std'],color=col,capsize=4,edgecolor='black',linewidth=.6,label={'shuffled':'shuffled ablation','jepa':'JEPA planner'}[k] if x==0 else None);a.text(x+off*0.8,s[k]['mean']+s[k]['std']+60,f"{s[k]['mean']:.0f}",ha='center',fontsize=11,fontweight='bold')
        ticks.append(x+0.4);labels.append(name);x+=2.4
    for key,label,col,ls in (('hold_fire','hold fire, never steer','#5f6368',':'),('random','random buttons','#9aa0a6','--'),('scripted','screen reader + 20% random','#f29d38','--'),('scripted_clean_cap1000','screen reader, no random','#d9730d','-')):
        a.axhline(base[key]['mean'],color=col,linestyle=ls,linewidth=1.6,label=f"{label} ({base[key]['mean']:.0f})")
    orc=load('s3_atari_riverraid_play_v2_oracle')
    if orc:a.axhline(orc['oracle']['mean'],color='#188038',linestyle='-.',linewidth=1.6,label=f"goal v2 with a perfect model, 2 games ({orc['oracle']['mean']:.0f})")
    a.set_xticks(ticks);a.set_xticklabels(labels,fontsize=10);a.set_ylabel('Score (mean of 10 games, bars = standard deviation)',fontsize=11);a.set_ylim(0,4300);a.grid(axis='y',alpha=.3);a.legend(fontsize=9,loc='upper left')
    a.set_title('River Raid, old 84 px model: do the free fixes help?\nseeds 47000-47009, cap 1,000, replay-verified'+(f"\n(not drawn, missing or unverified: {', '.join(missing)})" if missing else ''),fontsize=12)
    x=0;ticks=[];labels=[]
    for name,run,diag in CONF:
        d=load(diag)
        if d is None or 'jepa' not in d:continue
        j=d['jepa'];shot=sum(v for k,v in j['events_per_game'].items() if k!='500');c=j['lives_lost_by_cause']
        b.bar(x,shot,0.7,color='#4c78a8',edgecolor='black',linewidth=.5,label='enemies + depots shot per game' if x==0 else None);b.bar(x+0.75,c.get('bank',0)/j['games'],0.7,color='#54a24b',edgecolor='black',linewidth=.5,label='lives lost to the bank, per game' if x==0 else None);b.bar(x+1.5,c.get('object',0)/j['games'],0.7,color='#e45756',edgecolor='black',linewidth=.5,label='lives lost to an object, per game' if x==0 else None)
        for dx,v in ((0,shot),(0.75,c.get('bank',0)/j['games']),(1.5,c.get('object',0)/j['games'])):b.text(x+dx,v+0.4,f'{v:.1f}',ha='center',fontsize=10)
        ticks.append(x+0.75);labels.append(name);x+=3
    cl=base['scripted_clean_cap1000'];b.axhline(sum(v for k,v in cl['events_per_game'].items() if k!='500'),color='#d9730d',linewidth=1.6,label='shot per game by the no-random screen reader')
    b.set_xticks(ticks);b.set_xticklabels(labels,fontsize=10);b.set_ylabel('Per game (JEPA planner rows)',fontsize=11);b.set_title('Did aiming raise kills, did the bank term remove bank crashes?',fontsize=12);b.grid(axis='y',alpha=.3);b.legend(fontsize=9,loc='upper left');b.set_ylim(0,60)
    fig.tight_layout();fig.savefig(out,dpi=110);print(out,'missing:',missing)
if __name__=='__main__':main()
