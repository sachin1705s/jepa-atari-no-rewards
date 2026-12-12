"""Chart for a diag_breakout_lives.py run (system python3: numpy + matplotlib).
python3 benchmark/render_breakout_lives.py benchmark/runs/diag_breakout_lives_v1"""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
LABELS=[('at_the_serve','lost straight off the serve','#c44e52'),('far_miss','far miss (gap > 8 px)','#dd8452'),('near_miss','near miss (gap ≤ 8 px)','#4c72b0'),('ball_not_seen','ball not seen','#8c8c8c')]
def nice(spec):
    run,row=spec.split(':');who={'jepa':'planner','scripted':'screen reader','shuffled':'shuffled'}.get(row,row);return f"{who}\n{Path(run).name.replace('s3_atari_breakout_','')}"
def main():
    run=Path(sys.argv[1]);run=run if run.is_absolute() else ROOT/run;res=json.loads((run/'results.json').read_text())['groups'];ver=(run/'verification.json');ok=ver.exists() and json.loads(ver.read_text())['verified']
    specs=list(res);fig,ax=plt.subplots(1,4,figsize=(19,5.6))
    # 1: what kind of miss
    left=np.zeros(len(specs))
    for key,name,col in LABELS:
        v=np.array([res[s]['summary']['label_share'][key] for s in specs]);ax[0].barh(range(len(specs)),v,left=left,color=col,label=name)
        for i,x in enumerate(v):
            if x>0.06:ax[0].text(left[i]+x/2,i,f"{res[specs[i]]['summary']['labels'][key]}",ha='center',va='center',color='white',fontsize=10)
        left+=v
    ax[0].set_yticks(range(len(specs)));ax[0].set_yticklabels([nice(s)+f"\n{res[s]['summary']['lives_lost']} lives, mean score {res[s]['summary']['mean_score']:.1f}" for s in specs],fontsize=8);ax[0].invert_yaxis();ax[0].set_xlim(0,1);ax[0].set_xlabel('share of lost lives (count in bar)');ax[0].set_title('How each life was lost');ax[0].legend(fontsize=7,loc='lower center',bbox_to_anchor=(0.5,-0.36),ncol=2)
    cols=plt.cm.tab10(np.arange(len(specs)))
    # 2: gap beyond the paddle edge
    bins=np.arange(0,104,4)
    for s,c in zip(specs,cols):
        g=[min(l['miss_gap_px'],100) for gm in res[s]['games'] for l in gm['lives'] if l['miss_gap_px'] is not None];ax[1].hist(g,bins=bins,histtype='step',lw=2,color=c,label=nice(s).replace('\n',' '))
    ax[1].axvline(8,color='k',ls=':',lw=1);ax[1].set_xlabel('gap between ball and paddle edge at the last frame the ball is seen, px');ax[1].set_ylabel('lost lives');ax[1].set_title('How far the paddle was');ax[1].legend(fontsize=7)
    # 3: what the ball last bounced off
    keys=['serve','wall','paddle','bricks','unknown'];w=0.8/len(specs)
    for i,(s,c) in enumerate(zip(specs,cols)):
        n=max(1,res[s]['summary']['lives_lost']);ax[2].bar(np.arange(len(keys))+i*w,[res[s]['summary']['last_bounce'][k]/n for k in keys],w,color=c)
    ax[2].set_xticks(np.arange(len(keys))+0.4-w/2);ax[2].set_xticklabels(['nothing\n(serve)','side wall','paddle','bricks','unknown']);ax[2].set_ylabel('share of lost lives');ax[2].set_title('Last thing the ball bounced off')
    # 4: what the paddle was doing
    keys=['toward','still','away','unknown']
    for i,(s,c) in enumerate(zip(specs,cols)):
        n=max(1,res[s]['summary']['lives_lost']);ax[3].bar(np.arange(len(keys))+i*w,[res[s]['summary']['paddle_motion'][k]/n for k in keys],w,color=c)
    ax[3].set_xticks(np.arange(len(keys))+0.4-w/2);ax[3].set_xticklabels(['toward\nthe ball','standing\nstill','away from\nthe ball','unknown']);ax[3].set_ylabel('share of lost lives');ax[3].set_title('Paddle in the last 2 decisions')
    for a in ax[2:]:a.legend(handles=[plt.Rectangle((0,0),1,1,color=c) for c in cols],labels=[nice(s).replace('\n',' ') for s in specs],fontsize=7)
    fig.suptitle('Breakout: where lives are lost (amendment 15 part C; screen pixels only)'+('' if ok else '  [NOT VERIFIED]'),fontsize=13);fig.tight_layout(rect=(0,0.02,1,0.95));out=run/'breakout_lives.png';fig.savefig(out,dpi=130);print(out)
if __name__=='__main__':main()
