"""Chart of the four gates per checkpoint for protocol-v3 stage-1 runs (recomputed values from verification.json).
python3 benchmark/render_atari_s1.py OUT.png RUN_DIR [RUN_DIR ...]
"""
import json,sys
from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ALLOW='--allow-unverified' in sys.argv;sys.argv=[a for a in sys.argv if a!='--allow-unverified']  # draws a run whose verification.json is not 'verified', labelled as such in the legend
out=Path(sys.argv[1]);runs=[Path(r) for r in sys.argv[2:]];fig,ax=plt.subplots(1,4,figsize=(15,3.6))
panels=[('shuffled_over_true','wrong-button error / real-button error',1.5),('gap_over_true','"right" vs noop gap / error',0.25),('effective_rank','effective rank',8.0),('prediction_mse','prediction error (dashed: nothing-changes error)',None)]
for r in runs:
    v=json.loads((r/'verification.json').read_text());assert v['verified'] or ALLOW,r;tag='' if v['verified'] else ' (recheck outside tolerance)';c=v['checkpoints'];x=[k['step'] for k in c]
    for a,(key,title,thr) in zip(ax,panels):
        line,=a.plot(x,[k['recomputed'][key] for k in c],marker='o',label=r.name+tag)
        if key=='prediction_mse':a.plot(x,[k['recomputed']['persistence_mse'] for k in c],ls='--',color=line.get_color())
        a.set_title(title,fontsize=9);a.set_xlabel('updates')
        if thr is not None:a.axhline(thr,color='gray',ls=':')
for a in ax:a.set_ylim(bottom=0)
ax[0].legend(fontsize=7);fig.tight_layout();fig.savefig(out,dpi=130);print('wrote',out)
