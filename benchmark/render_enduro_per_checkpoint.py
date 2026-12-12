"""Amendment 14 (Enduro 140 px, diagnostic): one table and one chart over the six checkpoints of
s1_atari_enduro_140_moving_h8_v1. Reads only results/verification files already written by atari_heads.py,
enduro_play.py and verify_enduro_play.py; yardsticks come from s3_atari_enduro_play_v2 restricted to the
same five seeds. System python3 (matplotlib): python3 benchmark/render_enduro_per_checkpoint.py"""
import json,statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'benchmark'/'runs';CK=[4000,8000,12000,16000,20000,24000];SEEDS=[46000,46001,46002,46003,46004]
def ms(x):return (sum(x)/len(x),st.pstdev(x))
def main():
    gates={g['step']:g for g in json.loads((R/'s1_atari_enduro_140_moving_h8_v1'/'gates.json').read_text())};rows=[]
    for n in CK:
        if not (R/f's3_atari_enduro_play_ckpt{n}_v1'/'verification.json').exists():print('not finished yet:',n);continue
        h=json.loads((R/f's3_atari_enduro_heads_ckpt{n}_v1'/'results.json').read_text());p=json.loads((R/f's3_atari_enduro_play_ckpt{n}_v1'/'results.json').read_text());vp=R/f's3_atari_enduro_play_ckpt{n}_v1'/'verification.json'
        v=json.loads(vp.read_text())['verified'] if vp.exists() else None;games=p['rows']['jepa'];assert [g['seed'] for g in games]==SEEDS,n
        sc=[g['score'] for g in games];m,s=ms(sc);f={i['step']:(i['ball_forecast_error_px'],i['ball_stays_put_error_px']) for i in h['imagined_by_step']}
        rows.append(dict(checkpoint=n,shuffled_over_true=gates[n]['shuffled_over_true'],rank=gates[n]['effective_rank'],car_x_r2=h['real_validation']['ball_x_r2'],car_drawn_acc=h['real_validation']['ball_drawn_accuracy'],player_x_r2=h['real_validation']['paddle_r2'],forecast={k:f[k] for k in (1,4,8)},scores=sc,mean=m,std=s,ended=[g['ended'] for g in games],decisions=[g['decisions'] for g in games],verified=v))
    old=json.loads((R/'s3_atari_enduro_play_v2'/'results.json').read_text());assert json.loads((R/'s3_atari_enduro_play_v2'/'verification.json').read_text())['verified'];yard={}
    for k,gs in old['rows'].items():
        sc=[g['score'] for g in gs if g['seed'] in SEEDS];assert len(sc)==5;m,s=ms(sc);yard[k]=dict(scores=sc,mean=m,std=s)
    out=dict(protocol='benchmark/PROTOCOL_v3_amendment14_enduro_per_checkpoint.md',seeds=SEEDS,std='population, over 5 games',checkpoints=rows,yardsticks_from='benchmark/runs/s3_atari_enduro_play_v2 (verified), same five seeds',yardsticks=yard);(R/'enduro_140_per_checkpoint.json').write_text(json.dumps(out,indent=1))
    L=['| Checkpoint | shuffled/true | rank | car x R² | car drawn acc | forecast / stays-put px (step 1, 4, 8) | play mean ± std | per game | verified |','|---|---|---|---|---|---|---|---|---|']
    for r in rows:L.append(f"| {r['checkpoint']} | {r['shuffled_over_true']:.2f} | {r['rank']:.1f} | {r['car_x_r2']:.3f} | {r['car_drawn_acc']:.3f} | "+', '.join(f"{r['forecast'][k][0]:.1f} / {r['forecast'][k][1]:.1f}" for k in (1,4,8))+f" | {r['mean']:.1f} ± {r['std']:.1f} | {', '.join(str(int(x)) for x in r['scores'])} | {r['verified']} |")
    L+=['','| Yardstick (same five seeds, s3_atari_enduro_play_v2) | mean ± std | per game |','|---|---|---|']
    names=dict(jepa='old 84 px planner',shuffled='old 84 px shuffled ablation',hold_fire='hold fire',scripted='screen reader, 20% random',scripted_clean='screen reader, no random',random='uniform random')
    for k,v in yard.items():L.append(f"| {names.get(k,k)} | {v['mean']:.1f} ± {v['std']:.1f} | {', '.join(str(int(x)) for x in v['scores'])} |")
    (R/'enduro_140_per_checkpoint.md').write_text('\n'.join(L)+'\n');print('\n'.join(L))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,(a,b)=plt.subplots(1,2,figsize=(12,4.6));x=[r['checkpoint'] for r in rows]
    a.errorbar(x,[r['mean'] for r in rows],yerr=[r['std'] for r in rows],marker='o',color='#1f4e9c',capsize=4,label='planner, 140 px model (5 games)')
    for k,c,ls in (('scripted_clean','#2a7f3f','-'),('scripted','#7fb08a','--'),('hold_fire','#b5651d','-'),('jepa','#888888',':')):a.axhline(yard[k]['mean'],color=c,ls=ls,lw=1.5,label=f"{names[k]} ({yard[k]['mean']:.1f})")
    a.set_xticks(x);a.set_xlabel('checkpoint (updates)');a.set_ylabel('cars passed, net (full first day)');a.set_title('Enduro play by checkpoint, seeds 46000-46004');a.set_ylim(bottom=0);a.legend(fontsize=8,loc='center right');a.grid(alpha=.3)
    b.plot(x,[r['forecast'][1][0] for r in rows],marker='o',color='#1f4e9c',label='imagined car x error, step 1');b.plot(x,[r['forecast'][1][1] for r in rows],marker='s',color='#b5651d',ls='--',label='"car stays put" error, step 1')
    b.plot(x,[r['forecast'][8][0] for r in rows],marker='o',color='#7aa0d8',label='imagined car x error, step 8');b.plot(x,[r['forecast'][8][1] for r in rows],marker='s',color='#e0b48a',ls='--',label='"car stays put" error, step 8')
    b.set_xticks(x);b.set_xlabel('checkpoint (updates)');b.set_ylabel('car x error, px');b.set_title('Forecast check (lower is better; pass = below stays-put)');b.set_ylim(bottom=0);b.legend(fontsize=8);b.grid(alpha=.3)
    fig.suptitle('Enduro 140 px retrain, every checkpoint (amendment 14, diagnostic)',fontsize=11);fig.tight_layout();fig.savefig(R/'enduro_140_per_checkpoint.png',dpi=140);print('wrote',R/'enduro_140_per_checkpoint.png')
if __name__=='__main__':main()
