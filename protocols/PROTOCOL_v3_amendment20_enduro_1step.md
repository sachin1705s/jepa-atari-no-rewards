# PROTOCOL_v3 — Amendment 20 (2026-12-12) — Enduro 140 px: 1-step holds, and brake buttons, on the final checkpoint

Own file. the project lead asked whether the Enduro numbers were with the 1-step or the 2-step planner. They were all
2-step (holds of 2–4 decisions; `enduro_play.py` has no option). Written before any game below. Free, local.

Why: `--min-hold 1` beat holds of 2–4 on both 140 px models that have it (Breakout checkpoint 24000: 12.3
against 6.5 bricks; Pong: −7.4 against −14.6). An Enduro decision is 8 frames, so a 2-step hold commits the
car to one direction for 16 frames or more. On River Raid (amendment 19) adding brake buttons to the bank
was the one planner change that lifted the planner row (not past its fixed bar).

- Code: new file `benchmark/enduro_play_v2.py` (`--min-hold`, `--brake`); `enduro_play.py` is unchanged, so
  the per-checkpoint runs of amendment 14, still in flight, keep one source hash. Goal, head, bank size and
  everything else exactly as amendment 7 / 11. Verifier `verify_enduro_play.py`, unchanged.
- Model: `s1_atari_enduro_140_moving_h8_v1` checkpoint 24000, head `s3_atari_enduro_heads_ckpt24000_v1`
  (unchanged, not refit). Seeds 46000–46004, games to the console's own end, safety cap 2,000, bank 64.
- Rows, planner and its shuffled ablation each:
  - `s3_atari_enduro_play_ckpt24000_1step_v1`: buttons fire, rightfire, leftfire; holds 1–4.
  - `s3_atari_enduro_play_ckpt24000_1step_brake_v1`: the same plus down, downright, downleft (no
    accelerator); holds 1–4.
- Compared with the verified 2-step rows on the same seeds: planner 30.2 ± 9.8, shuffled 22.2 ± 11.6
  (amendment 14 addendum); hold fire 16.0; screen reader with no random 67.6 ± 11.7.
- Reading, fixed now: a row **helps** if its planner beats its own shuffled ablation and the 2-step planner
  (30.2) by more than the larger of the standard deviations involved. Otherwise "no change". Five games
  is a small sample; a row that helps is repeated on seeds 46005–46009 before it is relied on.
- Checkpoint 24000 is used because it is the final one the project lead asked about and has the best forecast of the
  two tested so far; this is not a selection by play score, and no checkpoint is selected here.
