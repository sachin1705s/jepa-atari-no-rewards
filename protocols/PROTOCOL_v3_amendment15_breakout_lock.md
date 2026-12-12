# PROTOCOL_v3 — Amendment 15 (2026-12-11) — Breakout 140 px: selection by forecast, fresh-seed check, lost-life diagnostic, interim lock

the project lead, 2026-12-11: "lets go with your recommendation for the breakout" (the recommendation: fresh-seed
check and lost-life diagnostic now, lock checkpoint 24000 with the 1-step planner as the interim Breakout
model, then one paid retrain with more updates and clean-player recordings). Written before any game on
the fresh seeds and before the diagnostic script exists. Parts A–C are free and local. The paid retrain is
amendment 16, written after part C and before launch.

## Part A — selection rule for this run

For `s1_atari_breakout_140_moving_h8_v1` the checkpoint of record becomes: among gate-passing checkpoints,
the one with the **lowest step-1 ball x forecast error on the validation recordings** (amendment 5's
forecast check; frames only). Values already measured, px: 4000 16.9, 8000 15.4, 12000 11.9, 16000 10.3,
20000 8.3, 24000 7.0 → **24000**.

Stated plainly: this rule is adopted after play results on all six checkpoints were seen (amendments 10,
12, 13), so it is not a pre-registered selection for this run. Amendment 10's registered result (rule
picks 4000, fails) stands next to it. The rule uses no play score, and it is the rule proposed for later
runs; whether it replaces the shuffled/true rule for other games is decided per game by the project lead.

## Part B — fresh-seed check (the honest number for the lock)

- Head `s3_atari_breakout_heads_v3_exploratory_ckpt24000` (unchanged, not refit), goal v2 with FIRE to
  serve, bank 64, cap 3,000, `--min-hold 1`.
- Seeds **45100–45109** (never played by any player). Rows: planner, shuffled ablation, screen-reading
  player, uniform random. Run `s3_atari_breakout_play_v6`, verified with `verify_atari_play.py`, clip
  seed 45100.
- Reading, fixed now: "confirmed" if planner mean − shuffled mean exceeds the sum of the two standard
  deviations (amendment 12's bar, which seeds 45000–45009 missed at 8.10 against 8.14). Otherwise
  "above shuffled, bar not cleared" if the gap exceeds the larger standard deviation, else "not
  confirmed". Both seed sets are reported; nothing is pooled.

## Part C — where lives are lost (report only)

- Script `benchmark/diag_breakout_lives.py`: replays the recorded planner games of
  `s3_atari_breakout_play_v5` and `_v6` (and the screen-reading player's games of `_v6` as a reference)
  in a bare emulator and, at every lost life, records from screen pixels only: horizontal distance between
  paddle centre and ball at the last frame the ball is visible, ball horizontal speed over the last
  decisions, whether the ball last came off a brick, the wall or the paddle, decisions since the serve,
  and the planner's actions over the last 8 decisions. Life loss is read from the emulator's lives counter,
  for bookkeeping only; nothing from it enters a model or a planner.
- Output `benchmark/runs/diag_breakout_lives_v1/` with results, a verifier and a chart. No tuning follows
  from it inside this amendment; it informs amendment 16's settings.

## Part D — interim lock

After part B, checkpoint 24000 + head v3 + 1-step planner (min-hold 1, bank 64, goal v2) is recorded as
the **interim Breakout model** in the journal with part B's reading attached, whatever that reading is. It
stays interim until amendment 16's retrain is tested.

## Addendum (2026-12-11, later; written before the run below)

the project lead: "check which checkpoint was working the best, lock it for now ... so its saved work".
- The lock is made now, not after part B: `benchmark/ATARI_LOCKED_MODELS.json` records checkpoint 24000 +
  head v3 + 1-step planner with file hashes; the two files are made read-only. Part B's reading is added
  to the entry when it arrives.
- One gap in "which works best": the 1-step planner was only played on checkpoint 24000; checkpoint 20000
  had the best 2-step mean (8.1 ± 4.4 against 6.5 ± 2.2, inside the noise). Run
  `s3_atari_breakout_play_ckpt20000_1step_v1`: head `s3_atari_breakout_heads_ckpt20000_v1`, seeds
  45000–45009, `--min-hold 1`, planner and shuffled, verified. Diagnostic: it answers the project lead's question
  and is reported next to `s3_atari_breakout_play_v5`. The lock moves to 20000 only if the project lead says so.
