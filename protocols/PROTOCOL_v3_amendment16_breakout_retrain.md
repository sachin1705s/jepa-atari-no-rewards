# PROTOCOL_v3 — Amendment 16 (2026-12-11) — DRAFT — Breakout 140 px: longer training on wider recordings

**DRAFT, not launched.** Prepared by the Breakout agent for the main session to finalise. the project lead approved
one paid Breakout retrain on 2026-12-11 ("lets go with your recommendation for the breakout"). Stage
`s1-atari-breakout-140-long` (forked with `aq fork` from `s1-atari-breakout-140`; only `recipe.yaml`,
`data/collection.json` and `instructions.md` differ), run `s1_atari_breakout_140_long_h8_v1`.

## What is known going in (all verified unless marked)

- Amendment 13: on `s1_atari_breakout_140_moving_h8_v1` the step-1 ball x forecast error fell at every
  checkpoint and had not flattened at the end, px: 16.9, 15.4, 11.9, 10.3, 8.3, 7.0 (4000 … 24000;
  "stays put" is 5.0). Play with 2-step holds rose with it: 1.3, 2.6, 3.6, 5.3, 8.1, 6.5.
- Amendment 15 part B: interim model (checkpoint 24000, 1-step planner) on fresh seeds 45100–45109:
  planner 14.9 ± 8.1, shuffled 5.5 ± 2.1, screen reader 27.2 ± 13.1, random 1.3 ± 1.4. Reading: above
  shuffled, bar not cleared (gap 9.4; larger std 8.1; sum of stds 10.2). Seeds 45000–45009: 12.3 ± 6.0
  against 4.2 ± 2.1.
- Amendment 15 part C (`diag_breakout_lives_v1`, 100 planner lives over both seed sets, 50 screen-reader
  lives):
  - **37 of 100 planner lives are lost straight off the serve** with no return at all (screen reader: 6 of
    50). In 24 of those 37 the paddle did not move for the last 6 or more decisions, and the median gap
    between ball and paddle edge was 11 px: the paddle follows the served ball part of the way, then parks
    short of it and stops.
  - Over all 100 planner lives the paddle was standing still in the last two decisions in 50 (screen
    reader: 3 of 50) and moving away in 13. 76 of 100 misses had a gap of 16 px or less, one paddle width.
  - Fast balls are not the planner's problem yet: 21 of 100 lost lives had the sped-up ball, against 24 of
    50 for the screen reader, which survives long enough to meet it. The planner averages 8.2 and 9.4
    paddle returns per game against the screen reader's 14.2.
- Exploratory, **not verified, one game (seed 45000), three lost lives** (script
  `scratchpad/breakout_long/explore_serve.py`, re-running the planner on its own recorded game): in the
  last 5–8 decisions before the ball reaches the paddle row, the model's imagined ball leaves its straight
  line and drifts toward wherever the paddle is (real ball 142 px, imagined 125–134 with the paddle at
  126), and stays "drawn" after it would be lost. With the ball imagined to arrive at the paddle, standing
  still costs least. The readout of the current frame was right in those frames (ball within about 5 px).
  This is a pointer to a cause, not an established one.
- Recording policies, measured on 8 training seeds each (exploratory, no model, script
  `scratchpad/breakout_long/policy_lengths.py`): random play 159 decisions per game, 0.1 returns per miss,
  mean miss gap 59 px; screen reader with 20% random 696 decisions (cap 1,000), 2.3 returns per miss, gap
  13 px; screen reader with no random 950 decisions at cap 1,000 (half the games cut) and 1,109 uncapped
  (longest 1,333), 4.2–4.9 returns per miss, gap 8 px, score 37.5 / 51.0.

## Changes relative to amendment 10's recipe (one bundled run)

| Setting | `s1_atari_breakout_140_moving_h8_v1` | this run |
|---|---|---|
| Updates | 24,000 | **48,000** (checkpoint every 4,000: 12 checkpoints) |
| Recorded games | 128: even random, odd screen reader with 20% random | **192 in thirds**: 64 random, 64 screen reader with 20% random, 64 screen reader with no random (`scripted_clean: true`) |
| Recording cap | 1,000 decisions | **1,500** (lets the no-random games reach their own end) |

Everything else identical: 140 px, `--moving 1 --moving-cell 5`, `--diff`, SIGReg 3, inverse 1, contrast 1,
context 3, horizon 8, batch 8, warm 2,000, lr 3e-4, seed 48, skip 4, 20% scripted noise, no teacher.
Training seeds 51000–51191 (the first 128 are the old run's seeds; the policy assigned to each seed changes
with the thirds), validation 53000–53015 (also in thirds now). Labels: frames and input actions only.

Recipe diff against `stages/s1-atari-breakout-140/recipe.yaml`:

```
run_name:  s1_atari_breakout_140_moving_h8_v1 -> s1_atari_breakout_140_long_h8_v1
probe_tag: atari_breakout_140_moving_h8       -> atari_breakout_140_long_h8
updates:   24000 -> 48000
episodes:  128   -> 192
cap:       1000  -> 1500
scripted_clean: true   (new line)
```

**Where the diagnostic changed the proposal.** The plan was 128 games in thirds. Part C says the planner's
commonest failure is a near miss it does not foresee (a gap of about one paddle width), and the measured
policies say near misses in the recordings come from the screen reader with 20% random (gap 13 px, 2.3
returns per miss), not from random play (gap 59 px). 128 games in thirds would have cut those games from
64 to 43. 192 in thirds keeps 64 random and 64 noisy games, the same counts as before, and adds the 64
no-random games on top. No other setting follows from the diagnostic.

**Size.** Expected about 64 × 159 + 64 × 712 + 64 × 1,109 ≈ 127,000 frames (old run: 58,702 transitions),
7.5 GB at 140 × 140 × 3. The largest the cap allows in practice (random games end by about 200 decisions,
both screen-reader thirds at the cap) is about 205,000 frames, 12.1 GB; amendment 11's Enduro run held
12.5 GB in the same 64 GB container. If collection or saving fails on size, the one relaunch uses
`cap: 1000` and says so.

**Stated beforehand.** With about 2.2 times the frames and 2 times the updates, each training window is
seen about as often as in the old run at 24,000 (384,000 window draws over about 127,000 windows, against
192,000 over 57,806). The run therefore tests "more and wider data at the same exposure", not "the same
data for longer". If the project lead prefers to raise exposure as well, 72,000 updates is the alternative; it costs
about 25 more L40S minutes and is a decision to make before launch, not after.

## Gates, selection, checks

- Four v2 gates unchanged. `aq stage eval` and `benchmark/verify_atari_s1.py` as before; the trainer's own
  `selected_checkpoint` (largest shuffled/true) is recorded and **not used**.
- **Selection for this run, fixed now:** among gate-passing checkpoints, the one with the lowest step-1
  ball x forecast error on this run's validation recordings (amendment 5's forecast check, one head fit per
  checkpoint with `atari_heads.py`, default settings, runs `s3_atari_breakout_heads_long_ckpt<N>_v1`). Ties
  within 0.1 px go to the later checkpoint. No play score enters the choice.
- Forecast px are compared inside this run only: its validation recordings contain no-random games the
  old run's did not, so 7.0 px on the old validation set is not the same yardstick.

## Budget

One launch through `aq stage s1-atari-breakout-140-long` (spawned on Modal, polled; never a blocking
client). The 24,000-update run took 1,554 s of training (about 26 L40S minutes) and 2,725 s in all.
Estimate here: about 3,100 s of training plus about 2,500–2,800 s of collection, twelve gate evaluations
and saving, **about 1.5–1.75 L40S hours**. Stop and report at 2.5 GPU-hours. One relaunch only for an
infrastructure or code crash before the first checkpoint. Every pulled `.pt` is load-checked.

Local smoke test, done 2026-12-11 (CPU, the recipe's own flags with 20 updates, 6 games, cap 80;
output in the session scratchpad, not in `benchmark/runs`): flags parse, the three policies record,
two checkpoints and `gates.json` written, 81 s. It proves the plumbing only.

## Test that follows (free, local)

- Head and forecast check on the selected checkpoint; steps 1, 4, 8 against stays-put reported.
- Play with the interim model's exact planner (`--min-hold 1`, bank 64, goal v2 with FIRE to serve, cap
  3,000): planner and shuffled on seeds **45100–45109** (`s3_atari_breakout_play_v7`) and on seeds
  **45000–45009** (`s3_atari_breakout_play_v8`), both verified by `verify_atari_play.py`. The screen-reader
  and random rows do not depend on the model and are read from `_v6` and `_v4`.
- `diag_breakout_lives.py` on the new planner games (`diag_breakout_lives_v2`), verified.

## Reading rules, fixed now

- **Play:** the retrain "helps" if on seeds 45100–45109 the new planner's mean exceeds the interim
  model's 14.9 by more than the larger of the two standard deviations (interim: 8.1). It "clears the bar"
  if planner − shuffled exceeds the sum of their standard deviations (amendment 12's bar). Seeds
  45000–45009 are reported next to it (interim 12.3 ± 6.0); nothing is pooled. With ten games and a spread
  of 8, a difference under about 8 points is not read as a difference.
- **Lost lives:** the share of lives lost straight off the serve is reported against 37 of 100. A fall to
  20 of 100 or fewer is read as the serve failure being addressed; this is a second reading, not the
  primary one.
- **Lock:** the interim lock (checkpoint 24000 of the old run) is replaced only if the play reading is
  "helps", and only by the project lead's word.
- Three changes are bundled (updates, policy mix, cap); a gain cannot be attributed to one of them.
- No planner or goal change is part of this amendment. If the serve failure survives the retrain, the
  exploratory pointer above (the imagined ball being pulled to the paddle) is the thing to test next, as
  its own amendment.
