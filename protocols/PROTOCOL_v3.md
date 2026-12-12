# Real Atari protocol (v3, pre-registered 2026-12-08)

Question: can the same small self-supervised visual JEPA (screens and button presses only), trained per
game by one pipeline, drive a planner that plays real Atari 2600 games live with no input from a viewer?
Protocols v1 and v2 and every run under them stay untouched; this file adds a round beside them. Direction
and reasoning: journal sections 31–33.

## Games and timing

Real Atari through ale-py 0.12.1 (`benchmark/games.py`, class `Atari`): sticky actions off, emulator
seeded per episode, seed % 30 noop frames. Frames per decision come from the verified pixel test
(`benchmark/runs/diag_atari_action_pixels_v1`, `..._riverraid_v1`), not from convention:

| game | frames per decision | evaluation seeds | why |
|---|---|---|---|
| `atari_pong` | 4 | 44000–44009 | a button shows on frame 2 |
| `atari_breakout` | 4 | 45000–45009 | a button shows on frame 2 |
| `atari_enduro` | 8 | 46000–46009 | the car answers on frame 4–5; at 4 frames 54% of states show no action in one decision, at 8 none |
| `atari_riverraid` | 4 | 47000–47009 | a button shows on frame 2 when the jet is alive |

Actions are the game's minimal action set, encoded as five joystick bits (up, down, left, right, fire) in
the six-slot JEPA action input.

## Stage 1 — world model, judged by gates before any play

Trainer: `benchmark/train_jepa_v2.py --game atari_*`. Losses use screens and recorded button presses
only. The score is archived beside the frames for reporting and never enters a loss.

Input: the 210x160 console screen area-resized to **84x84**, plus frame-difference channels (`--diff`).
An informal check (scratch, not a registered run) found the Pong and Breakout ball keeps a peak contrast
of about 0.6 at 84px (0.69–0.71 at 112px). 112px is the named lever if an object is lost; it is not
tried before 84px has been judged.

Data, collected inside the trainer: 128 training episodes from seeds `1000 + ATARI_OFFSETS[game]`
onward, 16 validation episodes from `+2000`; even episodes uniform random, odd episodes the
screen-reading player of `benchmark/atari_players.py` with 20% random actions; at most 1,000 decisions
per episode. The screen-reading players read pixel colours and positions only (no emulator memory, no
reward).

Recipe (the round-2 "combo" at horizon 8, without the MinAtar-only motion head): prediction MSE +
3 SIGReg + 1 inverse-action cross-entropy + 1 action-contrast hinge, context 3, horizon 8, batch 8,
24,000 updates, learning rate 3e-4 dropping to 1e-4 after 2,000, training seed 48, checkpoint every 4,000.

Gates on validation data at every checkpoint, thresholds unchanged from protocol v2:

| gate | threshold |
|---|---|
| shuffled-action MSE / true-action MSE | >= 1.5 |
| "right" vs noop gap / true-action MSE | >= 0.25 |
| effective rank of validation latents | >= 8 |
| true-action MSE < persistence MSE | required |

The gap gate compares the action named `right` with noop (in Pong `fire` does nothing, so "the first
non-noop action" of v2 would measure nothing). Selection: the checkpoint with the largest
shuffled-over-true ratio among those passing every gate; none if none pass. Never by play score.

An object gate (can the ball, paddle, car or jet be read from real and imagined latents) is **not yet
defined** for real Atari: the v2 probe reads the MinAtar cell grid. It will be defined as an amendment,
with thresholds, before any stage-3 play; targets will come from the same pixel readers the
screen-reading players use.

## Pilot (the only runs this file authorises)

Pong only, two runs, one change between them:

| stage | run | change |
|---|---|---|
| `s1-atari-pong-base` | `s1_atari_pong_combo_h8_v1` | the recipe above, stop-gradient targets (as every round-2 run) |
| `s1-atari-pong-ema` | `s1_atari_pong_combo_h8_ema_v1` | plus `--ema 0.999`: targets from a momentum teacher |

Launched with `aq stage <name>` (spawned on Modal, polled; never a blocking client), judged with
`aq stage eval <name>` on the four gates, fail-closed. Reading rules, fixed now: if either run has a
selected checkpoint, the better recipe (larger shuffled-over-true at its selected checkpoint) becomes
the recipe for the other three games; if neither passes, no four-game round is launched and the failing
gate decides the next lever (resolution 112, more data, or the frames per decision), one at a time, as
an amendment. Each launch needs the project lead's go-ahead.

## Stage 3 — play (not authorised yet)

Planner as in protocol v2 (bank of button plans, horizon 8, replan every decision). Two frames-only goal
signals are planned, to be specified as an amendment before any play: "the screen keeps scrolling"
(Enduro, River Raid) and "the ball stays in play" (Pong, Breakout). Reference rows: uniform random and
the screen-reading players, on the evaluation seeds above. Known risk carried from round 2: on MinAtar
Breakout the predictor never imagined the ball passing the paddle.

## Verification

Every run: `protocol.json` with source hashes, `results.json`, gates recomputed from the saved
checkpoint and `validation.npz` by an independent script before any number is quoted, a chart rendered
with system `python3`, tests under `tests/`. Every checkpoint pulled from the Modal volume is load-checked.
All runs are kept, including failures.

## Amendment 1 (2026-12-09; journal section 35) — Pong: object gate, goal signal and first play

Written before any head is fit or any game is played by the model. the project lead asked to see the Pong model
play; this authorises stage 3 for Pong only, on the selected checkpoint of the pilot's better run
(`s1_atari_pong_combo_h8_v1`, checkpoint 24000). The encoder and predictor are never updated here.

- **Readout head** (`benchmark/atari_heads.py`): one small MLP on the frozen latent giving ball x, ball y,
  the right paddle's y (each as a fraction of the screen) and whether a ball is drawn. Targets come from
  pixel colours on the recorded screens only (the readers of `benchmark/atari_players.py`), obtained by
  replaying the stage-1 recordings from their seeds and actions. Fit on the first 48 training episodes,
  30 epochs, seed 0; no selection among heads.
- **Object gate**, on the 16 validation episodes: R² >= 0.5 for ball y and for paddle y read from real
  latents, and R² >= 0.25 for both read from latents imagined 3 steps ahead with the recorded actions.
  Reported for steps 1–8. If the gate fails the play result is still reported, labelled as such.
- **Goal signal** ("keep the paddle where the ball is"): cost of a plan = sum over the 8 imagined steps of
  p(ball drawn) x (paddle y - ball y)^2, all read by the head from imagined latents. No score, reward or
  emulator memory.
- **Planner** (`benchmark/atari_play.py`): 64 button plans of 8 decisions (noop, up, down held throughout,
  plus 61 random plans whose buttons change every 2–4 decisions), one predictor batch per decision, the
  first button of the cheapest plan is pressed, replanned every decision.
- **Play**: evaluation seeds 44000–44009, 4 frames per decision, cap 3,000 decisions per game (the score
  at the cap counts). Reference rows on the same seeds and cap: uniform random; the screen-reading player
  with 20% random actions; and one ablation, the same planner with the plans' buttons shuffled before
  they are pressed (planner `shuffled`). The clip shown is seed 44000, fixed here.
- **Verification**: every game's seed and button list is kept; `benchmark/verify_atari_play.py` replays
  them in a bare emulator and must reproduce the score.

## Amendment 2 (2026-12-09; journal section 36) — Pong goal: a plan may not profit from the ball vanishing

Amendment 1's play result stands as recorded (`s3_atari_pong_play_v1`). A diagnostic replay of seeds 44004
and 44001 (not a registered run) showed the head reads the real paddle and ball within 3–7 px and the
predictor imagines the buttons in the right direction, yet the planner pressed "down" on 71% of decisions
with the ball above the paddle in the lost game. The amendment-1 cost multiplies each imagined step by
the imagined p(ball drawn), so a plan in which the ball disappears (a missed ball) costs nothing.
Written before any game is played with the new goal:

- **Goal v2**: cost = sum over the 8 imagined steps of (paddle y - ball y)^2, with no visibility weight.
  When the head reads p(ball drawn) < 0.5 on the *current real* frame, the first plan (noop) is taken.
  Nothing else changes: same checkpoint, head, bank, seeds 44000–44009, cap 3,000, shuffled ablation.
  `benchmark/atari_play.py --goal v2`, run `s3_atari_pong_play_v2`. Random and screen-reading rows are
  deterministic and are those of v1.
- One change at a time: no loop-breaking and no arrival-aiming in this run. If games still fall into a
  repeating rally, that is the next amendment.

## Amendment 3 (2026-12-09; journal section 36) — Pong: breaking a repeating rally

Written while the amendment-2 games are still running and before any game is played with this change.
Pong is deterministic, and under "paddle y = ball y" the ball meets the middle of the paddle and leaves
at the same angle, so a rally can repeat without end (amendment-1 run: five of ten games stop scoring by
decision 259–519; the live page stayed in one game for 132,336 decisions).

- **Goal v3** = goal v2 with an aim offset d: cost = sum over the 8 imagined steps of
  (paddle y - ball y - d)^2, d = 0 at the start of every game.
- **Loop detection, screens only**: the planner keeps the set of 84px screens it has seen since d last
  changed. When the current screen is identical to one in that set, the rally is repeating: d is redrawn
  uniformly from {-6, -3, +3, +6} px (never the current value) with the game's seeded generator, and the
  set is emptied. The paddle is 16 px tall, so the ball is still met, off-centre.
- Everything else as amendment 2. `benchmark/atari_play.py --goal v3`, run `s3_atari_pong_play_v3`,
  seeds 44000–44009, cap 3,000, shuffled ablation. Reported next to v1 and v2, not in their place.
  Points won and lost are reported separately as well as the score.

## Amendment 4 (2026-12-09; journal section 36) — amendment 3 withdrawn unrun; finer button plans

Amendment-2 result (`s3_atari_pong_play_v2`, verified): JEPA planner −19.8 ± 0.9, shuffled ablation
−19.7 ± 0.8; no game reaches the cap, so no rally repeats and **amendment 3 (loop breaking) is withdrawn
without being run** — its trigger no longer occurs. Diagnostic replay of seed 44004 under goal v2 (not a
registered run): the planner now presses the right direction (up 29% / down 4% with the ball above,
3% / 29% with it below) but noop on 67–81% of decisions, mean paddle-to-ball distance 16.6 px; the paddle
really moves 8–11 px per decision, and every random plan holds a button for 2–4 decisions (16–44 px), so
the bank has no small correction. The same replay shows the imagined ball y is poor: mean error 12.9 px
at step 1 against 4.7 px for "the ball stays where it is", 29.7 against 32.8 at step 8. That is a
model limit and is not addressed here.

- **Bank v4**: random plans hold each button for 1–4 decisions (was 2–4). Goal v2 unchanged. Same
  checkpoint, head, seeds, cap and ablation. `benchmark/atari_play.py --goal v2 --min-hold 1`, run
  `s3_atari_pong_play_v4`.
- Reading rule: if the planner is still not better than its shuffled ablation, planner changes stop and
  the next lever is the model's ball prediction (a stage-1 change, paid, needing the project lead's go-ahead).

## Amendment 5 (2026-12-09; journal section 38) — Breakout: readout, stricter forecast check, first play

Written before any Breakout head is fit or game played. Checkpoint: `s1_atari_breakout_combo_h8_v1`,
checkpoint 24000 (the only one passing the four gates).

- **Readout head**: as amendment 1, with targets ball x, ball y (red ball, rows 93–188 only; above that it
  is hidden among the bricks and counts as not drawn), paddle x, ball drawn. First 48 training episodes.
- **Object gate**: amendment 1's R² thresholds on ball x and paddle x, **plus a forecast check added
  because the R² gate missed Pong's poor ball forecast**: at imagined steps 1, 4 and 8 the head's mean
  absolute error on ball x must be below the error of "the ball stays where it is now". Reported for
  Pong too (`s3_atari_pong_heads_v2`) on the unchanged Pong checkpoint. If it fails, play is still run
  and labelled as played on a model that failed the forecast check.
- **Goal**: sum over 8 imagined steps of (paddle x - ball x)^2 (the Pong goal v2 on the other axis).
  When the head reads no ball on the current real frame, FIRE is pressed (it serves the ball).
- **Planner / play**: bank of 64 as amendment 1 (holds of 2–4), seeds 45000–45009, 4 frames per
  decision, cap 3,000. Rows: JEPA planner, shuffled ablation, screen-reading player with 20% random,
  uniform random. Clip seed 45000. `verify_atari_play.py` replays every game.

## Amendment 6 (2026-12-11; journal section 39) — Pong retrain: 140 px, changed-block loss, 36,000 updates

Written before the run is launched. Requested by the project lead on 2026-12-11: a larger picture so the ball is at
least one pixel, a loss that makes the model care about small moving things, somewhat longer training,
then the same 10-game play test. One paid Modal run (stage `s1-atari-pong-140`,
run `s1_atari_pong_140_moving_h8_v1`).

**Measured before the run (not a result of it).** 810 Pong frames with the ball on screen, random play,
seeds 41000–41002, cv2 INTER_AREA resize; deviation of the brightest ball pixel from the background colour,
where a pure ball pixel deviates by 219 of 255:

| frame size | weakest frame | median frame | pixels deviating by ≥ 64, mean per frame |
|---|---|---|---|
| 84 | 92 | 164 | 2.4 |
| 140 | 192 | 219 | 6.3 |

So at 140 px every frame has at least one pixel that is ≥ 88% ball colour (requirement met). At 84 px the
ball was already present in every frame, as a blended pixel at 42–100% strength, not absent: the ball is
2 × 4 screen pixels, i.e. 1.05 × 1.6 px at 84 and 1.75 × 2.7 px at 140. "The ball is under one pixel at 84"
was therefore an overstatement; whether resolution is the cause of the poor forecast is what this run tests,
bundled with the two other changes.

**Three changes relative to recipe A** (`s1_atari_pong_combo_h8_v1`); everything else identical (seed 48,
skip 4, `--diff`, SIGReg 3, inverse 1, contrast 1, context 3, horizon 8, batch 8, 128 episodes, cap 1000,
20% scripted noise, warm 2000, lr 3e-4, no teacher, same collection seeds):

1. `--frame-size 140`. Patch size stays 14 (140 = 10 × 14): 100 patch tokens + CLS instead of 36 + CLS.
   The position embedding is sized by the image, so the model has (100 − 36) × 192 = 12,288 more
   parameters; nothing else in the architecture changes. Batch stays 8.
2. `--moving 1 --moving-cell 5` (new flag, default 0 = off, so recipe A is unchanged; the head is only built
   when the flag is on). The JEPA loss is on one pooled 192-d vector per frame, so pixels cannot be weighted
   inside it. Instead an added term: a head (192 → 512 → 784) must output, **from each real latent of frames
   1..W−1 and from each of the 8 predicted latents**, the 28 × 28 map of which 5 × 5 px blocks of that frame
   changed since the frame before (any RGB channel differing by more than 16). Loss = class-weighted binary
   cross-entropy, positive weight = unchanged/changed block count in the batch, capped at 100, summed over
   the real and the predicted term, weight 1. In Pong about 15 of 784 blocks change per frame (measured on
   2 episodes), so without the class weight "nothing moved" would be nearly free; with it the few changed
   blocks (ball, paddles) carry half the loss. Targets are differences of recorded frames only: no reward,
   score, lives or position label. A constant or collapsed latent cannot minimise it: every constant output
   stays at the weighted entropy of the changed/unchanged split (tested), and SIGReg is unchanged.
3. `--updates 36000` (1.5 × 24,000), `--ckpt-every 4000`: nine checkpoints.

**Gates and selection: unchanged.** The four v2 gates (shuffled/true ≥ 1.5, gap/true ≥ 0.25, effective
rank ≥ 8, true MSE < persistence) on the same validation seeds; selected = largest shuffled/true among
passing checkpoints; none if none pass. The new loss term is not a gate. `verify_atari_s1.py` recomputes.
If no checkpoint passes, the head, forecast check and play are still run on the last checkpoint (36000) and
labelled as run on a model that failed the gates.

**Then, on the selected checkpoint** (frozen):

- Readout head as amendment 1 (`atari_heads.py`, unchanged code, first 48 training episodes replayed at
  140 px) → `s3_atari_pong_heads_v3`. Object gate and the amendment-5 forecast check: imagined ball-y error
  below "stays put" at steps 1, 4 and 8. The 84 px baseline (`s3_atari_pong_heads_v2`) was 12.0 / 5.0,
  15.4 / 18.9, 18.5 / 34.5 px (forecast / stays put); it failed at step 1.
- Play, run whatever the forecast check says: seeds 44000–44009, cap 3,000, four players (JEPA planner,
  shuffled ablation, screen-reading player with 20% random, uniform random), bank 64.
  **Primary: goal v2, `--min-hold 2`** (the amendment-2 planner) → `s3_atari_pong_play_v5`.
  **Declared secondary: goal v2, `--min-hold 1`** (the amendment-4 planner), JEPA and shuffled rows only
  → `s3_atari_pong_play_v6`. Clip seed 44000, fixed here. `verify_atari_play.py` replays every game.
  Points won/lost, games won and paddle returns are counted by one replay script and reported as such
  (won − lost equals the verified score; the return count has no independent check).

**Reading rules.**
- Three changes are bundled in one run with one seed. Any gain or loss against the 84 px result cannot be
  attributed to the picture size, the new loss or the longer training individually; separating them needs
  further runs.
- "Better at the ball" means the forecast check passes at steps 1, 4 and 8. "Better at play" means the
  primary JEPA row beats both its own shuffled ablation and the earlier amendment-2 row (−19.8 ± 0.9,
  12 points won) by more than the spread across the 10 seeds. Otherwise it is reported as no improvement.
- Checkpoint choice is by the gates only; no play score or forecast number selects anything.

**Cost estimate before launch.** Recipe A took 1,389 s of training on the L40S. 1.5 × the updates and a
measured 2.2 × per-update cost on the laptop CPU (an upper guide: the GPU is partly overhead-bound) give
about 75 minutes, plus collection; under the 2 GPU-hour limit set for this run.
