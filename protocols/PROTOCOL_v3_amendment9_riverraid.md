# PROTOCOL_v3 — Amendment 9 (2026-12-11) — River Raid: readout, forecast check, first play

Own file (amendments 6 and 8 are written by parallel jobs; 7 is Enduro). Written before any River Raid head
is fit or any River Raid game is played by the model. Free, local, no Modal.

Checkpoint: `benchmark/runs/s1_atari_riverraid_combo_h8_v1`, checkpoint 12000 (the stage-1 selection). 84 px,
4 frames per decision, unchanged. This is the old recipe A, not the 140 px recipe that fixed Pong's ball.

## What was looked at before writing this (exploration, not results)

Four recorded validation games (seeds 73000–73003) were replayed with a draft "clear water ahead" reader:
the jet is drawn on about 90% of decisions (the rest are explosions and respawns), a clear lane was found
whenever the jet was drawn, the jet moves about 0.8 px per decision and the lane centre about 4–5 px. The
draft treated the jet's own yellow missile as an obstacle, which made the lane jump to one side of it; the
target below counts jet-yellow as clear.

## Readout head

Same head and fitting as amendment 1, run by `benchmark/atari_heads.py`. Targets from pixel colours only:

| output | River Raid meaning | stored under the key |
|---|---|---|
| 0 | x of the centre of the clear lane ahead | `ball_x` |
| 1 | width of that lane | `ball_y` |
| 2 | x of the jet | `paddle` |
| 3 | a clear lane is found (logit) | `ball_drawn` |

Clear lane: in the 30 screen rows directly above the jet, the columns that are clear in every row (water,
fuel depot colours, jet-yellow), grouped into runs of at least 8 columns; the run containing the jet's
column, else the nearest one. No lane when the jet is not drawn or no run exists (a bridge spans the river).
The result keys keep the Pong names because the script is shared.

## Checks (reported; none gates play)

Amendment 1's R² thresholds on lane centre x and jet x; amendment 5's forecast check on lane centre x at
imagined steps 1, 4, 8 against "the lane stays where it is now". Play is run whatever they say.

## Goal (frames only, no score)

Stay in the middle of clear water:

    cost(plan) = sum over the 8 imagined steps of
                 (jet x − lane centre x)^2        if a lane is read at that step
                 (40 px)^2                        if not

- The fixed charge for "no lane read" is there because a crashed jet also reads as "no lane"; without it
  a plan could look free by imagining a crash (the Pong goal v1 loophole). 40 px is about the largest
  off-centre distance seen in the exploration.
- If no lane is read on the current real frame (bridge ahead, or the jet is exploding), press `fire`.
- Ties go to the first plan, "hold fire".
- Not in the goal: fuel, enemies as targets, speed. The jet fires on every decision, so anything in its
  column gets shot; fuel depots too, which is a known cost of this simple goal.

## Planner and play

- Bank of 64 plans × 8 decisions over `fire`, `rightfire`, `leftfire`; first three plans constant, the
  rest hold each button 2–4 decisions. Press the first button of the cheapest plan.
- Seeds 47000–47009, 4 frames per decision, cap 1,000 decisions. Score is the emulator's reward sum, for
  reporting only.
- Rows: JEPA planner; shuffled ablation; hold fire (never steer); screen-reading player with 20% random;
  uniform random. Clip seed 47000. Every game replayed in a bare ale-py emulator
  (`benchmark/verify_riverraid_play.py`).
- Code: `benchmark/riverraid_play.py`; run dirs `s3_atari_riverraid_heads_v1`, `s3_atari_riverraid_play_v1`.

## Reading rule

- Planner above both hold fire and shuffled by more than the two standard deviations combined: steering by
  imagination helps.
- Otherwise: recorded as is, no planner tuning; the next step for this game would be the 140 px recipe
  (paid, needs the project lead's go-ahead).
- If hold fire is level with the screen-reading player, the benchmark does not reward steering at this
  cap (as happened in Enduro) and that is stated instead of a model verdict.
