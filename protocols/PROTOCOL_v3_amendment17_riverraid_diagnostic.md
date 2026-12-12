# PROTOCOL_v3 — Amendment 17 (2026-12-11) — River Raid: fair yardstick and why the planner is at random level (diagnostic)

Requested by the project lead ("show me the base model vs the self seeing agent results for that on average and how
can we make it better in retraining and non-retraining methods"). Written before the script below exists
and before any new River Raid game is played. Free, local, no Modal, no model is fit or changed.

Looked at before writing (existing verified files only): `s3_atari_riverraid_play_v1` (planner 1237,
shuffled 1298, hold fire 1130, screen reader with 20% random 2828, random 1416; every game ends by itself
before the 1,000 cap except one random game), its action shares (planner: fire 61%, right+fire 20%,
left+fire 19%), `s3_atari_riverraid_heads_v1`, and the recording set's scores (random games 1465, recording
player with 20% random 2622).

## Part A — the fair yardstick

The screen-reading player with **no random buttons** (`scripted_clean`), seeds 47000–47009, 4 frames per
decision, at cap 1,000 (comparable with amendment 9) and at cap 3,000 (to see whether the cap cuts it).
In Enduro the no-random row was 2.6x the 20%-random row; the 20% random buttons here include releasing
fire and slowing down.

## Part B — how games end and what each player does (report only)

Every game of `s3_atari_riverraid_play_v1` and every part-A game is replayed in a bare ale-py emulator
(same replay as `verify_atari_play.py`). Per decision, from screen pixels only: jet x, fuel gauge level
(the yellow needle, as the recording player reads it), clear-lane centre and width (amendment 9's target).
From the emulator, **for bookkeeping only** (nothing here enters a model, a head or a planner): the lives
counter and the reward of each scoring event.

- Per lost life: decision index, fuel level and jet position at the last frame the jet was drawn, and a
  cause read from that frame: `fuel` if the gauge is at or below 2%; else `bank` if bank-green lies within
  4 px beside or 12 px ahead of the jet; else `object` if any other non-water thing does (ship,
  helicopter, jet, bridge, depot); else `unknown`. This is a pixel heuristic and is labelled as one.
- Per game: score, decisions, lives lost by cause, scoring events by value (30 ship, 60 helicopter, 80
  fuel depot, 100 jet, 500 bridge are the cartridge's values; any other value is listed as it is),
  share of decisions steering, share firing, mean distance of the jet from the lane centre, lowest and
  mean fuel.

## Part C — two pixel counts (report only)

- Object sizes on the console screen (jet, its missile, nearest enemy, fuel depot, narrowest clear lane)
  and what they become at 84 px and at 140 px (the screen is 160 × 210; area resize).
- Share of 5 × 5 blocks that change per decision (the changed-block loss's target, threshold 16, as
  `moving_targets` in the trainer) for River Raid at 140 px, against Pong, Breakout and Enduro from their
  140 px recordings. River Raid scrolls, so most of the frame may change every decision; if so the loss
  that fixed Pong's ball would be spent on scrolling scenery.

## Run and rules

Script `benchmark/diag_riverraid.py` → `benchmark/runs/diag_riverraid_v1/` (refuses to overwrite) with
`protocol.json` (source hashes), `results.json`, independent `benchmark/verify_diag_riverraid.py` →
`verification.json` (bare replay of the part-A games for score and length; independent recount of lives
lost and scoring events for every game), tests `tests/test_diag_riverraid.py`, chart
`benchmark/runs/riverraid_players_v1.png` (system `python3`).

Diagnostic only. No planner, goal, readout or model is tuned under this amendment. The amendment-9 result
(planner at random level on the 84 px model) stands. What follows from it (non-retraining proposals, and
the retrain as draft amendment 18) needs its own go-ahead.
