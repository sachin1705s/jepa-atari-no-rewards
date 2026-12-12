# PROTOCOL_v3 — Amendment 19 (2026-12-11) — River Raid: the free fixes, measured on the old model before any retrain

Own file. the project lead, 2026-12-11: "Before retraining, we fix these issues and then retrain, so we have an idea if
these things help or not." So the 140 px retrain (amendment 18, draft) is NOT launched. Everything here is
free and local, on the old 84 px model `s1_atari_riverraid_combo_h8_v1` checkpoint 12000, 4 frames per
decision. Written before any v2 head is fit and before any game is played on the result seeds.

## What was looked at before writing this (exploration seeds 67000–67003, not results)

- Detector frames: one no-random screen-reader game (seed 67000) and one random game (67001), 24 annotated
  screens. Found and fixed while looking: the house windows on the banks are the fuel depot's white
  (214,214,214), so a colour rule calls every house a depot; "inside the river" (water somewhere to the left
  and to the right in the same row) separates them. Explosion debris is a few scattered pixels (8 in the
  lowest rows against 23–63 for a real object) and is skipped. The road's centre stripe is jet-yellow, so on
  the starting bridge the jet is not read as "drawn whole" for the first few decisions.
- Brake (seed 67002): the screen scrolls 4 rows per decision under `fire`, 2 under `downfire`, 6–8 under
  `upfire` (8 during the opening run-in). Braking halves the scroll.
- Fuel gauge (seed 67003, 900 decisions): the needle is colour (252,252,84) in rows 179–188, x from 70.5
  to 99.5; the version-1 player's "level" (jet-yellow in rows 163–175, the score digits) stayed between
  0.69 and 0.99 and correlated 0.29 with the needle.
- A perfect-model check of goal v2 (plans rolled out in the real emulator, seed 67000) was cut short by the
  laptop sleeping: only 40 decisions ran (110 points, 28% of decisions steering). That is too little to
  say the goal's sign is right, so the same check is made a declared row below instead.

## Code layout (why new files instead of version flags)

Other games' runs were in flight while this was written and every protocol hashes the shared files
(`atari_heads.py`, `atari_players.py`, `riverraid_play.py`, `train_jepa_v2.py`). Editing them would mark
those runs' sources as changed. So version 2 lives in new files and version 1 is untouched byte for byte:

| | version 1 (amendment 9, unchanged) | version 2 (this amendment) |
|---|---|---|
| Readout targets + head fit | `atari_heads.py` `riverraid_targets` | `riverraid_heads_v2.py` `riverraid_targets_v2` |
| Goal + planner + play | `riverraid_play.py` | `riverraid_play_v2.py` (`--min-hold`, `--slow`) |
| Screen-reading player | `atari_players.py` `riverraid_scripted` | `riverraid_player_v2.py` |
| Lives / kills diagnostic | `diag_riverraid.py` | `diag_riverraid_rows.py` (wraps its `trace`, `summarise`) |

Tests `tests/test_riverraid_fixes.py`. Verifiers reused unchanged: `verify_riverraid_play.py` (bare replay
of every game) and `verify_diag_riverraid.py` (independent recount of lives and scoring events).

## Fix 1 — readout targets v2 (14 outputs, console pixels only)

Jet: drawn when 30–60 jet-yellow pixels lie in rows 140–162. Play field classes: water (water colour,
jet-yellow); shootable (neither water nor bank green, with water to its left and to its right in its row);
solid (everything else: bank, houses, road, an unshot bridge).

| output | meaning |
|---|---|
| jet x; jet drawn | as above |
| left / right water edge, own rows | edges of the run of 8+ solid-free columns that holds the jet's column (else the nearest run), over the jet's own rows |
| left / right edge, near | the same over the 16 rows above the jet |
| left / right edge, far | the same over rows 17–32 above the jet |
| water found (own, near, far) | 0 when the band has no such run (a bridge) |
| object x, object bottom row; object drawn | nearest shootable thing above the jet: lowest cluster of shootable rows (gaps ≤ 3) with at least 16 pixels in its lowest 11 rows; x = their mean |

Head: same MLP as amendment 1 with 14 outputs; squared error on each regression output where its flag is
1, plus binary cross-entropy on the five flags at weight 1.0; 48 recorded games, 30 epochs, seed 0. Run
`s3_atari_riverraid_heads_v2`. Reported: R² (regressions) and accuracy (flags) on real validation latents
and on imagined latents at steps 1–8; amendment 5's forecast check per target (imagined error against
"stays where it is now", steps 1, 4, 8). Nothing gates play. If the model cannot read the object (R² near
zero), the aiming goal is still run and is expected to fail on this model; that is a result.

## Fix 2 — goal v2 (frames only, no score)

Per imagined step, in pixels, from the head's outputs on the imagined latent:

    if no jet is read:   3200                                   (a crash is never cheaper than flying)
    else:                min( aim + 4 × bank , 3200 )
        aim  = min(|jet x − object x|, 40)²    if an object is read, else 0
        bank = Σ over the bands where water is read of
               max(0, 12 − (jet x − left edge))² + max(0, 12 − (right edge − jet x))²

summed over the 8 steps. Fire is held in every plan. No jet read on the current real frame → `fire`. Ties
go to the first plan, "hold fire". The constants (margin 12 px, bank weight 4, aim cap 40 px, crash 3200)
are fixed here by reasoning (the jet is 7 px wide; a 2 px clearance in one band then costs about as much
as being 20 px off target) and are not tuned on any game.

## Fix 3 — planner settings, three configurations

Bank 64 plans × 8 decisions, one constant plan per button first, the rest random holds.

| config | run | buttons in the bank | hold length |
|---|---|---|---|
| a | `s3_atari_riverraid_play_v2a` | fire, rightfire, leftfire | 2–4 (as amendment 9) |
| b | `s3_atari_riverraid_play_v2b` | the same | 1–4 (`--min-hold 1`) |
| c | `s3_atari_riverraid_play_v2c` | + downfire, downrightfire, downleftfire (`--slow`) | 1–4 |

Each: planner and its shuffled ablation, seeds 47000–47009, cap 1,000, replay-verified, then
`diag_riverraid_rows.py` → `diag_riverraid_play_v2{a,b,c}_v1` (enemies and depots shot per game, lives
lost to bank / object), verified. The old goal's rows are not replayed (`s3_atari_riverraid_play_v1`:
planner 1237 ± 79, shuffled 1298 ± 61). Yardsticks from verified runs: hold fire 1130, random 1416 ± 382,
screen reader with 20% random 2828 ± 307, with none 3374 ± 706.

**Perfect-model row (diagnostic, not a player):** goal v2 with configuration a's bank, each plan rolled out
in the real emulator (`snapshot`/`restore`) and scored on the pixel targets of the real future screens.
It says whether the goal would score if imagination were perfect, which separates "the goal is wrong" from
"the model is wrong". It costs about 0.85 CPU-seconds per decision, so seeds 47000 and 47001 only:
`s3_atari_riverraid_play_v2_oracle`, verified. Run last.

## Fix 4 — screen-reading player with a real fuel gauge

`riverraid_scripted_v2`: version 1 with one line changed (fuel level from the needle). `v2r`: also counts
a depot only inside the river. Grid, seeds 47000–47009, replay-verified, run
`s3_atari_riverraid_players_v2`: versions v1, v2, v2r × random-button share 0%, 5%, 20% × cap 1,000 and
3,000. Random buttons are drawn as in `riverraid_play.py`'s `scripted` row, so `v1_noise20_cap1000` must
reproduce 2828 (a self-check). Reported per cell: mean ± std, and the number of distinct games among the
ten (the river is the same every game).

## Reading rules (fixed now)

- A configuration **helps** if its planner beats its own shuffled ablation **and** hold fire (1130) by more
  than the larger of the planner's and the shuffled row's standard deviations. Otherwise it **matches
  random**.
- Whether aiming raised kills and whether the bank term removed bank crashes is read from the diagnostic
  rows next to the old goal's (planner: 16.6 shot per game, 24 object / 16 bank lives lost).
- Clip (seed 47000): the configuration that helps with the largest planner − shuffled gap; if none helps,
  configuration a.
- These rows are the old-model baseline for the retrain: amendment 18's test repeats exactly these
  configurations and seeds on the new model.
- No constant, margin or bank setting is changed after seeing a result. Anything further is a new amendment.
