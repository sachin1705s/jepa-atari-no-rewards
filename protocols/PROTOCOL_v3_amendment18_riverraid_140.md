# PROTOCOL_v3 — Amendment 18 (drafted 2026-12-11, approved and launched 2026-12-12) — River Raid: 140 px retrain

**Approved by the project lead on 2026-12-12 ("lets go ahead with the retrain"), after amendment 19's free fixes were
measured on the old model: none helps by its fixed rule (best: aiming goal with brake 1552 ± 286 against
shuffled 1449 ± 107), and the same goal with the real emulator as a perfect model scored 3970 in its first
game (one game, unverified at approval time). Text below is as drafted before those results, except the test
section updated by amendment 19 before any result. Recordings: unchanged from the base run (the option in
"Recordings" below is NOT taken, so the only changes are frame size, changed-block loss and updates).**
One paid Modal run. Stage prepared: `stages/s1-atari-riverraid-140` (forked with `aq fork` from
`stages/s1-atari-riverraid-base`; method file unchanged; `recipe.yaml`, `data/collection.json` and
`instructions.md` edited). Run name `s1_atari_riverraid_140_moving_h8_v1`.

## What this is based on (all verified unless marked)

- Amendment 9 (`s3_atari_riverraid_play_v1`): on the 84 px model the planner scores 1237 ± 79, its shuffled
  ablation 1298 ± 61, hold fire 1130, random 1416 ± 382, screen reader with 20% random 2828 ± 307. Lane
  centre read at R² 0.53 from real latents; the forecast check fails at every step.
- Amendment 17 (`diag_riverraid_v1`): screen reader with no random 3374 ± 706. Every lost life is a crash
  (bank or object), none is fuel. The planner is no closer to the lane centre than a jet that never steers
  (6.7 px against 5.4 px) and 16 of its 40 lost lives are bank crashes, against 0 of 40 for hold fire.
- Object sizes: an enemy is about 10 console rows tall = 4 rows at 84 px and 6.7 at 140 px; the jet's
  missile is 1 px wide = 0.5 px at 84 px and 0.9 px at 140 px; the narrowest lanes (5th percentile) are
  16 px = 8 px at 84 px and 14 px at 140 px.
- Changed 5 × 5 blocks per decision at 140 px: River Raid 9%, Enduro 10%, Pong 1.9%, Breakout 0.9%.
  Scrolling does not flood the changed-block map (the banks are flat colour, so only their edges and the
  objects change), but the share is five to ten times Pong's, so the loss is less focused on the things
  that matter than it was there.
- Pong 140 px: forecast fixed, selected 20,000 of 36,000 updates. Breakout 140 px: the forecast was still
  improving at 24,000 (16.9 → 7.0 px) and the largest-ratio rule picked the worst checkpoint for play.
- River Raid is the same river in every game; the seed only changes the number of idle frames at the
  start and the random buttons. Ten no-random games are four distinct games.

## Settings (recipe A, changes only)

| Setting | `s1_atari_riverraid_combo_h8_v1` | this run |
|---|---|---|
| Frame size | 84 | 140 (patch 14, 100 patches) |
| Changed-block map loss (amendment 6) | off | `--moving 1 --moving-cell 5` |
| Updates | 24,000 | 36,000, checkpoint every 4,000 |
| Recordings | halves: random / screen reader with 20% random, cap 1,000 | **unchanged** |
| Frames per decision | 4 | 4 |

Everything else as the base run: `--diff --sigreg 3 --inverse 1 --contrast 1 --horizon 8 --context 3
--batch 8 --warm 2000 --episodes 128 --seed 48 --lr 3e-4`; train seeds 71000–71127, validation
73000–73015. Labels: frames and input actions only.

Why the recordings are not changed: a no-random third (as Enduro used) would add about four distinct
games here, and the recording player's fuel reading is broken (amendment 17 exploration, not a verified
run: it reads the score digits, not the needle), which does not matter at cap 1,000 (no fuel deaths) but
would in longer games. Keeping the same recordings also means the only differences from the base run are
frame size, the changed-block loss and the number of updates. These three are bundled: a gain cannot be
attributed to one of them.

## Selection (fixed before launch)

Gates unchanged (v2 thresholds). **Checkpoint of record: among gate-passing checkpoints, the one with the
lowest lane-centre forecast error averaged over imagined steps 1, 4 and 8 on the validation recordings**
(amendment 5's forecast check with amendment 9's targets; frames only; one head fit per checkpoint, free,
local). The trainer's own "largest shuffled/true" pick is recorded next to it and not used. No play score
is used to choose.

## Budget

- Recordings in memory at 140 px: 96,876 + 128 train frames × 58.8 kB = 5.7 GB, validation about 0.8 GB,
  in the 64 GB container (Enduro's run held 12.5 GB).
- Time, from earlier runs on one L40S: Breakout 140 px 24,000 updates 2,725 s in total; Enduro 140 px
  24,000 updates 2,582 s; Pong 140 px 36,000 updates about 44 GPU-minutes. Estimate for this run:
  60–75 minutes. Stopped and reported if it passes 2.5 GPU-hours.
- One launch. One relaunch only if the first dies from an infrastructure or code crash before a checkpoint.
- Local CPU smoke test of these flags done (20 updates, 4 games, cap 80, output in the session scratchpad):
  collection, the changed-block loss, checkpoints and gates all ran.

## Test that follows (free, local) — updated by amendment 19

the project lead decided on 2026-12-11 that the free fixes are measured on the old model first (amendment 19), so
that the retrain can be judged like for like. The test of the new model therefore repeats amendment 19's
rows exactly, on the same seeds (47000–47009, cap 1,000, bank 64), all replay-verified:

- `verify_atari_s1.py`; a "not verified" from the 0.2% tolerance is reported as such.
- Readout targets v2 (`riverraid_heads_v2.py`, 14 outputs) and its forecast check on every gate-passing
  checkpoint; amendment 9's head (version 1) on the selected checkpoint as well, for the old comparison.
- Play, planner and shuffled ablation each: old goal (`riverraid_play.py`, as amendment 9) and goal v2 in
  configurations a (holds 2–4), b (`--min-hold 1`), c (`--min-hold 1 --slow`) of `riverraid_play_v2.py`,
  then `diag_riverraid_rows.py` on each. Compared row by row with the old model's verified rows from
  amendment 19, and with the yardsticks (hold fire 1130, random 1416, screen reader with 20% random 2828,
  with none 3374; the fixed-gauge player's rows from `s3_atari_riverraid_players_v2`).
- Selection is still the lane-centre forecast rule above (version-1 target), fixed before launch; the v2
  forecast numbers are reported next to it and do not choose.

## Recordings — to be decided with amendment 19's player grid in hand

The draft keeps the base run's recordings (random / version-1 screen reader with 20% random, cap 1,000).
Amendment 19 measures a fixed-gauge player (`riverraid_player_v2.py`) at 0%, 5% and 20% random buttons and
at caps 1,000 and 3,000, and counts distinct games per tier. If its rows show longer or more varied games
than version 1, the recommended recordings are thirds: random / fixed player with 20% random / fixed
player with 5% random (a no-random third adds only about four distinct games). That needs a small,
flag-guarded trainer change, NOT made yet because `train_jepa_v2.py` is hashed by runs in flight:
`collect_atari` gets a `--scripted-version 2` switch that picks `riverraid_scripted_v2` for River Raid
and a `--scripted-low-noise 0.05` switch for the third tier, with a test and the local smoke test. It
changes two things at once against the base run (player and tiers), so it is offered as an option, not
bundled silently: with it, a gain cannot be separated from the frame-size and loss changes either.

## Reading rules

- Forecast "fixed" only if the imagined lane-centre error is below stays-put at steps 1, 4 and 8.
- Play "helps", per configuration, by amendment 19's rule: the planner beats its own shuffled ablation and
  hold fire by more than the larger of the two standard deviations. The retrain "helps" a configuration if
  the new model's planner beats the old model's planner in that configuration by more than the larger of
  their standard deviations.
- Second reading, declared now: decisions survived and lives lost to the bank, planner against shuffled.
  The amendment-9 goal is "stay in clear water" and does not aim at anything, while the score comes from
  shooting (amendment 17: the screen reader's lead is helicopters, shot depots and bridges). A model that
  forecasts well could therefore survive longer and still score like hold fire. If that happens it is
  reported as "survives, does not score", and the next step is a goal change (its own amendment), not
  another retrain.
- No planner or goal tuning inside this amendment.
