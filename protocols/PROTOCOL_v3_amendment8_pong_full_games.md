# PROTOCOL_v3 — Amendment 8 (2026-12-11) — Pong: games played to the end

Kept in its own file (amendments 6 and 7 were being written by parallel jobs). Written before any game of
this run is played. Free, local, no Modal, no training.

## Why

In `s3_atari_pong_play_v6` (140 px model, goal v2, 1–4 decision holds) all ten planner games stopped at
the 3,000-decision cap while the model was behind, so the reported −7.4 is the margin when time ran out,
not a final score. The cap was introduced for the 84 px model's looping games. This run removes it as a
practical limit so every row has a real final score.

## What is fixed

- **Model, head, planner: unchanged.** `s1_atari_pong_140_moving_h8_v1` checkpoint 20000 (stage-1
  selection), head `s3_atari_pong_heads_v3`, bank of 64, goal v2, `--min-hold 1`. No tuning.
- **Seeds** 44000–44009, 4 frames per decision.
- **Length:** a game ends when the console ends it (first to 21). Safety cap 30,000 decisions
  (ten times the old cap, about 33 minutes of console time), only so a looping game cannot run forever.
- **Rows:** JEPA planner, shuffled ablation (same plan, its 8 buttons permuted), screen-reading player with
  20% random buttons, uniform random. All four are replayed here under the same rule, because the earlier
  screen-reading row also had six games cut at 3,000.
- **Run:** `benchmark/atari_play.py --heads benchmark/runs/s3_atari_pong_heads_v3 --goal v2 --min-hold 1
  --cap 30000 --clip-seed 44000`, run dir `s3_atari_pong_play_v7`. Then `benchmark/verify_atari_play.py`
  (bare ale-py replay of every game: score, length, ended) and `benchmark/tally_atari_pong.py`.

## How a game that still hits the safety cap is reported

- It is listed by seed as **unfinished**, with its running score, and counts as **not won**.
- The headline table gives games finished, games won, and the mean final margin over finished games only;
  the mean over all ten (unfinished games at their running score) is given beside it and labelled as mixed.
- If any planner game is unfinished, the loop diagnostic (`benchmark/diag_pong_loops.py`) is run on it and
  its verdict (repeating ball path or not) is reported with it.

## What counts as verified

- Verified by bare-emulator replay: each game's final score, length and whether the console ended it. Games
  won follows from those (ended with a positive score).
- Single count, no second implementation: points won and lost per game (they must sum to the verified
  score, which the tally asserts) and paddle returns.

## Reading rule

- The planner "wins games" only if it wins at least one finished game; the number is reported as is.
- Planner better than shuffled if the gap in mean final margin exceeds the larger of the two standard
  deviations across seeds (amendment 1's bar).
- Planner against the screen-reading player is reported as a comparison, with no claim attached beforehand.
- No planner or goal change follows from this run whatever it shows.
