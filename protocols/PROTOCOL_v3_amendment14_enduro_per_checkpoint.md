# PROTOCOL_v3 — Amendment 14 (2026-12-11) — Enduro 140 px: forecast and play at every checkpoint (diagnostic)

Requested by the project lead ("check all the checkpoints for the test across a mean of few games, and show me the
results"). Written before any head is fit or game played on any checkpoint of
`s1_atari_enduro_140_moving_h8_v1`. Free, local. Same shape as amendment 13 (Breakout).

- For each of the six checkpoints (4000, 8000, 12000, 16000, 20000, 24000): readout head and forecast check
  exactly as amendment 11 part C (`--targets-version 2 --drawn-weight 1.0`, other head settings at their
  defaults: 48 recorded games, 30 epochs, seed 0, 1,024 windows), run `s3_atari_enduro_heads_ckpt<N>_v1`.
- Then **5 games** per checkpoint on seeds 46000–46004 (the first five of amendment 11's ten), 8 frames per
  decision, games run to the console's own end, safety cap 2,000, bank 64, goal and planner exactly as
  amendment 7 / 11, **planner row only**, run `s3_atari_enduro_play_ckpt<N>_v1`, replay-verified with
  `benchmark/verify_enduro_play.py`.
- Yardsticks are not replayed: they do not depend on the model. They are read from the verified run
  `s3_atari_enduro_play_v2` restricted to the same five seeds (hold fire, screen reader with 20% random,
  screen reader with no random, uniform random; and the old 84 px model's planner and shuffled rows).
- **Diagnostic only.** "No checkpoint selection by play score" stays. The per-checkpoint averages show how
  play and the forecast move with training. Amendment 11 part C (ten seeds, all rows, on the checkpoint the
  registered rule selects, 8000) is still owed and is not replaced by this.
- Five games is a small sample: the old model's planner had a standard deviation of 12 cars over ten games.
  Differences between checkpoints smaller than that are not read as differences.

## Addendum (2026-12-11, 22:10; written before checkpoint 24000 is touched)

the project lead: "show me the checkpoints and how they perform especially the final one". Checkpoint 24000 is therefore
run now, in parallel with the sequential run (which is on 8000), with exactly the commands above and the same run
names (`s3_atari_enduro_heads_ckpt24000_v1`, `s3_atari_enduro_play_ckpt24000_v1`). In addition, for 24000 only, a
**shuffled ablation** row on the same five seeds (`s3_atari_enduro_play_ckpt24000_shuffled_v1`, `--players
shuffled`, verified), because the planner row alone cannot show that the steering comes from the model. Still
diagnostic; no checkpoint is selected by play score.

## Closed (2026-12-12)

the project lead: "do not do checkpoints for 8000-20000 for enduro, the checkpoint 4000 and 24000 is locked in". The run of
checkpoints 8000, 12000, 16000 and 20000 was stopped during the 8000 head fit; nothing from them exists. Tested:
4000 (33.8 ± 10.9) and 24000 (30.2 ± 9.8; shuffled 22.2 ± 11.6), five games each, verified. Both are recorded in
`benchmark/ATARI_LOCKED_MODELS.json` by the project lead's decision (a keep-these-two decision, not a rule outcome: the
registered rule's pick, 8000, was never played, and amendment 11 part C on it is dropped with this).
