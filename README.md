# Games without rewards

We trained a 10M world model to predict what happens next, well enough to play games. It was never shown a reward, so the same recipe trains each game from scratch.

![The planner playing Pong, Breakout and Enduro. Left: the game. Right: the next 8 moves as the model imagines them.](media/planner-demo.gif)

Left: the game. Right: the next 8 moves as the model imagines them. The GIF shows Pong, Breakout and Enduro. The [full clip](media/planner-demo.mp4) also has River Raid.

This is an ongoing experiment by [Interact Studio](https://www.interactstudio.space). The numbers are early: one training run per game and 5 to 10 test games each. Two of the four games work so far.

## The idea

Almost every AI that plays video games learns the same way. It plays millions of times, and each time it scores, it is told "good, do more of that". The score is the teacher.

We wanted to know what happens if you take the teacher away.

Think of a friend watching over your shoulder while you play Pong. They can't see the scoreboard and nobody explains the rules. All they do is guess, again and again, what the screen will look like a moment from now. After a hundred or so games they are good at guessing. Then you hand them the controller and say one thing: keep the paddle near the ball. Before each move they picture what would happen for a handful of button presses, and take the one that looks best.

We built that friend and tried it on four Atari games: Pong, Breakout, Enduro and River Raid.

| | |
|---|---|
| Model size | 9.8M parameters |
| Rewards shown | 0 |
| Training, per game | about 40 minutes on one GPU |
| Futures imagined per move | 64 |

## How it works

There are two halves. First the model learns the game by watching. Then it plays by imagining.

### Learning: guess the next moment

We record 128 games, some played with random buttons and some by a very simple script. The model sees only the screens and which button was pressed. Its one job is to predict what comes next.

```mermaid
flowchart LR
    A["Last 3 screens"] --> E1["Encoder<br/>screen to summary"]
    B["Button pressed"] --> P["Predictor<br/>guesses the next summary"]
    E1 --> P
    N["Real next screen"] --> E2["Encoder<br/>the same one"]
    P -- guess --> C["Compare<br/>make them match"]
    E2 -- truth --> C
    S["Score, lives, rules<br/>never connected"]
    style S stroke-dasharray: 5 5
```

The only signal is whether the guess matched what really happened. The dashed box is everything a normal game AI learns from. Here it is plugged into nothing.

The model does not predict pixels. It turns each screen into a short list of numbers, a summary, and predicts the next summary. That is what makes it a JEPA. Pixels are full of detail that doesn't matter. The summary only has to keep what helps predict the future.

It gets two small side exercises that keep it honest: guess which button was pressed between two screens, and guess which parts of the screen changed. Both use only screens and buttons.

### Playing: imagine, pick, press, repeat

Once trained, the model is frozen. To play, it imagines.

```mermaid
flowchart LR
    S["Screen now<br/>from the game"] --> I["Imagine 64 plans<br/>each 8 moves long"]
    I --> R["Readout<br/>where is the ball?"]
    R --> G["Goal picks one<br/>written by us"]
    G --> P["Press 1 button"]
    P -- "the game moves on one step" --> S
```

1. **Imagine.** It tries 64 different button plans in its head, each 8 moves long, and predicts where each one leads.
2. **Read.** A small readout looks into each imagined future and finds the things that matter: the paddle and the ball, the car ahead, the jet.
3. **Pick.** A goal we wrote scores the plans. In Breakout the goal is "keep the paddle under the ball".
4. **Press.** It presses the first button of the best plan, looks at the new screen, and starts over.

### What we give it by hand

Two things. The goal is ours: the model learns how the game moves, and we tell it what to aim for. The readout is fitted after training using positions we pull from the screen by colour. Neither is part of how the world model learns.

## Watch it play

In each clip the left half is the real game. The right half is the model's view of the next 8 moves. The faint lines are all 64 plans for the thing it controls. The bold line is the plan it picked. The squares mark where it expects the thing it is watching to be.

| | |
|---|---|
| [![Pong](media/pong-poster.jpg)](media/pong.mp4) | [![Breakout](media/breakout-poster.jpg)](media/breakout.mp4) |
| **Pong** ([clip](media/pong.mp4)). The green paddle is ours. Watch the squares: that is where it expects the ball. | **Breakout** ([clip](media/breakout.mp4)). The bold red line is the paddle path it chose to meet the ball. |
| [![Enduro](media/enduro-poster.jpg)](media/enduro.mp4) | [![River Raid](media/riverraid-poster.jpg)](media/riverraid.mp4) |
| **Enduro** ([clip](media/enduro.mp4)). It only plans when it reads a car ahead. Otherwise it just accelerates. | **River Raid** ([clip](media/riverraid.mp4)). Recorded with the older, lower-resolution model. |

Recorded live from the planner. These are demonstrations, separate from the scored test games below.

## Results

Every game is compared against three other players on the same starting conditions:

- **Random.** Presses buttons at random. This is the floor.
- **Scrambled model.** Our own planner with its chosen buttons shuffled. If the real model can't beat this, its imagination isn't doing the work.
- **Simple script.** A few lines of hand-written code that read the screen, such as "move the paddle toward the ball". It needs no learning, and someone has to write it for each game.

| Game | What is counted | Games | Random | Scrambled model | Our model | Simple script | Status |
|---|---|---|---|---|---|---|---|
| Pong | Final score margin against the console's built-in opponent, first to 21. Higher is better. | 10 | −20.5 | −18.7 | **−13.9** | −14.7 | working |
| Breakout | Bricks broken with five lives, on starts no player had seen | 10 | 1.3 | 5.5 | **14.9** | 27.2 | working |
| Enduro | Cars passed in the first 2,000 moves | 5 | 0.0 | 22.2 | **30.2** | 67.6 | not there yet |
| River Raid | Points in the first 1,000 moves | 10 | 1,416 | 1,972 | **2,006** | 3,374 | not there yet |

How to read each row:

- **Pong.** Level with the script and well clear of random. It still lost every game: −13.9 means a typical final score of about 7 to 21.
- **Breakout.** About eleven times random and nearly three times its scrambled self. A bit over half the script, which it beat in 3 of the 10 games.
- **Enduro.** Ahead of its scrambled self by 8 cars, but games vary by more than that, so we can't yet say the imagination is what helps. Holding the accelerator and doing nothing else passes 16.0 cars.
- **River Raid.** Above random, but level with its scrambled self (2,006 against 1,972), so the imagination is not yet what earns the points. An older 84 px model scored 1,552; the 140 px retrain raised the score without fixing that.

All numbers are averages. Every test game was replayed in a bare emulator and its score had to match exactly. The Pong and Breakout scripts press a random button one time in five. The Enduro and River Raid scripts do not.

So the scoreboard is two games out of four. In Pong and Breakout, prediction alone is enough to play far better than chance. In the two scrolling games it is not, yet.

Please keep the caveats in mind:

- These are small samples: 5 to 10 test games per game.
- Each game has one training run. Expect the numbers to move.

The per-game records behind the table are in [`results/`](results/). Each run folder holds the settings (`protocol.json`), every game's score and button presses (`results.json`) and the replay check (`verification.json`).

## What we learned

**Sharper eyes fixed the ball.** Our first Pong model looked at small 84-pixel screens. It could see the ball, but when it imagined the future the ball was in the wrong place. For the very next move, its guess was worse than assuming the ball simply stays still. We moved to 140-pixel screens and added the "which parts changed" exercise, and the imagined ball started landing where the real one does. After that, Pong started working.

**The usual scorecard picked the worst model.** During training we save the model every few thousand steps and have to choose one. The standard measures said the earliest Breakout save was the best. It broke 1.3 bricks a game. The last save, which those measures ranked lower, broke 12.3. What did predict good play was a simple check: does the model's imagined ball end up near the real ball? We now choose by that.

**It loses by standing still.** We looked at 100 lives the Breakout model lost. In half of them the paddle wasn't moving at all, and 37 were lost straight after the serve. It does not get beaten by speed. In its imagination the ball drifts toward wherever the paddle already is, so staying put looks like a fine plan.

![Breakout: where lives are lost](media/breakout_lives.png)

Where Breakout lives are lost, for the planner (two sets of 10 games) and the simple script ("screen reader").

**A good goal on a blurry model still fails.** River Raid scored like random, and we couldn't tell whether the goal or the model was to blame. So we swapped the model for the real game, a perfect imagination, and kept our goal. It scored about 4,175 in two games, above the simple script. The goal was fine. The model couldn't see well enough to follow it.

![River Raid: score per player, older 84 px model](media/riverraid_players_v1.png)

River Raid with the older 84 px model and the first goal ("stay in clear water"). This chart is from an earlier run than the table row above, so the planner bars differ from the table. The picture is the same: the planner sits with random and far below the script.

**Ball games and driving games want different plans.** Letting the model change its mind on every move nearly doubled its Breakout score. The same change made Enduro worse. There the steadier plans, held for at least two moves, did better.

![Enduro, 140 px model, first saved checkpoint](media/enduro_140_per_checkpoint.png)

Enduro with the 140 px model against its yardsticks. This chart was drawn when only the first saved checkpoint (4,000 updates) had been played. The table row uses the last one (24,000 updates).

## Why no rewards

Most worlds worth learning don't come with a scoreboard.

- **One recipe for every game.** Nothing about a particular game goes into training, so the same setup trained all four.
- **It works where there is no score.** Films, videos and interactive worlds have pictures and actions, and nothing that says "well done".
- **The goal can change without retraining.** In River Raid we swapped "stay in clear water" for "aim at the enemies" and kept the same model.
- **It learns from any recording.** Random button presses and a simple script were enough. It never needed to watch good play.
- **It is cheap.** About 30 to 45 minutes on one GPU per game, from 128 recorded games.
- **You can watch it think.** Because it plans by imagining, we can draw what it expects next to the game, as in the clips.
- **Mistakes can be traced.** We can tell a model that predicts badly from a goal that asks for the wrong thing.
- **It has a price.** A model trained on the score is practising for the exam. Ours is graded on an exam it has never seen, so it scores lower. And someone still has to write the goal for each game.

## Limits

- It has not won a game of Pong.
- Enduro and River Raid are not clearly better than their scrambled versions.
- Each game has its own model. One model playing several games is something we have not tried.
- The goal and the readout are written by us for each game.
- These are small samples from single training runs. Expect the numbers to move.

Next we are working on the Breakout freeze, the first few steps of the River Raid forecast, and trying goals for Enduro that reward overtaking.

## Repo layout

```
aqmario/             the JEPA model, losses and config (model.py, losses.py, config.py)
benchmark/           the Atari pipeline
  games.py             game adapters; the four Atari games run through ale-py
  atari_players.py     the simple scripts (also used to record training games)
  train_jepa_v2.py     trainer: screens and buttons in, world model out
  modal_train.py       runs the trainer on a rented Modal GPU
  atari_heads.py       fits the readout (Pong, Breakout, Enduro)
  riverraid_heads_v2.py  readout for River Raid
  atari_play.py        planner and scored games for Pong and Breakout
  enduro_play.py, enduro_play_v2.py        the same for Enduro
  riverraid_play.py, riverraid_play_v2.py  the same for River Raid
  atari_live.py        watch the Pong model play live in a browser
  verify_*.py          independent replay checks
  diag_*.py, render_*.py, tally_atari_pong.py   diagnostics, charts, the demo clip
  ATARI_LOCKED_MODELS.json   which saved models are kept, with file hashes
blog_experiments/    older modules the trainer imports (model builders, data windows)
protocols/           the plans written before each run (PROTOCOL_v3 and its amendments)
results/             small records of the runs: settings, scores, replay checks
media/               clips, posters and charts used on this page
tests/               pytest tests for the Atari code
```

A few files hold code for other games from earlier work (MinAtar, Super Mario, a language-model player). They are here unchanged because the Atari scripts import them, and because every run record stores a hash of the source files it used. The Atari commands below do not need Super Mario or a language model installed.

**Model weights are not in this repo.** Checkpoints (`*.pt`) and recordings (`*.npz`) are left out. To get a model, train one with the commands below. The readout and play scripts need those files, so they cannot run from `results/` alone.

The Pong and Breakout models are published at [maxmill/jepa-atari-no-rewards](https://huggingface.co/maxmill/jepa-atari-no-rewards) on Hugging Face, with a small live demo you can run on a laptop. The stage-1 training logs are left out of `results/` for size; their gate and verification records are kept.

## How to run

All commands run from the repo root. They were written for Python 3.11.

### Install

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/kenjyoung/MinAtar tmp/deadline-minatar
```

The last line is needed even though this repo only plays Atari. The trainer imports an older module that imports MinAtar, and the code looks for it in `tmp/deadline-minatar`. MinAtar has its own licence (GPL-3.0) and is not part of this repo. Our runs used MinAtar commit `4241f24`.

No Atari ROM files are in this repo. The code asks `ale-py` for them.

`benchmark/render_planner_demo.py`, which makes the demo clip, also needs `ffmpeg` on your path.

### Run the tests

```bash
python -m pytest --import-mode=importlib
```

One test replays a recorded Breakout game and looks for it under `benchmark/runs/`. Copy the records there first if you want it to pass:

```bash
mkdir -p benchmark/runs && cp -r results/* benchmark/runs/
```

### 1. Train one game

Every script writes to a new folder and refuses to overwrite an old one. Pick your own run names.

Pong, with the settings recorded in `results/s1_atari_pong_140_moving_h8_v1/protocol.json`:

```bash
python benchmark/train_jepa_v2.py --game atari_pong --out benchmark/runs/my_pong \
  --frame-size 140 --skip 4 --diff --horizon 8 \
  --updates 36000 --warm 2000 --ckpt-every 4000 \
  --episodes 128 --cap 1000 --scripted-noise 0.2 \
  --sigreg 3.0 --inverse 1.0 --contrast 1.0 --moving 1.0
```

The other games use the same line with these changes (from their `protocol.json` files):

| Game | Changes |
|---|---|
| Breakout | `--game atari_breakout --updates 24000` |
| Enduro | `--game atari_enduro --updates 24000 --skip 8 --cap 1664 --scripted-clean` |
| River Raid | `--game atari_riverraid` |

The trainer uses a CUDA GPU if it finds one and the CPU otherwise. Our runs were on a GPU. We have not timed a CPU run, and it will be much slower.

The run folder gets `protocol.json`, the recorded games (`train.npz`, `validation.npz`), a checkpoint every 4,000 updates, `gates.json` and `results.json`.

**On Modal.** `benchmark/modal_train.py` runs the same trainer on a rented L40S GPU. **Modal charges for GPU time**, so check their prices before you start. You need a Modal account, `pip install modal`, and the MinAtar clone from the install step (the script uploads it).

```bash
python -m modal run --detach benchmark/modal_train.py::spawn_main --name my_pong \
  --args "--game atari_pong --frame-size 140 --skip 4 --diff --horizon 8 --updates 36000 --warm 2000 --ckpt-every 4000 --episodes 128 --cap 1000 --scripted-noise 0.2 --sigreg 3.0 --inverse 1.0 --contrast 1.0 --moving 1.0"

# when it is done, copy the run from the Modal volume into the repo
python -m modal volume get aqmario-runs s1/my_pong benchmark/runs/my_pong
```

The script sets `--out` itself. It is kept as it was used, so its container image also installs the Super Mario packages from earlier work.

Check a finished training run:

```bash
python benchmark/verify_atari_s1.py benchmark/runs/my_pong
```

### 2. Fit the readout

The readout is a small head fitted on the frozen model. It learns to find the paddle, ball, car or jet, using positions read from the screen by colour.

```bash
# Pong (our run used checkpoint 20000) and Breakout (checkpoint 24000)
python benchmark/atari_heads.py --run benchmark/runs/my_pong \
  --checkpoint checkpoint_20000.pt --out benchmark/runs/my_pong_heads

# Enduro
python benchmark/atari_heads.py --run benchmark/runs/my_enduro \
  --checkpoint checkpoint_24000.pt --out benchmark/runs/my_enduro_heads \
  --targets-version 2 --drawn-weight 1.0

# River Raid (pick a saved checkpoint; the older 84 px run used 12000)
python benchmark/riverraid_heads_v2.py --run benchmark/runs/my_riverraid \
  --checkpoint checkpoint_12000.pt --out benchmark/runs/my_riverraid_heads
```

### 3. Play

```bash
# Pong: full games, first to 21
python benchmark/atari_play.py --heads benchmark/runs/my_pong_heads --out benchmark/runs/my_pong_play \
  --game atari_pong --goal v2 --min-hold 1 --cap 30000 --clip-seed 44000

# Breakout, on the fresh starts used in the table
python benchmark/atari_play.py --heads benchmark/runs/my_breakout_heads --out benchmark/runs/my_breakout_play \
  --game atari_breakout --goal v2 --min-hold 1 --cap 3000 \
  --seeds 45100 45101 45102 45103 45104 45105 45106 45107 45108 45109 --clip-seed 45100

# Enduro
python benchmark/enduro_play.py --heads benchmark/runs/my_enduro_heads --out benchmark/runs/my_enduro_play \
  --players jepa shuffled --seeds 46000 46001 46002 46003 46004 --cap 2000 --clip-seed 46000

# River Raid
python benchmark/riverraid_play_v2.py --heads benchmark/runs/my_riverraid_heads --out benchmark/runs/my_riverraid_play \
  --min-hold 1 --slow --cap 1000 --clip-seed 47000
```

By default `atari_play.py` plays four players: `jepa` (our model), `shuffled` (the scrambled model), `scripted` and `random`. Use `--players` to choose.

Watch the Pong model play live in a browser:

```bash
python benchmark/atari_live.py --heads benchmark/runs/my_pong_heads --goal v2 --min-hold 1
# then open http://127.0.0.1:8765
```

### 4. Verify

Each check replays every recorded game in a bare emulator, with none of the project's game code, and compares the scores. It writes `verification.json` into the run folder.

```bash
python benchmark/verify_atari_play.py benchmark/runs/my_pong_play          # Pong and Breakout
python benchmark/verify_enduro_play.py benchmark/runs/my_enduro_play
python benchmark/verify_riverraid_play.py benchmark/runs/my_riverraid_play
```

The checks also compare the source files against the hashes stored in the run's `protocol.json`.

You can re-check our recorded play runs this way without any weights. The replay only needs the recorded button presses:

```bash
mkdir -p benchmark/runs && cp -r results/* benchmark/runs/
python benchmark/verify_atari_play.py benchmark/runs/s3_atari_breakout_play_v5
```

## References

The work this experiment uses directly.

1. Yann LeCun, [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf), 2022. Where the JEPA idea comes from.
2. Randall Balestriero and Yann LeCun, [LeJEPA](https://arxiv.org/abs/2511.08544), 2025. The rule we use to stop the model's summaries from collapsing into one answer.
3. Benjamin Bai, [LeMario](https://www.benjamin-bai.com/projects/lemario), 2026. A JEPA playing Super Mario, and the project that got us started.
4. Bellemare and colleagues, [The Arcade Learning Environment](https://arxiv.org/abs/1207.4708), 2013. The research emulator the games run in.
5. Interact Studio, [JEPA in Super Mario](https://www.interactstudio.space/jepa-mario). Our first experiment with this model.

We did not find a published world model of this kind playing Atari without rewards. If you know one, tell us through [interactstudio.space](https://www.interactstudio.space).

## Licence

The code is under the MIT licence. See [LICENSE](LICENSE).

## NOTICE

- This is research for study and teaching. It is an ongoing experiment and is not a commercial product.
- The Atari games and their ROMs belong to their owners. No ROM files are included in this repo.
- The games run through the Arcade Learning Environment, a research emulator.
- MinAtar is a separate project with its own licence and is not included.
