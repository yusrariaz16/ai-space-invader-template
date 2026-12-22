# <img src="assets/logo.svg" alt="logo" width="128" height="128" align="middle"> Space Invaders

A Space Invaders game implementation using the `ai-game-framework` (version 1.3.0 or newer).
Template for the student groups: fork this repository and develop your agent on top of it.
Documentation: <https://detiuaveiro.github.io/ai-space-invader-template/>

## Features
- Real-time backend server.
- Web-based viewer with Canvas API.
- Dummy agent (random walker/shooter).
- Manual agent (terminal-based A/D/Space control).
- Reproducible runs with `--seed`.

## Game Rules and Difficulty
- The player moves one cell West or East per action and shoots a laser (0.5 s cooldown).
- A diving alien that touches the player costs a life and resets the score to the last checkpoint.
- A diving alien that reaches the bottom costs 10 points (never below the checkpoint).
- Clearing a wave gives 100 points, sets a checkpoint and starts a harder wave.
- Difficulty grows with the wave and the score:
  - dive speed: 8 up to 14 (+0.5 per wave, +0.01 per point);
  - time between dives: 3 s down to 1 s (-0.2 s per wave, -0.005 s per point);
  - simultaneous divers: 1, plus one every two waves, up to 3;
  - from wave 3 the squad has three rows (15 aliens).

## Setup & Running the Game

### 1. Prerequisites
- Python 3.10+ installed on your host.

### 2. Create and Activate Virtual Environment
Create a virtual environment (`venv`) to isolate dependencies:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install the project and its dependencies (declared in `pyproject.toml`: `ai-game-framework`, `numpy`, `websockets`):
```bash
pip install -e .
```

### 4. Run the Game Server
Start the backend server (which also serves the frontend web viewer):
```bash
python3 -m server.server
```
Options (`python3 -m server.server --help`):

| Option | Default | Meaning |
|---|---|---|
| `--host`, `-H` | `0.0.0.0` | Address to bind |
| `--port`, `-p` | `8765` | Port of the viewer and of the WebSocket (`/ws`) |
| `--seed`, `-s` | none | Seed of the numpy random generator; without it the seed comes from system entropy |
| `--fps`, `-f` | `30` | Simulation frames per second |

With a seed, every reset replays the same alien dive sequence.

### 5. Open the Viewer
Open your web browser and navigate to:
```
http://localhost:8765/
```

### 6. Run the Agents
In a separate terminal (ensure the virtual environment is activated):

- **Dummy Agent**:
  ```bash
  python3 -m agents.dummy_agent [--seed N] [--uri ws://localhost:8765/ws]
  ```

- **Manual Agent (Terminal A/D/Space control)**:
  ```bash
  python3 -m agents.manual_agent
  ```

## Development
The project structure:
- `server/`: Game logic, server implementation, and visualizer assets (inside `server/viewer/`).
- `agents/`: Autonomous and manual agent implementations (ours: `neuro_agent.py` and the baseline `simple_agent.py`).
- `evaluation/`: Our training, evaluation and figure scripts.
- `results/`, `figures/`: Trained network, result tables and plots.
- `issues/`: Scripts that reproduce the issues we report.
- `tests/`: Game unit tests.

## Group Identification
| Number | Name | E-mail |
|---|---|---|
| 141919 | Yusra Riaz | yusrariaz@ua.pt |
| 130416 | OGORU UTSEORITSELAJU VANESSA | folashadeo@ua.pt |

- Group number:
- Course and academic year: Fundamentos de Aprendizagem Automática, 2026/2027
- Date: December 2026
- Topic: Project 2, Topic 2 (Space Invaders agent)
- **The project in one line:** a neural-network agent for Space Invaders, trained by neuroevolution (a genetic algorithm on the network weights) using only the game state it observes, with a small hand-written rule for calmer movement; it clears 15 waves on 30/30 unseen test seeds without losing a life, against a random and a simple scripted baseline.

The README follows the six sections required by the project statement:
1 Identification (above), 2 [Problem](#problem), 3 Approach = [Agent Architecture](#agent-architecture),
4 [Methodology](#methodology), 5 [Evaluation and Conclusion](#evaluation-and-conclusion), 6 [Issues](#issues).

## Problem
**The game.** The board is 11 × 11 cells. The ship sits on the bottom row (y = 0) and moves one column per action. Ten aliens (fifteen from wave 3) sway in formation near the top. Every few seconds one of them, chosen at random, **dives at the ship**. A diver that touches the ship costs a life and drops the score to the last checkpoint. Shooting an alien gives +10, clearing a wave gives +100 and a checkpoint. The game has 3 lives and gets harder with the wave and the score (Figure 2).

**Observations.** Every frame (30 per second) the agent receives the state: `width`, `height`, `player_x`, `lives`, `wave`, `score`, the list of `aliens` (`index`, `x`, `y`, `is_diving`), the `lasers` (`x`, `y`, `speed`) and the `valid_actions`.

**Actions.** One per frame: move WEST, move EAST, shoot (0.5 s cooldown), or nothing.

**Goal.** Train an agent that learns to play Space Invaders using only the game state it observes, and that clearly beats the random agent and a simple scripted agent in score, waves cleared and lives lost, on games it never saw in training.

**Success criterion.** Clear at least **15 waves** without losing a life on every one of the 30 test seeds. We chose this target ourselves: difficulty stops increasing at around wave 4 (Figure 2), so 15 waves means about 12 waves at full difficulty.

**Rule we follow: the agent does not use the game's code.** It knows nothing about the formulas inside `server/logic.py`. Everything it uses comes from the state it receives, and every speed it uses is *measured* by comparing two consecutive states. Its behaviour is learned, except for one small hand-written "calm rule" that stops the ship from trembling ([Decision Making](#3-decision-making)).

**Why this topic.** It is a control problem with delayed consequences (a dive lasts about a second), randomness (which alien dives and when), and a clear, measurable outcome. It lets us apply neural networks and evolutionary optimisation (Class 02) to learn a policy from game results alone.

**How the game behaves** (Figure 2). Difficulty grows quickly but **stops growing**: after about 27 s of play (just before wave 4) the dive speed is at its maximum and a dive starts every second. The limit on simultaneous divers still rises to 3 at wave 5, but this has no effect: only one alien ever dives at a time ([Issue 4](#issue-4-two-aliens-never-dive-at-the-same-time)). So surviving 15 waves means surviving the game at full difficulty for about 120 s.

![Figure 2](figures/fig2_difficulty.png)

*Figure 2. Difficulty measured during one game (seed 1000, played by our agent). This figure is an analysis of the game, made by the evaluation code; the agent never sees these values. Dive speed and dive frequency reach their limits within about 27 s, before wave 4. The right panel is the number of divers the rules allow; in play it never exceeds 1 (Issue 4). So waves 4 to 15 are all played at maximum difficulty.*

## Agent Architecture

```mermaid
flowchart LR
    S[Game state<br/>every frame] --> M[Measure<br/>alien and laser speeds<br/>from the previous state]
    M --> F[Features for each<br/>candidate action:<br/>WEST, EAST, SHOOT, nothing]
    F --> N[Neural network<br/>46 inputs, 16 tanh units,<br/>1 score per action]
    N --> C[Calm rule:<br/>no diver close? then a move<br/>must win by a margin]
    C --> A[Take the valid action<br/>with the highest score]
    GA[Genetic algorithm<br/>offline, training seeds:<br/>plays whole games,<br/>keeps the best networks] -. learns the 769 weights .-> N
```

*Figure 1. The neuro agent (`agents/neuro_agent.py`). Solid arrows: what happens every frame. Dotted: the offline training of the network weights (`evaluation/neuroevolve.py`).*

### 1. Overview
- **Type:** a learning agent. A small neural network scores each possible action; its weights are found by **neuroevolution** (a genetic algorithm, Class 02) from the results of whole games. There is no hand-written rule such as "dodge when…"; the only hand-written rule is the calm rule of [Decision Making](#3-decision-making).
- **Three agents are compared:** `random` (trivial baseline, the template's dummy agent), `simple` (simple scripted baseline written by us, `agents/simple_agent.py`), and `neuro` (our agent).

### 2. Perception
- **Fields used:** `width`, `height`, `player_x`, `player_y`, `aliens` (`index`, `x`, `y`, `is_diving`), `lasers`, `valid_actions`.
- **Measured from two consecutive states:** each alien's velocity (how far it moved since the last frame), and how far a laser climbs per frame.
- **Features**, computed for each candidate action from the column the ship would be in after it (46 numbers):
  - up to 3 most urgent divers (the rules allow 3, but in practice only one is ever present, see [Issue 4](#issue-4-two-aliens-never-dive-at-the-same-time)): present or not, relative position, measured velocity, where it would land if it kept its measured velocity, frames until it reaches the ship's row, and two "closeness × urgency" values;
  - attack: how close a shot fired from that column would pass to an alien (using the measured alien and laser speeds), how many aliens are in reach, the nearest alien and the centre of the formation;
  - the action type (move or shoot), whether the laser is ready, the ship's position relative to the walls, how many lasers are in flight, a bias.
- **No game formula and no game constant** from `server/logic.py` is used. The scale numbers in the features (for example "15 frames" in the urgency value) are our choices for normalising inputs, not values from the game.

### 3. Decision Making
- **Network:** 46 inputs → 16 tanh hidden units → 1 output, shared by all actions. The same network scores the 4 candidate actions; the agent takes the highest-scoring one among the valid actions.
- **Calm rule (hand-written, not learned):** while no diver is close (every "closeness × urgency" value below 0.1), a move is chosen only if it scores at least 0.3 more than the other actions. When a diver is close, the network decides alone. Without this rule the ship trembles, changing direction about 18 times per second, because moving is free in the game and the fitness never punished it. The network was trained **without** the rule. The two values were chosen on practice seeds (`evaluation/calm.py`, see [the comparison](#evaluation-and-conclusion)).
- **Why score actions instead of outputting 4 classes:** each action is described from where the ship would end up, so the network only has to learn "how good is this situation", once, for all actions. This needs fewer weights and generalises across columns.

### 4. Actions
- At most **one action per frame**: the chosen `WEST`, `EAST`, `shoot`, or nothing.
- The agent never sends several moves in one frame, so it does not use [Issue 2](#issue-2-an-agent-can-move-several-cells-in-one-frame).

### 5. Parameters and Training
- **What is learned:** the 769 weights of the network (`results/neuro_weights.npz`).
- **Method** (`evaluation/neuroevolve.py`): a genetic algorithm on the weights, as in *Deep Neuroevolution* (Such et al., 2017).
  - Population 100 networks, starting from random weights.
  - Every generation all networks play the **same 6 training games** (seeds drawn from 0–199) and are ranked by fitness.
  - The best 10 become parents. The next generation is the best network unchanged, plus 99 children = a random parent + Gaussian noise (σ = 0.1) on every weight.
  - 40 generations, random seed 2026. The training takes about 25 minutes on a 10-core laptop.
- **Fitness of one game (higher is better):** waves cleared + the fraction of the current wave destroyed − 1 per life lost, + a speed bonus between 0 and 1 once all 15 waves are cleared. So a network first learns to clear waves, then not to die, then to be faster. A training game is capped at 300 s.
- **Model selection:** after every generation the best network is also played on the **fixed selection seeds 0–19**; the network with the best mean there is saved.
- **Alternative tried:** a natural evolution strategy (`--method es`, Salimans et al., 2017), which moves one weight vector along a rank-weighted average of random perturbations. With an earlier, smaller feature set (without the "closeness × urgency" inputs) it got stuck in a local optimum: stand still in the middle and shoot. With the final features it also learns (Figure 4), but more slowly than the GA.
- **Hyper-parameters** were set once and not tuned: population 100, elite 10, σ = 0.1, 6 training games per generation, 40 generations. (In the first ES trial, σ = 0.05 gave children too similar to each other to make progress, so we used 0.1.) No hyper-parameter was chosen by looking at the test seeds.

![Figure 4](figures/fig4_learning_curve.png)

*Figure 4. Learning curve. Left: GA fitness on each generation's training games. The best network of each generation scores above 15 (on average, 15 waves cleared without losing lives on its 6 games) from generation 3, while the population mean rises more slowly (many children of good parents are still bad: a small change in the weights can break the dodging). Right: the selected network on the fixed selection seeds 0–19, against the two baselines. Random weights score −3 (all lives lost, almost nothing destroyed); from generation 5 its mean on the 20 selection seeds is above 15 (on average, 15 waves without losing lives), and the later gain is mostly speed. The ES alternative (purple) reaches the same level, but needs more generations.*

### 6. Results
Five of the 30 test seeds for `neuro` (the full results are in the [evaluation](#evaluation-and-conclusion)):

| Seed | Waves cleared | Final score | Lives lost | Game time (s) |
|---|---|---|---|---|
| 1000 | 15 | 3440 | 0 | 146.5 |
| 1001 | 15 | 3320 | 0 | 147.2 |
| 1002 | 15 | 3310 | 0 | 156.0 |
| 1003 | 15 | 3380 | 0 | 149.9 |
| 1004 | 15 | 3430 | 0 | 154.7 |

Seed 1000 was also played live through the real server and the browser (`python3 -m server.server --seed 1000` + `python3 -m agents.neuro_agent`): 15 waves, 0 lives lost, score 3440, the same as the fast evaluation.

### 7. Limitations and Future Work
- **Calmness is added, not learned.** The calm rule is written by hand on top of the network, and the ship still trembles briefly when a diver is close (about 6 direction changes per second on average, Figure 5). A small cost per move in the fitness could let evolution learn this by itself.
- **Hand-designed features.** We chose which inputs the network sees (divers, shot alignment, walls). They use only values available in the state, but the choice was made by people who knew how the game works (its code is in the template), so it is prior knowledge given to the agent. A network that learns from the raw state (or pixels) would need less design.
- **The 15-wave target is saturated.** The agent loses no life in the test games, even over 50 waves, so the target no longer separates good networks from better ones; later training only improves speed.
- **Fixed frame rate.** Speeds are measured per frame, and the network was trained at 30 fps (the default). At another `--fps` the measured speeds change scale and the agent would need retraining. At very low fps the game itself misses collisions ([Issue 3](#issue-3-at-low---fps-a-diving-alien-passes-through-the-ship)).

### 8. Run Instructions
```bash
# terminal 1: the game (add --seed N to replay the same game)
python3 -m server.server
# terminal 2: one of the agents
python3 -m agents.neuro_agent     # our agent (loads results/neuro_weights.npz)
python3 -m agents.simple_agent    # simple scripted baseline
python3 -m agents.dummy_agent     # random baseline (template)
```
Then open <http://localhost:8765/>.

To reproduce every number and figure in this README without the browser:
```bash
pip install -r requirements-eval.txt          # matplotlib, for the figures
python3 -m evaluation.neuroevolve              # training (~25 min) -> results/neuro_training.csv, neuro_weights.npz
python3 -m evaluation.neuroevolve --method es --out results/es   # ES alternative, Figure 4 only (~25 min)
python3 -m evaluation.calm                     # calm rule (~6 min) -> results/calm_short.csv, calm_long.csv
python3 -m evaluation.evaluate                 # test    -> results/eval_main.csv, eval_stress.csv, summary.md
python3 -m evaluation.plots                    # figures -> figures/
python3 -m evaluation.headless --agent neuro --seed 7   # one game
```

## Methodology
- **Agents compared:**
  - `random`: picks uniformly among the valid actions and doing nothing. This is the trivial baseline, the same logic as the template's dummy agent.
  - `simple`: three fixed rules with no prediction (dodge a low, close diver; shoot if an alien is straight above; else chase the closest alien). This is the simple baseline.
  - `neuro-raw`: the trained network alone, without the calm rule.
  - `neuro`: our final agent, the same network with the calm rule.
- **Seeds and leakage:** training games used seeds **0–199** (model selection: seeds 0–19). Every agent is tested on the **same 30 test games**, seeds **1000–1029**, which were never used for training, for selection, or to choose any value. (We noticed the trembling while watching a live game with test seed 1000, but the calm rule itself was designed and tuned on practice seeds only.) The same seed gives the same dive sequence, so the agents face the same games.
- **Main run:** a game ends at game over or when 15 waves are cleared (cap of 600 s of game time).
- **Stress run:** `neuro-raw` and `neuro` continue up to 50 waves (cap of 2400 s), to measure the margin beyond the target.
- **Metrics:** waves cleared, final score, lives lost, and the game time to finish. We report the **mean ± standard deviation, with the minimum and maximum**, over the 30 games.
- **How training plays the game:** `evaluation/headless.py` and `evaluation/neuroevolve.py` run the **unmodified** `server/logic.py` without the network and the browser, in the same order as the server (state → action applied → one 1/30 s frame), so thousands of games can be played quickly. This is the environment, not part of the agent: the agent only receives the state dictionary, exactly as through the server, and the training only receives the final game result. We checked that it is faithful: seed 1000 through the real server and headless gave the same score (3440), waves and lives.
- **Check that the agent does not use the game code:** `evaluation/check_no_game_code.py` plays a live game through the real server while the agent's process is *blocked* from importing or opening anything in `server/` (any attempt would crash it). On seed 1001 it cleared 15 waves, lost 0 lives, scored 3320 (the same as the fast evaluation), and made 0 attempts to reach the game code. Run it with `python3 -m server.server --seed 1001` in one terminal and `python3 -m evaluation.check_no_game_code` in another.
- **Reproducibility:** every run is seeded (game seeds, GA seed 2026, plot jitter seed 0), and the trained agent is deterministic. The game code is **unchanged** from the template (`git diff upstream/main -- server/` is empty).
- **Preprocessing:** the features of [Perception](#2-perception), scaled to roughly [−1, 1]. Nothing is fitted on the test seeds.

## Evaluation and Conclusion
**Main run** on test seeds 1000–1029 (30 games per agent): mean ± std (min, max).

| Agent | Reached 15 waves | Waves cleared | Score | Lives lost | Game time (s) |
|---|---|---|---|---|---|
| random | 0/30 | 1.4 ± 0.7 (0, 3) | 216 ± 124 (0, 550) | 3.0 ± 0.0 | 24.5 ± 7.5 |
| simple | 0/30 | 2.8 ± 1.1 (1, 5) | 513 ± 219 (200, 950) | 3.0 ± 0.0 | 32.8 ± 10.4 |
| neuro-raw (no calm rule) | **30/30** | 15.0 ± 0.0 | 3406 ± 48 (3280, 3490) | **0.0 ± 0.0** | 140.9 ± 4.2 (130.8, 147.2) |
| **neuro (final)** | **30/30** | 15.0 ± 0.0 | 3382 ± 44 (3310, 3500) | **0.0 ± 0.0** | 148.2 ± 4.0 (140.7, 157.4) |

**Stress run** (up to 50 waves, same 30 seeds): both versions reached **50 waves in 30/30 games with 0 lives lost** (`neuro-raw` score 11495 ± 76 in 479.0 ± 7.1 s; `neuro` score 11422 ± 90 in 505.2 ± 6.6 s).

![Figure 3](figures/fig3_comparison.png)

*Figure 3. Results per agent over the 30 test seeds (boxes = quartiles, dots = single games). The neuro agent reaches the 15-wave cap in every game with no lives lost. The baselines always lose all 3 lives within 1–5 waves.*

![Figure 6](figures/fig6_closest.png)

*Figure 6. How close each diving alien came to the ship during its dive (30 test seeds; a dive that hit the ship counts as 0). The simple agent lets 13 % of the dives reach the collision distance: each of those costs a life. For the neuro agent none of the 4070 dives reached the collision distance; 138 of them (3.4 %) came within 1 cell, the closest at 0.86, so some escapes are narrow. Counting how the dives ended: 80 % (3253) were shot on the way down and 20 % (817) reached the bottom away from the ship.*

![Figure 5](figures/fig5_trace.png)

*Figure 5. A diagnostic trace at maximum difficulty (seed 1000, 8 s of wave 13). Green: the ship's column; triangles: shots; red: diver paths. The ship stays still or walks calmly while no diver is close, and still trembles for a moment when one is.*

**What works and why.**
- **Shooting divers is the learned defence.** A diver flies towards the ship, so it is the easiest alien to hit, and a destroyed diver can never cause a collision. Figure 6 shows the network learned this: 80 % of the dives are shot on the way down, and no diver touches the ship (the closest came to 0.86 cells; contact is at 0.8). This strategy was not programmed; it emerged from the fitness.
- **Measured velocities are enough.** Two consecutive states give each alien's speed, and the network can extrapolate where a diver and a shot will meet without knowing any formula of the game.
- **Evolution finds it quickly.** From random weights (fitness −3), the selected network reaches a mean above 15 on the 20 selection seeds by generation 5 (Figure 4).

**Where and why the baselines fail.**
- The `simple` agent only reacts when a diver is already low and close, and it shoots only aliens straight above it. At full speed a diver crosses its danger zone in a fraction of a second, so 13 % of the dives reach it (Figure 6), and it dies within 1–5 waves, as the difficulty reaches its maximum (Figure 2).
- The `random` agent has no notion of danger; it survives only as long as its random walk keeps it out of a diver's way (1.4 waves on average).

**How the design choices change the result.**
- **Features:** with an earlier feature set, without the "closeness × urgency" inputs, the ES got stuck at "stand still and shoot" (about 2 waves) in two trials. After adding them, both the GA and the ES learned to clear 15 waves. We did not run the GA on the earlier feature set, so we cannot say how much of the change is due to the features alone.
- **Calm rule:** the same network was played with different rules on practice seeds (40 games of 15 waves; the four most interesting rules also 200 games of 50 waves, because lost lives are rare):

  | Rule | Direction changes per second | Lives lost, 40 short games | Lives lost, 200 long games | Mean time for 15 waves (s) |
  |---|---|---|---|---|
  | none (network alone) | 17.9 | 0 | 1 | 140.2 |
  | margin 0.2, always | 6.5 | 1 | 5 | 149.2 |
  | margin 0.4, always | 1.1 | 13 | not tested | 151.8 |
  | margin 0.8, always | 0.0 | 120 (every game lost) | not tested | none finished |
  | margin 0.2, only when no diver is close | 8.2 | 0 | 6 | 148.3 |
  | **margin 0.3, only when no diver is close (chosen)** | **5.9** | **0** | **2** | **147.8** |

  Most of the trembling is useless, but not all movement is: a ship that hardly moves loses every game. The chosen rule removes two thirds of the direction changes and costs about 8 s per 15 waves. Lives are lost so rarely (1 to 6 in 10,000 waves) that small differences between the rules in the 200 long games may be chance. The table also shows that the agent is not perfect: with or without the rule, it can lose a life.
- **GA against ES:** both reach the target with the final features; the GA needed fewer generations (Figure 4). A likely reason is that the GA keeps the best networks found so far and starts from 100 different random networks, while the ES moves a single network along an estimated, noisy direction. This is one run of each, so the difference is indicative only.

**Limits.**
- Because difficulty stops growing after about wave 4, surviving 15 or 50 waves is the same task repeated; the agent handles the hardest state the game reaches almost always (2 lives lost in 200 practice games of 50 waves, none in the 30 test games).
- The calm rule is hand-written, and the network was trained at one frame rate (see [Limitations](#7-limitations-and-future-work)).

**What we would do next.**
- Add a small cost per move to the fitness so that calm play is learned instead of added by a rule, and compare the agent with a reinforcement-learning agent (Class 13) on the same features.
- Test robustness: a different `--fps`, or a game variant with harder rules, to see where the learned policy breaks.

## Issues
Issues found in the template's game. Each one has a script in `issues/` that reproduces it with fixed seeds; the output below is what we get every time.

### Issue 1: the alien formation jumps sideways whenever the score changes
- **What:** when the score changes (a kill, a penalty, or a death), the whole formation jumps sideways in one frame. In the 30 test games the largest jump was 4.3 cells (random agent); a normal frame moves the aliens less than 0.2 cells.
- **Cause:** `server/logic.py` positions the formation with `sin(freq * difficulty_scale * time_elapsed)`. `difficulty_scale` grows with the score, so each score change rescales the *whole* elapsed time instead of only the future.
- **Effect:** the motion looks like teleporting, and a shot aimed at a predicted position can miss. Our agent saw about 19 jumps of more than 0.3 cells per game. They stop once the dive speed reaches its maximum (after about 27 s for our agent), because `difficulty_scale` then stays constant. Until then, the longer the game has run, the larger a jump can be.
- **Reproduce:** `python3 -m issues.issue1_alien_jump`. It keeps the score at 0, waits, and then adds the 10 points of one kill, to show how the jump depends on the elapsed time:
  ```
  t= 30s  normal frame: 0.002 cells   frame after +10 score: 0.239 cells
  t= 60s  normal frame: 0.084 cells   frame after +10 score: 1.770 cells
  t=120s  normal frame: 0.074 cells   frame after +10 score: 2.320 cells
  ```
- **Possible fix:** integrate the phase each frame (`phase += freq * scale * dt`).

### Issue 2: an agent can move several cells in one frame
- **What:** the rules say one cell per action, but the server applies *every* message it receives, with no limit per frame. Sending 10 moves at once teleports the ship 5 cells, to the wall, in a single frame.
- **Effect:** an agent can dodge any diver instantly. That is an unfair advantage, and our agents do not use it.
- **Reproduce:** start `python3 -m server.server --seed 42`, then run `python3 -m issues.issue2_move_spam`. It prints `player_x 5.0 -> 10.0 in one frame (rule: 1 cell per action)`.
- **Possible fix:** accept at most one action per player per tick.

### Issue 3: at low `--fps`, a diving alien passes through the ship
- **What:** each frame a diver falls `speed / fps` cells. At `--fps 3` it falls 4.7 cells per frame and can jump over the ship between two frames, so no life is lost.
- **Effect:** results depend on the `--fps` option, not only on the agent.
- **Reproduce:** `python3 -m issues.issue3_low_fps`, which prints `fps=30` hit, `fps= 5` hit, `fps= 3` PASSED THROUGH the player.
- **Possible fix:** check collisions along the path between frames (swept collision), or limit the allowed fps.

### Issue 4: two aliens never dive at the same time
- **What:** the README rules allow up to 2 simultaneous divers from wave 3 and up to 3 from wave 5, as one of the ways the difficulty grows. In practice there is never more than one.
- **Cause:** a new dive starts at most once per cooldown (never less than 1 s), but a dive is always over before that: at the tightest point it lasts at most 0.80 s. The previous diver is gone when the next one starts, so the limit in `max_divers()` is never used.
- **Effect:** the game is easier than its rules say, and it stops getting harder at about wave 4 instead of wave 5. This also helps our agent: it has never faced two divers at once.
- **Reproduce:** `python3 -m issues.issue4_never_two_divers`, which prints:
  ```
  180000 frames played, limit up to 3 divers, most divers seen at once: 1
  tightest case: wave 1, score 400: a dive lasts at most 0.80 s, the next one starts after 1.00 s
  ```
- **Possible fix:** let the cooldown fall below the length of a dive in later waves (for example 0.3 s), or start several dives together.

### Issue 5: a waiting agent is never let into the game
- **What:** if a second agent connects while the first is playing, it has to wait. When the first one leaves, the server does not give it the free place: it stays connected, but the game never starts, even after pressing Start.
- **Cause:** `on_player_connect` in `server/server.py` only assigns the player at the moment of connecting, and `on_player_disconnect` does not look for a waiting agent.
- **Effect:** the agent seems frozen, with no message on its side. It has to disconnect and connect again.
- **Reproduce:** start `python3 -m server.server --seed 42`, then run `python3 -m issues.issue5_waiting_agent`, which prints:
  ```
  first agent alone,       game running: True
  first left, second waits, game running: False
  after pressing Start,    game running: False
  second agent reconnects, game running: True
  ```
- **Possible fix:** keep a list of waiting agents and promote the next one when the player leaves, or refuse the second connection with a clear message.
