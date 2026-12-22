"""Choose the calm rule: when should the ship stop trembling?

The trained network changes direction about 18 times per second, because moving
is free in the game and training never punished it. The same network is played
here with different rules, on practice seeds (0-199) only, never the test seeds:
  margin  how much better a move must score before the ship moves
  danger  the margin only applies while every diver's "closeness x urgency"
          is below this value (inf = it always applies)

Step 1 compares the rules on 40 games of 15 waves. Step 2 plays the most
interesting ones for 200 games of 50 waves, because lost lives are rare.

Outputs: results/calm_short.csv, results/calm_long.csv
Run:     python3 -m evaluation.calm      (about 6 minutes)
"""

import csv
from multiprocessing import Pool

import numpy as np

from agents.neuro_agent import NeuroPolicy, load_weights
from evaluation.headless import apply_action
from server.logic import SpaceInvaders

INF = float("inf")
SHORT = [(0.0, INF), (0.1, INF), (0.2, INF), (0.4, INF), (0.8, INF), (0.2, 0.1), (0.3, 0.1), (0.4, 0.1)]
LONG = [(0.0, INF), (0.2, INF), (0.2, 0.1), (0.3, 0.1)]
FPS = 30


def play(job: tuple[float, float, int, int]) -> tuple[int, int, float, float]:
    """One game: waves cleared, lives lost, game seconds, direction changes per second."""
    margin, danger, seed, max_waves = job
    policy = NeuroPolicy(load_weights("results/neuro_weights.npz"), move_margin=margin, calm_danger=danger)
    game = SpaceInvaders(fps=FPS, seed=seed)
    directions = []
    while game.wave <= max_waves and not game.game_over and len(directions) < 2400 * FPS:
        action = policy.act(game.get_state())
        directions.append((action or {}).get("direction"))
        apply_action(game, action)
        game.update(1 / FPS)
    seconds = len(directions) / FPS
    changes = sum(1 for a, b in zip(directions, directions[1:]) if a and b and a != b)
    return game.wave - 1, 3 - game.lives, seconds, changes / seconds


def compare(pool: Pool, rules: list[tuple[float, float]], games: int, max_waves: int, path: str) -> None:
    jobs = [(m, d, s, max_waves) for m, d in rules for s in range(games)]
    out = np.array(pool.map(play, jobs, chunksize=4)).reshape(len(rules), games, 4)
    print(f"\n{games} games, up to {max_waves} waves")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        header = ["margin", "danger", "games", "games_finished", "lives_lost_total", "mean_seconds", "changes_per_second"]
        w.writerow(header)
        print(*header, sep="  ")
        for (m, d), x in zip(rules, out):
            row = [m, d, games, int((x[:, 0] >= max_waves).sum()), int(x[:, 1].sum()),
                   round(x[:, 2].mean(), 1), round(x[:, 3].mean(), 1)]
            w.writerow(row)
            print(*row, sep="  ", flush=True)


def main() -> None:
    with Pool() as pool:
        compare(pool, SHORT, 40, 15, "results/calm_short.csv")
        compare(pool, LONG, 200, 50, "results/calm_long.csv")


if __name__ == "__main__":
    main()
