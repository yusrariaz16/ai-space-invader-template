"""Train the neuro agent's network with an evolution strategy (neuroevolution).

Method (default, --method ga): a genetic algorithm on the network weights, in
the style of Such et al. (2017), "Deep Neuroevolution":
  * the population starts as `population` random networks;
  * every generation, all networks play the same training seeds and are ranked
    by fitness;
  * the best `elite` networks become parents; the next generation is the best
    network unchanged plus children = a random parent + Gaussian noise
    (sigma) on every weight.
An alternative, --method es, is a natural evolution strategy (Salimans et al.
2017, mirrored sampling, rank fitness, Adam step). It is kept for comparison
(results/es/, Figure 4): with the final features it also learns, but needs
more generations than the GA. The GA network is the one evaluated.
The only feedback is the result of whole games; no gradient, no game formula.

Fitness of one game (higher is better):
    waves cleared + fraction of the current wave destroyed
    - 1 per life lost
    + a speed bonus in [0, 1) once all MAX_WAVES waves are cleared

Seeds: training games use seeds 0-199 (a new sample of SEEDS_PER_GEN every
generation, the same for all candidates of that generation). The learning
curve and model selection use the fixed seeds 0-19. Test seeds (evaluate.py)
start at 1000, so they are never seen in training.

Outputs: results/neuro_training.csv (one row per generation)
         results/neuro_weights.npz (best network on the selection seeds)

Run:  python3 -m evaluation.neuroevolve      (defaults reproduce the results)
"""

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from agents.neuro_agent import NeuroPolicy, init_weights, n_weights
from evaluation.headless import apply_action
from server.logic import SpaceInvaders

RESULTS = Path("results")
TRAIN_POOL = list(range(200))
SELECT_SEEDS = list(range(20))
MAX_WAVES = 15
TIME_CAP = 300.0  # game seconds per training game
FPS = 30


def play(weights: np.ndarray, seed: int, max_waves: int = MAX_WAVES, max_seconds: float = TIME_CAP) -> dict:
    """One game, same frame order as evaluation.headless.run_episode, plus wave progress."""
    policy = NeuroPolicy(weights, move_margin=0.0)  # train the network alone, without the calm rule
    game = SpaceInvaders(fps=FPS, seed=seed)
    dt = 1.0 / FPS
    frames, max_frames = 0, int(max_seconds * FPS)
    apply_action(game, policy.act(game.get_state()))
    while frames < max_frames:
        game.update(dt)
        frames += 1
        if game.game_over or game.wave - 1 >= max_waves:
            break
        apply_action(game, policy.act(game.get_state()))
    waves = game.wave - 1
    alive = sum(a.active for a in game.aliens)
    progress = waves + (0.0 if waves >= max_waves else 1.0 - alive / len(game.aliens))
    return {"waves": waves, "progress": progress, "lives_lost": 3 - game.lives, "seconds": frames * dt}


def fitness(r: dict, max_waves: int = MAX_WAVES, max_seconds: float = TIME_CAP) -> float:
    bonus = (1.0 - r["seconds"] / max_seconds) if r["waves"] >= max_waves else 0.0
    return r["progress"] - 1.0 * r["lives_lost"] + bonus


def _job(args: tuple[np.ndarray, int]) -> float:
    weights, seed = args
    return fitness(play(weights, seed))


def evaluate(pool: Pool, candidates: list[np.ndarray], seeds: list[int]) -> np.ndarray:
    jobs = [(w, s) for w in candidates for s in seeds]
    return np.array(pool.map(_job, jobs, chunksize=4)).reshape(len(candidates), len(seeds)).mean(axis=1)


def centered_ranks(x: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(x))
    ranks[np.argsort(x)] = np.arange(len(x))
    return ranks / (len(x) - 1) - 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=["ga", "es"], default="ga")
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--population", type=int, default=100, help="es: even, mirrored pairs")
    parser.add_argument("--elite", type=int, default=10, help="ga: parents kept each generation")
    parser.add_argument("--seeds-per-gen", type=int, default=6)
    parser.add_argument("--sigma", type=float, default=0.1, help="mutation step (es: search step)")
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--weight-decay", type=float, default=0.005)
    parser.add_argument("--select-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out", type=str, default="results")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(args.seed)
    theta = init_weights(rng)  # es: the search point; ga: the current champion
    population = [theta] + [init_weights(rng) for _ in range(args.population - 1)]
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    beta1, beta2 = 0.9, 0.999
    half = args.population // 2
    best_select, best_theta = -np.inf, theta.copy()
    rows = []

    with Pool(args.workers) as pool:
        for gen in range(args.generations + 1):
            t0 = time.perf_counter()
            select = None
            if gen % args.select_every == 0 or gen == args.generations:
                select = float(evaluate(pool, [theta], SELECT_SEEDS)[0])
                if select > best_select:
                    best_select, best_theta = select, theta.copy()
            if gen == args.generations:
                rows.append({"generation": gen, "pop_mean": "", "pop_max": "", "select_fitness": select})
                break

            seeds = [int(s) for s in rng.choice(TRAIN_POOL, args.seeds_per_gen, replace=False)]
            if args.method == "es":
                eps = rng.standard_normal((half, n_weights()))
                candidates = [theta + args.sigma * e for e in eps] + [theta - args.sigma * e for e in eps]
                f = evaluate(pool, candidates, seeds)
                r = centered_ranks(f)
                grad = (r[:half] - r[half:]) @ eps / (args.population * args.sigma) - args.weight_decay * theta
                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * grad**2
                mhat, vhat = m / (1 - beta1 ** (gen + 1)), v / (1 - beta2 ** (gen + 1))
                theta = theta + args.lr * mhat / (np.sqrt(vhat) + 1e-8)
            else:
                # Genetic algorithm: truncation selection, Gaussian mutation, champion kept as is.
                f = evaluate(pool, population, seeds)
                order = np.argsort(-f)
                elites = [population[i] for i in order[: args.elite]]
                theta = elites[0]
                population = [theta] + [
                    elites[int(rng.integers(args.elite))] + args.sigma * rng.standard_normal(n_weights())
                    for _ in range(args.population - 1)
                ]

            rows.append({"generation": gen, "pop_mean": float(f.mean()), "pop_max": float(f.max()),
                         "select_fitness": select if select is not None else ""})
            print(f"gen {gen:3d}  pop mean {f.mean():6.2f}  max {f.max():6.2f}"
                  + (f"  select {select:6.2f}" if select is not None else "")
                  + f"  ({time.perf_counter() - t0:.1f}s)", flush=True)

    with open(out / "neuro_training.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez(out / "neuro_weights.npz", weights=best_theta, select_fitness=best_select)
    print(f"best selection fitness {best_select:.3f} -> {out / 'neuro_weights.npz'}")


if __name__ == "__main__":
    main()
