"""Evaluate every agent on the same TEST seeds and summarise mean and spread.

Protocol
- Test seeds 1000..1029 (30 games per agent). Training (neuroevolve.py) only
  ever used seeds 0..199, so there is no overlap (no leakage).
- Every agent plays the same 30 games (same seed = same dive sequence).
- Main run: each game ends at game over or when 15 waves are cleared
  (time cap 600 s of game time).
- neuro-raw is the trained network alone; neuro adds the calm rule.
- Stress run: both keep playing up to 50 waves (time cap 2400 s),
  to measure how much margin they have beyond the 15-wave target.

Outputs: results/eval_main.csv, results/eval_stress.csv, results/summary.md

Run:  python3 -m evaluation.evaluate
"""

import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from evaluation.headless import make_policy, run_episode

RESULTS = Path("results")
TEST_SEEDS = list(range(1000, 1030))
AGENTS = ["random", "simple", "neuro-raw", "neuro"]
STRESS_AGENTS = ["neuro-raw", "neuro"]
METRICS = ["waves_cleared", "score", "lives_lost", "game_seconds"]


def play(job: tuple[str, int, int, float]) -> dict:
    agent, seed, max_waves, cap = job
    r = run_episode(make_policy(agent, seed, 30), seed, max_waves=max_waves, max_seconds=cap)
    return {"agent": agent, **r}


def run(agents: list[str], max_waves: int, cap: float) -> list[dict]:
    with Pool() as pool:
        return pool.map(play, [(a, s, max_waves, cap) for a in agents for s in TEST_SEEDS])


def save(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table(rows: list[dict], agents: list[str], target: int) -> str:
    lines = [
        f"| Agent | Reached {target} waves | Waves cleared | Score | Lives lost | Game time (s) |",
        "|---|---|---|---|---|---|",
    ]
    for a in agents:
        rs = [r for r in rows if r["agent"] == a]
        cells = [f"{sum(r['waves_cleared'] >= target for r in rs)}/{len(rs)}"]
        for m in METRICS:
            v = np.array([r[m] for r in rs], dtype=float)
            cells.append(f"{v.mean():.1f} ± {v.std(ddof=1):.1f} (min {v.min():.1f}, max {v.max():.1f})")
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    main_rows = run(AGENTS, 15, 600.0)
    save(main_rows, RESULTS / "eval_main.csv")
    stress_rows = run(STRESS_AGENTS, 50, 2400.0)
    save(stress_rows, RESULTS / "eval_stress.csv")
    text = (
        f"Test seeds {TEST_SEEDS[0]}..{TEST_SEEDS[-1]} ({len(TEST_SEEDS)} games per agent). "
        "Values are mean ± standard deviation (min, max).\n\n"
        "### Main run: until game over or 15 waves cleared\n\n"
        + table(main_rows, AGENTS, 15)
        + "\n\n### Stress run: neuro agents up to 50 waves\n\n"
        + table(stress_rows, STRESS_AGENTS, 50)
        + "\n"
    )
    (RESULTS / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
