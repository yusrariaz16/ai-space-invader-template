"""Run one game without the server or the browser, at full speed.

It reproduces the order the real server uses (server/server.py + the aigf game
loop): the agent receives a state, its action is applied at once, then the game
advances one frame of 1/fps seconds. The first state is sent before any frame
has run, as when an agent connects. Given the same seed and a deterministic
agent, a run here and a run through the server produce the same game.

Example:
    python3 -m evaluation.headless --agent neuro --seed 1 --max-waves 15
"""

import argparse
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from server.logic import SpaceInvaders

Policy = Callable[[dict[str, Any]], dict[str, Any] | None]


def apply_action(game: SpaceInvaders, action: dict[str, Any] | None) -> None:
    """Apply one agent action exactly as SpaceInvadersGameServer.process_action does."""
    if not action:
        return
    if action.get("action") == "move" and isinstance(action.get("direction"), str):
        game.move_player(action["direction"])
    elif action.get("action") == "shoot":
        game.shoot_laser()


def run_episode(
    policy: Policy,
    seed: int,
    fps: int = 30,
    max_waves: int = 15,
    max_seconds: float = 3600.0,
) -> dict[str, Any]:
    """Play one game until game over, `max_waves` waves cleared, or the time cap.

    Returns the score, waves cleared, lives lost and how the game ended.
    """
    game = SpaceInvaders(fps=fps, seed=seed)
    dt = 1.0 / fps
    frames = 0
    max_frames = int(max_seconds * fps)
    start_lives = game.lives
    best_score = 0
    apply_action(game, policy(game.get_state()))  # state sent on connect
    while frames < max_frames:
        game.update(dt)
        frames += 1
        best_score = max(best_score, game.score)
        if game.game_over or game.wave - 1 >= max_waves:
            break
        apply_action(game, policy(game.get_state()))
    if game.game_over:
        end = "game_over"
    elif game.wave - 1 >= max_waves:
        end = "max_waves"
    else:
        end = "time_cap"
    return {
        "seed": seed,
        "score": game.score,
        "best_score": best_score,
        "waves_cleared": game.wave - 1,
        "lives_lost": start_lives - game.lives,
        "game_seconds": frames * dt,
        "end": end,
    }


def make_policy(name: str, seed: int, fps: int) -> Policy:
    """Build a fresh agent by name: random, simple, neuro, neuro-raw."""
    if name == "random":
        rng = np.random.default_rng(seed)

        def random_policy(state: dict[str, Any]) -> dict[str, Any] | None:
            choices = [*state.get("valid_actions", []), None]
            return choices[int(rng.integers(len(choices)))]

        return random_policy
    if name == "simple":
        from agents.simple_agent import SimplePolicy

        return SimplePolicy().act
    if name in ("neuro", "neuro-raw"):  # raw = the network alone, without the calm rule
        from agents.neuro_agent import MOVE_MARGIN, NeuroPolicy, load_weights

        margin = MOVE_MARGIN if name == "neuro" else 0.0
        return NeuroPolicy(load_weights("results/neuro_weights.npz"), move_margin=margin).act
    raise ValueError(f"unknown agent {name!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", default="neuro", choices=["random", "simple", "neuro", "neuro-raw"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-waves", type=int, default=15)
    args = parser.parse_args()
    t0 = time.perf_counter()
    result = run_episode(make_policy(args.agent, args.seed, args.fps), args.seed, args.fps, args.max_waves)
    result["wall_seconds"] = round(time.perf_counter() - t0, 1)
    print(result)
