import argparse
import asyncio
import logging
from typing import Any

import numpy as np

from agents.base_agent import BaseAgent

N_DIVERS = 3
DIVER_FEATURES = 11
N_FEATURES = 6 + N_DIVERS * DIVER_FEATURES + 7
HIDDEN = 16
FAR_FRAMES = 60.0
MOVE_MARGIN = 0.3
CALM_DANGER = 0.1
DANGER_COLUMNS = [6 + DIVER_FEATURES * k + j for k in range(N_DIVERS) for j in (9, 10)]

WEST = {"action": "move", "direction": "WEST"}
EAST = {"action": "move", "direction": "EAST"}
SHOOT = {"action": "shoot"}
ACTIONS: list[dict[str, Any] | None] = [WEST, EAST, SHOOT, None]


def n_weights() -> int:
    return N_FEATURES * HIDDEN + HIDDEN + HIDDEN + 1


def init_weights(rng: np.random.Generator) -> np.ndarray:
    w1 = rng.normal(0.0, 1.0 / np.sqrt(N_FEATURES), (N_FEATURES, HIDDEN))
    w2 = rng.normal(0.0, 1.0 / np.sqrt(HIDDEN), HIDDEN)
    return np.concatenate([w1.ravel(), np.zeros(HIDDEN), w2, np.zeros(1)])


class Network:
    def __init__(self, weights: np.ndarray) -> None:
        w = np.asarray(weights, dtype=float)
        if w.size != n_weights():
            raise ValueError(f"expected {n_weights()} weights, got {w.size}")
        i = N_FEATURES * HIDDEN
        self.w1 = w[:i].reshape(N_FEATURES, HIDDEN)
        self.b1 = w[i : i + HIDDEN]
        self.w2 = w[i + HIDDEN : i + 2 * HIDDEN]
        self.b2 = w[-1]

    def scores(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x @ self.w1 + self.b1) @ self.w2 + self.b2


class NeuroPolicy:
    def __init__(self, weights: np.ndarray, move_margin: float = MOVE_MARGIN, calm_danger: float = CALM_DANGER) -> None:
        self.net = Network(weights)
        self.move_margin = move_margin
        self.calm_danger = calm_danger
        self.reset()

    def reset(self) -> None:
        self.prev_aliens: dict[int, tuple[float, float, bool]] = {}
        self.prev_lasers: list[tuple[float, float]] = []
        self.laser_step: float | None = None

    def _measure(self, state: dict[str, Any]) -> list[tuple[float, float, float, float, bool]]:
        aliens = []
        seen: dict[int, tuple[float, float, bool]] = {}
        for a in state.get("aliens", []):
            x, y, diving = float(a["x"]), float(a["y"]), bool(a["is_diving"])
            prev = self.prev_aliens.get(a["index"])
            if prev is not None and prev[2] == diving:
                vx, vy = x - prev[0], y - prev[1]
            else:
                vx = vy = 0.0
            aliens.append((x, y, vx, vy, diving))
            seen[a["index"]] = (x, y, diving)
        self.prev_aliens = seen

        lasers = [(float(las["x"]), float(las["y"])) for las in state.get("lasers", [])]
        for x, y in lasers:
            climbs = [y - py for px, py in self.prev_lasers if abs(px - x) < 1e-6 and y > py]
            if climbs:
                self.laser_step = min(climbs)
        self.prev_lasers = lasers
        return aliens

    def features(self, state: dict[str, Any], aliens: list) -> np.ndarray:
        width = float(state["width"])
        height = float(state["height"])
        px = float(state["player_x"])
        py = float(state["player_y"])
        valid = state.get("valid_actions", [])
        ready = 1.0 if SHOOT in valid else 0.0

        arr = np.array([a[:4] for a in aliens], dtype=float).reshape(-1, 4)
        diving = np.array([a[4] for a in aliens], dtype=bool)

        divers = arr[diving]
        if len(divers):
            fall = np.maximum(-divers[:, 3], 1e-3)
            frames = np.minimum((divers[:, 1] - py) / fall, FAR_FRAMES)
            frames = np.where(divers[:, 3] < 0, frames, FAR_FRAMES)
            land_x = divers[:, 0] + divers[:, 2] * frames
            order = np.argsort(frames)[:N_DIVERS]
            divers, frames, land_x = divers[order], frames[order], land_x[order]

        if len(arr) and self.laser_step:
            travel = np.maximum(arr[:, 1] - py, 0.0) / self.laser_step
            aim_x = arr[:, 0] + arr[:, 2] * travel
        else:
            aim_x = arr[:, 0] if len(arr) else np.zeros(0)

        rows = []
        for action in ACTIONS:
            x = px
            if action is WEST:
                x = max(0.0, px - 1.0)
            elif action is EAST:
                x = min(width - 1.0, px + 1.0)
            f = [
                1.0,
                1.0 if action in (WEST, EAST) else 0.0,
                1.0 if action is SHOOT else 0.0,
                ready,
                x / (width - 1.0),
                len(state.get("lasers", [])) / 3.0,
            ]
            for k in range(N_DIVERS):
                if k < len(divers):
                    dx = (divers[k, 0] - x) / width
                    lx = (land_x[k] - x) / width
                    soon = np.exp(-frames[k] / 15.0)
                    f += [1.0, dx, abs(dx), divers[k, 1] / height, divers[k, 2] * 5, divers[k, 3] * 5,
                          lx, abs(lx), frames[k] / FAR_FRAMES,
                          soon * np.exp(-((dx * width) ** 2)), soon * np.exp(-((lx * width) ** 2))]
                else:
                    f += [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0]
            if len(arr):
                err = np.abs(aim_x - x)
                near = np.abs(arr[:, 0] - x)
                j = int(np.argmin(near))
                f += [
                    err.min() / width,
                    float(np.sum(err < 0.5)) / 5.0,
                    (arr[j, 0] - x) / width,
                    near[j] / width,
                    (arr[:, 0].mean() - x) / width,
                    len(arr) / 10.0,
                    1.0 if (action is SHOOT and err.min() < 0.5) else 0.0,
                ]
            else:
                f += [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            rows.append(f)
        return np.array(rows)

    def act(self, state: dict[str, Any]) -> dict[str, Any] | None:
        if not state or state.get("game_over"):
            return None
        aliens = self._measure(state)
        features = self.features(state, aliens)
        scores = self.net.scores(features)
        calm = features[-1, DANGER_COLUMNS].max() < self.calm_danger
        valid = state.get("valid_actions", [])
        for i, action in enumerate(ACTIONS):
            if action is not None and action not in valid:
                scores[i] = -np.inf
            elif calm and (action is WEST or action is EAST):
                scores[i] -= self.move_margin
        return ACTIONS[int(np.argmax(scores))]


def load_weights(path: str) -> np.ndarray:
    return np.load(path)["weights"]


class NeuroAgent(BaseAgent):
    def __init__(self, *args: Any, weights: np.ndarray, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.policy = NeuroPolicy(weights)

    async def deliberate(self) -> dict[str, Any] | None:
        if not self.current_state:
            return None
        return self.policy.act(self.current_state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neuroevolution agent")
    parser.add_argument("--uri", "-u", type=str, default="ws://localhost:8765/ws", help="Server WebSocket URI")
    parser.add_argument("--weights", "-w", type=str, default="results/neuro_weights.npz")
    args = parser.parse_args()
    logging.getLogger().setLevel(logging.WARNING)
    asyncio.run(NeuroAgent(server_uri=args.uri, weights=load_weights(args.weights)).run())
