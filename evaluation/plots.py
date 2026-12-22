"""Make the figures used in the README (saved to figures/).

Needs results/ from neuroevolve.py and evaluate.py, and matplotlib
(pip install -r requirements-eval.txt).

Run:  python3 -m evaluation.plots
"""

import csv
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from agents.neuro_agent import NeuroPolicy, load_weights  # noqa: E402
from evaluation.headless import apply_action, make_policy  # noqa: E402
from evaluation.neuroevolve import MAX_WAVES, SELECT_SEEDS, TIME_CAP, fitness  # noqa: E402
from server.logic import SpaceInvaders  # noqa: E402

RESULTS, FIGS = Path("results"), Path("figures")
AGENTS = ["random", "simple", "neuro"]
COLORS = {"random": "#9aa0a6", "simple": "#e8a33d", "neuro": "#1f9e6e"}


def read_csv(path: Path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fig_difficulty() -> None:
    """Game behaviour: how the game gets harder, measured on a real game."""
    game = SpaceInvaders(seed=1000)
    policy = NeuroPolicy(load_weights(str(RESULTS / "neuro_weights.npz")))
    rows = []
    apply_action(game, policy.act(game.get_state()))
    while game.wave <= 20 and not game.game_over:
        game.update(1 / 30)
        rows.append((game.time_elapsed, game.wave, game.dive_speed(), game.dive_cooldown_now(), game.max_divers()))
        apply_action(game, policy.act(game.get_state()))
    t, wave, speed, cooldown, divers = map(np.array, zip(*rows))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    ax[0].plot(t, speed, color="#c0392b")
    ax[0].set(title="Dive speed (cells/s)", xlabel="game time (s)")
    ax[1].plot(t, cooldown, color="#8e44ad")
    ax[1].set(title="Time between dives (s)", xlabel="game time (s)")
    ax[2].step(t, divers, where="post", color="#2c3e50")
    ax[2].set(title="Max simultaneous divers", xlabel="game time (s)", yticks=[1, 2, 3])
    for a in ax:
        for w in range(2, 21):
            if np.any(wave == w):
                a.axvline(t[np.argmax(wave == w)], color="#ddd", lw=0.6, zorder=0)
    fig.suptitle("Figure 2. Difficulty during one game (seed 1000; grey lines = new wave)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_difficulty.png", dpi=130)
    plt.close(fig)


def fig_trace() -> None:
    """Diagnostic: the ship's column and each diver's path during 8 s of a late wave."""
    game = SpaceInvaders(seed=1000)
    policy = NeuroPolicy(load_weights(str(RESULTS / "neuro_weights.npz")))
    t0, t1 = 110.0, 118.0
    ship, divers, shots = [], {}, []
    was_diving: set[int] = set()
    dive_no: dict[int, int] = {}
    apply_action(game, policy.act(game.get_state()))
    while game.time_elapsed < t1:
        game.update(1 / 30)
        state = game.get_state()
        action = policy.act(state)
        apply_action(game, action)
        if game.time_elapsed >= t0:
            ship.append((game.time_elapsed, state["player_x"]))
            if action == {"action": "shoot"}:
                shots.append((game.time_elapsed, state["player_x"]))
            now = {a["index"] for a in state["aliens"] if a["is_diving"]}
            for idx in now - was_diving:  # a new dive starts: new line
                dive_no[idx] = dive_no.get(idx, 0) + 1
            was_diving = now
            for a in state["aliens"]:
                if a["is_diving"]:
                    divers.setdefault((a["index"], dive_no[a["index"]]), []).append((game.time_elapsed, a["x"], a["y"]))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    st, sx = zip(*ship)
    ax.step(st, sx, where="post", color="#1f9e6e", lw=2, label="ship column")
    if shots:
        ax.scatter(*zip(*shots), marker="^", color="#1f9e6e", s=25, label="shot", zorder=3)
    for i, (idx, pts) in enumerate(divers.items()):
        dt_, dx, dy = map(np.array, zip(*pts))
        low = dy < 1.5
        ax.plot(dt_, dx, color="#c0392b", alpha=0.35, lw=1, label="diver path" if i == 0 else None)
        ax.scatter(dt_[low], dx[low], color="#c0392b", s=6, label="diver near the ground (y<1.5)" if i == 0 else None)
    ax.set(xlabel="game time (s)", ylabel="column (x)", ylim=(-0.7, 10.7),
           title=f"Figure 5. Ship vs divers, seed 1000, wave {game.wave} (max difficulty)")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "fig5_trace.png", dpi=130)
    plt.close(fig)


def fig_comparison() -> None:
    rows = read_csv(RESULTS / "eval_main.csv")
    metrics = [("waves_cleared", "Waves cleared"), ("score", "Final score"), ("lives_lost", "Lives lost")]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    rng = np.random.default_rng(0)
    for a, (key, title) in zip(ax, metrics):
        data = [np.array([float(r[key]) for r in rows if r["agent"] == ag]) for ag in AGENTS]
        a.boxplot(data, widths=0.5, showfliers=False)
        for i, (ag, d) in enumerate(zip(AGENTS, data), start=1):
            a.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=10, color=COLORS[ag], alpha=0.7, zorder=3)
        a.set_xticks(range(1, len(AGENTS) + 1), AGENTS, rotation=15)
        a.set_title(title)
    fig.suptitle("Figure 3. 30 test seeds per agent (box = quartiles, dots = single games); "
                 "game ends at game over or 15 waves", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_comparison.png", dpi=130)
    plt.close(fig)


def fig_learning_curve() -> None:
    """Learning curve of the neuroevolution run (and of the ES alternative, if run)."""
    rows = read_csv(RESULTS / "neuro_training.csv")
    train = [r for r in rows if r["pop_mean"] != ""]
    g = [int(r["generation"]) for r in train]
    sel = [(int(r["generation"]), float(r["select_fitness"])) for r in rows if r["select_fitness"] != ""]
    ref = {}
    with Pool() as pool:
        for name in ("random", "simple"):
            ref[name] = float(np.mean(pool.map(_ref_fitness, [(name, s) for s in SELECT_SEEDS])))
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].plot(g, [float(r["pop_mean"]) for r in train], "-", color="#9aa0a6", label="population mean")
    ax[0].plot(g, [float(r["pop_max"]) for r in train], "-", color="#3b7dd8", label="best of generation")
    ax[0].set(xlabel="generation", ylabel="fitness (higher is better)",
              title="GA: fitness on that generation's training seeds")
    ax[0].legend()
    ax[1].plot(*zip(*sel), "o-", ms=3, color="#1f9e6e", label="GA champion")
    es_path = RESULTS / "es" / "neuro_training.csv"
    if es_path.exists():
        es = [(int(r["generation"]), float(r["select_fitness"])) for r in read_csv(es_path) if r["select_fitness"] != ""]
        ax[1].plot(*zip(*es), "s-", ms=3, color="#8e44ad", label="ES alternative (search point)")
    for name, style in (("simple", "--"), ("random", ":")):
        ax[1].axhline(ref[name], color=COLORS[name], ls=style, label=f"{name} agent ({ref[name]:.1f})")
    ax[1].set(xlabel="generation", ylabel="mean fitness", title="On the fixed selection seeds 0-19")
    ax[1].legend(fontsize=8)
    fig.suptitle("Figure 4. Neuroevolution learning curve. Fitness = waves cleared + part of the current wave "
                 "- 1 per life lost (+ speed bonus at 15 waves)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_learning_curve.png", dpi=130)
    plt.close(fig)


def _ref_fitness(job: tuple[str, int]) -> float:
    """Training fitness of a baseline agent on one seed (same formula as neuroevolve.fitness)."""
    name, seed = job
    policy = make_policy(name, seed, 30)
    game = SpaceInvaders(fps=30, seed=seed)
    frames, cap = 0, int(TIME_CAP * 30)
    apply_action(game, policy(game.get_state()))
    while frames < cap:
        game.update(1 / 30)
        frames += 1
        if game.game_over or game.wave - 1 >= MAX_WAVES:
            break
        apply_action(game, policy(game.get_state()))
    waves = game.wave - 1
    alive = sum(a.active for a in game.aliens)
    progress = waves + (0.0 if waves >= MAX_WAVES else 1.0 - alive / len(game.aliens))
    return fitness({"waves": waves, "progress": progress, "lives_lost": 3 - game.lives, "seconds": frames / 30})


def _closest(job: tuple[str, int]) -> list[float]:
    """Closest distance between the ship and each diving alien, over one game (up to 15 waves)."""
    name, seed = job
    policy = make_policy(name, seed, 30)
    game = SpaceInvaders(fps=30, seed=seed)
    live: dict[int, float] = {}
    done: list[float] = []
    state = game.get_state()
    apply_action(game, policy(state))
    while not game.game_over and game.wave <= 15 and game.time_elapsed < 600:
        lives = game.lives
        game.update(1 / 30)
        state = game.get_state()
        if game.lives < lives and live:  # a hit resets every dive: count the closest diver as a hit (0)
            live[min(live, key=live.get)] = 0.0
        diving = {a["index"]: a for a in state["aliens"] if a["is_diving"]}
        for idx in list(live):
            if idx not in diving:  # dive over: shot, landed, or reset after a hit
                done.append(live.pop(idx))
        for idx, a in diving.items():
            d = float(np.hypot(a["x"] - state["player_x"], a["y"] - state["player_y"]))
            live[idx] = min(live.get(idx, np.inf), d)
        apply_action(game, policy(state))
    return done + list(live.values())


def fig_closest() -> None:
    """Diagnostic: how close each diver gets to the ship, simple baseline vs neuro agent."""
    seeds = list(range(1000, 1030))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    bins = np.arange(0, 6.01, 0.2)
    with Pool() as pool:
        for name in ("simple", "neuro"):
            d = np.concatenate(pool.map(_closest, [(name, s) for s in seeds]))
            ax.hist(np.clip(d, 0, 6), bins=bins, alpha=0.6, color=COLORS[name], density=True,
                    label=f"{name}: {len(d)} dives, {100 * np.mean(d < 0.8):.1f}% closer than 0.8")
    ax.axvline(0.8, color="#c0392b", ls="--", label="collision distance (0.8); hits are counted as 0")
    ax.set(xlabel="closest distance between a diver and the ship during its dive (cells, clipped at 6)",
           ylabel="share of dives (density)")
    ax.legend(fontsize=8)
    fig.suptitle("Figure 6. How close each diving alien came to the ship (30 test seeds, until game over "
                 "or 15 waves)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig6_closest.png", dpi=130)
    plt.close(fig)


def main() -> None:
    FIGS.mkdir(exist_ok=True)
    fig_difficulty()
    fig_comparison()
    fig_learning_curve()
    fig_trace()
    fig_closest()


if __name__ == "__main__":
    main()
