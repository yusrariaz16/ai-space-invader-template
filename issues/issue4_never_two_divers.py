"""Issue 4: the game never has two aliens diving at the same time.

The rules allow 2 simultaneous divers from wave 3 and 3 from wave 5. But a
new dive starts at most once per cooldown, and a dive always ends before the
cooldown is over, so the previous diver is gone when the next one starts.

Run from the repository root:  python3 -m issues.issue4_never_two_divers
"""
from server.logic import SpaceInvaders

DT = 1 / 30

# 1. Play: count divers in every frame of 20 games that cannot be lost (the ship stands still).
most, limit, frames = 0, 0, 0
for wave in (1, 3, 5, 10, 15):
    for seed in range(20):
        g = SpaceInvaders(seed=seed)
        g.wave = wave
        g._init_aliens()
        for _ in range(60 * 30):
            g.lives, g.game_over = 3, False
            g.update(DT)
            most = max(most, sum(a.is_diving for a in g.aliens if a.active))
            limit = max(limit, g.max_divers())
            frames += 1
print(f"{frames} frames played, limit up to {limit} divers, most divers seen at once: {most}")

# 2. Rules: longest possible dive (from the highest alien position) against the cooldown.
g = SpaceInvaders(seed=0)
worst = None
for wave in range(1, 51):
    g.wave = wave
    top = 9.0 + 0.55  # highest row + largest vertical swing
    for score in range(0, 20001, 10):
        g.score = score
        spare = g.dive_cooldown_now() - top / g.dive_speed()
        if worst is None or spare < worst[0]:
            worst = (spare, wave, score, top / g.dive_speed(), g.dive_cooldown_now())
print(f"tightest case: wave {worst[1]}, score {worst[2]}: a dive lasts at most {worst[3]:.2f} s, "
      f"the next one starts after {worst[4]:.2f} s")
