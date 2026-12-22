"""Issue 1: the alien formation jumps sideways whenever the score changes.

The formation position is sin(freq * difficulty_scale * time_elapsed). The
difficulty scale grows with the score, so every score change rescales the WHOLE
elapsed time and the aliens snap to a new position in a single frame. The jumps
stop once the dive speed has reached its maximum, as the scale is then constant.

Run from the repository root:  python3 -m issues.issue1_alien_jump
"""
from server.logic import SpaceInvaders

DT = 1 / 30

for t in (30, 60, 120):
    g = SpaceInvaders(seed=42)
    g.dive_cooldown = 1e9  # no dives, so only the formation motion is measured
    for _ in range(int(t / DT)):
        g.update(DT)
    a = g.aliens[0]
    x = a.x
    g.update(DT)
    normal = abs(a.x - x)  # an ordinary frame
    x = a.x
    g.score += 10  # same effect as killing one alien
    g.update(DT)
    jump = abs(a.x - x)
    print(f"t={t:>3}s  normal frame: {normal:.3f} cells   frame after +10 score: {jump:.3f} cells")
