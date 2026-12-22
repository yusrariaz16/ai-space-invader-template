"""Issue 3: with a low --fps, a diving alien passes through the player.

Each frame moves a diver dive_speed / fps cells. When that step is larger than
the collision distance (0.8 x 2), the alien can jump over the ship between two
frames and no life is lost, so results depend on the --fps option.

Run from the repository root:  python3 -m issues.issue3_low_fps
"""
from server.logic import SpaceInvaders

for fps in (30, 5, 3):
    g = SpaceInvaders(seed=42, fps=fps)
    g.dive_cooldown = 1e9  # only the one dive below
    alien = g.aliens[2]
    alien.x = g.player_x
    alien.start_dive(g.player_x, speed=14.0)  # maximum dive speed
    lives = g.lives
    for _ in range(fps * 3):
        g.update(1 / fps)
    result = "hit" if g.lives < lives else "PASSED THROUGH the player"
    print(f"fps={fps:>2}: lives {lives} -> {g.lives}  {result}")
