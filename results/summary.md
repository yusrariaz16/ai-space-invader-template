Test seeds 1000..1029 (30 games per agent). Values are mean ± standard deviation (min, max).

### Main run: until game over or 15 waves cleared

| Agent | Reached 15 waves | Waves cleared | Score | Lives lost | Game time (s) |
|---|---|---|---|---|---|
| random | 0/30 | 1.4 ± 0.7 (min 0.0, max 3.0) | 216.0 ± 124.1 (min 0.0, max 550.0) | 3.0 ± 0.0 (min 3.0, max 3.0) | 24.5 ± 7.5 (min 9.8, max 39.2) |
| simple | 0/30 | 2.8 ± 1.1 (min 1.0, max 5.0) | 513.3 ± 219.1 (min 200.0, max 950.0) | 3.0 ± 0.0 (min 3.0, max 3.0) | 32.8 ± 10.4 (min 15.7, max 57.3) |
| neuro-raw | 30/30 | 15.0 ± 0.0 (min 15.0, max 15.0) | 3406.3 ± 47.5 (min 3280.0, max 3490.0) | 0.0 ± 0.0 (min 0.0, max 0.0) | 140.9 ± 4.2 (min 130.8, max 147.2) |
| neuro | 30/30 | 15.0 ± 0.0 (min 15.0, max 15.0) | 3382.3 ± 43.5 (min 3310.0, max 3500.0) | 0.0 ± 0.0 (min 0.0, max 0.0) | 148.2 ± 4.0 (min 140.7, max 157.4) |

### Stress run: neuro agents up to 50 waves

| Agent | Reached 50 waves | Waves cleared | Score | Lives lost | Game time (s) |
|---|---|---|---|---|---|
| neuro-raw | 30/30 | 50.0 ± 0.0 (min 50.0, max 50.0) | 11495.3 ± 75.8 (min 11290.0, max 11610.0) | 0.0 ± 0.0 (min 0.0, max 0.0) | 479.0 ± 7.1 (min 460.0, max 494.1) |
| neuro | 30/30 | 50.0 ± 0.0 (min 50.0, max 50.0) | 11422.3 ± 89.8 (min 11120.0, max 11550.0) | 0.0 ± 0.0 (min 0.0, max 0.0) | 505.2 ± 6.6 (min 491.9, max 520.7) |
