# Stage 0: determinism and parallel throughput (2026-11-30)

All results below were measured directly on an Apple M5 Ultra (30 CPU cores) with OpenJDK 21.0.13.1 and Unciv 5.0.4 (`18b8feb`), plus [`patches/0001-unciv-determinism.patch`](../../patches/0001-unciv-determinism.patch). The code is in [`engine/`](../../engine/README.md).

Game setup for every run: all players are AI, plus Unciv's spectator. King difficulty, Quick speed, no barbarians, no city-states, Pangaea map.

## Determinism

A game is identified by a saved start plus a key; the key becomes the game's `gameId`, which seeds Unciv's random-number generators.

### What breaks determinism, and the fix for each

| Cause | How it showed up | Fix |
|---|---|---|
| Two `shuffled()` calls with no seed, in gameplay code (great-person name group, air-sweep interceptors) | 2 civs: copies of the same game diverged at turn 22 (a great person got a different name) | Seed them with `stateBasedRandom` (patch) |
| `HashSet`/`HashMap` of `Tile`, `City`, `Civilization` and `MapUnit` with identity hash codes | 8 civs: diverged at turn 14. 4 civs on a medium map: turn 22 (a city worked different tiles; roads were built in different places) | Hash by position or id (patch); equality stays identity |
| Other game objects with identity hash codes in hashed collections | Games run in parallel: 16 of 50 diverged. Games replayed after other games in the same JVM: 2 of 6 diverged | JVM flag `-XX:hashCode=2` (constant identity hash), set in `engine/rlgame.init.gradle` |

### Verification with the patch and the flag

| Check | Setup | Result |
|---|---|---|
| Lockstep: 2 copies of one game compared every turn | 2 civs on a small map; 8 civs on a small map; 4 civs on a medium map; 250 turns each | Byte-identical through 250 turns in every setup |
| Cross-process: the same game in 2 separate JVMs | 4 civs on a medium map, 250 turns | Per-turn digests identical through 250 turns |
| Replay after other games in the same JVM | 2 civs, 6 keys, 150 turns, 2 other games played in between | 6 of 6 identical |
| Parallel: the same key at different thread counts | 2 civs: 50 comparisons at 1/8/16/30 threads. 8 civs: 2 comparisons | 0 mismatches |
| A different key gives a different game | All setups | Diverges at turn 1 |

**Not reproducible:** new games from `Headless.newGame`. Game setup uses an unseeded `gameId` and unseeded shuffles, so reproducible runs must start from a saved game.

## Throughput

All AI turns, games run in parallel threads in one JVM, 150 turns per game.

| Civs | Threads | Turns/s | 150-turn games/hour | Decision points/s* |
|---:|---:|---:|---:|---:|
| 2 | 1 | 45 | 1,084 | 1,777 |
| 2 | 8 | 344 | 8,266 | 13,906 |
| 2 | 16 | 665 | 15,965 | 26,740 |
| 2 | 30 | **1,019** | **24,460** | **41,026** |
| 8 | 1 | 19 | 452 | 2,431 |
| 8 | 30 | 443 | 10,639 | 58,343 |

\* Decision points are a proxy until an action API exists: units plus cities, plus 2 (tech and policy), summed over living major civs, per turn. They count how many decisions a policy would face. They do not measure a policy's speed.

- From 1 to 30 threads, 2-civ throughput rises 22.6×. The constant identity hash did not slow single-thread play: 45 turns/s with the flag, 43 without.
- **Implication (inferred):** about 24k short duels/hour, or about 40k decision points/s, is the speed range AlphaDefect trained at (5–10k decisions/s). It is enough for search on top of the built-in AI (stage 1) and for expert iteration (stage 2) without rewriting the engine. An external policy in the loop will add inference cost, which has not been measured.
