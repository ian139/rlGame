# engine

The Kotlin layer that runs Unciv headless for rlGame. Sources live here, but they compile against an Unciv checkout (default `~/src/Unciv`) through a Gradle init script. Unciv's own build files are never edited.

```
engine/
  rlgame.init.gradle     adds engine/src to Unciv's `tests` test source set; registers :tests:rlgame
  src/com/rlgame/engine/
    Headless.kt          boot (libGDX files only), new game, save/load, state digests and diffs
    Determinism.kt       two copies of one save in lockstep: exact and content state compare every turn
    Replay.kt            replay a game after the JVM has played other games: catches state leaking across games
    Throughput.kt        N games in parallel in one JVM: turns/s, games/h, and a parallel-determinism check
    Search.kt            SearchAgent: built-in AI except tech/policy choices, picked by rollouts from game copies
    Duel.kt              1v1 duels on fixed saved starts: built-in vs built-in, or searcher vs built-in in both seats
```

## Running

```bash
scripts/unciv-setup.sh       # clone Unciv at patches/UNCIV_COMMIT and apply patches/*.patch
scripts/engine.sh Determinism --turns 250 --players 4 --size medium --save /tmp/base.json
scripts/engine.sh Replay      --turns 150 --between 2 --final-only true --save /tmp/base.json --key a
scripts/engine.sh Throughput  --threads 1,8,16,30 --games-per-thread 2 --turns-per-game 150 --players 2
scripts/engine.sh Duel        --mode baseline --starts 30 --max-turns 300
scripts/engine.sh Duel        --mode search   --starts 30 --max-turns 300 --decisions tech,policy --horizon 20 --rollouts 2
```

Each entry point prints machine-readable `RLG ...` lines on stdout. Unciv's logs go to stderr.

## How determinism works

A game is identified by **(saved start, key)**:
- The saved start fixes the map, civs and starting units.
- The key becomes the game's `gameId`, which seeds every `stateBasedRandom` in Unciv.

Two requirements make a (save, key) pair replay exactly in any process and on any thread:

1. **Patched Unciv** ([`patches/0001-unciv-determinism.patch`](../patches/0001-unciv-determinism.patch)):
   - Two gameplay `shuffled()` calls, the unit-name group and the air-sweep interceptor order, now use `stateBasedRandom`.
   - `Tile`, `City`, `Civilization` and `MapUnit` hash by position or id, so hashed collections of them iterate in a stable order. Equality stays identity.
2. **JVM flag `-XX:hashCode=2`**, set by the init script. Other game objects still sit in `HashSet`s and `HashMap`s with identity hash codes. By default those codes depend on thread and allocation history. A constant identity hash makes iteration follow insertion order.
   - Without the flag, 16 of 50 games differed under parallel play.
   - With it, 0 of 52 differed.
   - Single-thread speed was unchanged in this test.

New games from `Headless.newGame` are **not** reproducible: game setup draws on an unseeded `gameId` and unseeded shuffles. To get reproducible runs, generate a start once, save it, and run from the save.
