# Stage 1: search on top of the built-in AI (2026-11-30)

**Result: rollout search on two decision types beats Unciv's built-in AI in 1v1 duels.**
- Across all 60 starts (120 games), the searcher won **78/120 (65%, 95% CI 59–71%, z = 4.7)**. Random choices over the same decisions won 20%.
- The effect is smaller on held-out starts. The first 30 starts gave 73%; the held-out 30 gave 57%, whose CI on its own includes 50%. Treat about 60–65% as the estimate.

The code is [`engine/src/com/rlgame/engine/Search.kt`](../../engine/src/com/rlgame/engine/Search.kt) and [`Duel.kt`](../../engine/src/com/rlgame/engine/Duel.kt). The raw per-game output is in this folder.

## Setup

- **Games:** 1v1, small Pangaea map, Quick speed, King difficulty, no barbarians, no city-states, Unciv 5.0.4 with [the determinism patch](../../patches/0001-unciv-determinism.patch).
- **Starts:** 30 fixed saved starts (`start-000`…`start-029`). Each is seeded by its number and has 2 random major civs. Every game uses gameId `duel`, so each game is exactly reproducible.
- **Searcher:** the built-in AI plays everything except two decisions:
  - **Tech:** chosen whenever the research queue is empty.
  - **Policy:** chosen whenever one can be adopted.

  For each choice, every candidate (the built-in AI's own candidate set) is applied to a copy of the game. All civs then play 20 rounds as the built-in AI, twice with different RNG keys, and the candidate with the best mean score lead wins. A win or loss inside the horizon counts ±10⁶.
- **Protocol:** each start is played twice, with the searcher in each seat. A start scores the mean of its 2 games, so an agent exactly as strong as the built-in AI scores 0.5 by construction.
- **End:** a victory, an elimination, or turn 300. At the cap, the higher total score wins.
- **Nothing was tuned on these starts.** Horizon 20 and 2 rollouts were fixed before the first run.

## Results

| Agent | Starts | Games won | Per-start mean | 95% CI | Starts won 2–0 / 1–1 / 0–2 | Wall time |
|---|---|---:|---:|---|---|---:|
| **Rollout search** (horizon 20, 2 rollouts) | 0–29 | 44/60 | 0.733 | [0.643, 0.824] | 14 / 16 / 0 | 25 min |
| **Rollout search**, held-out replication | 30–59 | 34/60 | 0.567 | [0.489, 0.644] | 5 / 24 / 1 | 36 min |
| **Rollout search, pooled** | 0–59 | **78/120** | **0.650** | **[0.587, 0.713]** | 19 / 40 / 1 | — |
| Random choice among the same candidates (control) | 0–29 | 12/60 | 0.200 | [0.111, 0.289] | 0 / 12 / 18 | 2 min |
| Built-in AI vs built-in AI (baseline, 400-turn cap) | 0–29 | — | — | — | — | 1 min |

- **The baseline** ended 24 of 30 games by elimination (turns 135–289) and 6 at the cap. The first-listed civ won 20 of 30.
- **Search:** 58 of 60 games ended by elimination; 2 were adjudicated at the cap. The built-in AI never won both games of a start.
- **Cost:** 42–99 searched decisions per game and 6–18k rollout turns per game. A game took 2–25 min on one thread, with 30 games running in parallel.

**What the control shows:** random tech and policy choices lose badly (0.20), so the built-in AI's choices are far better than random. Rollouts beat them anyway (0.65 pooled). The gain comes from search, not from merely deviating from the built-in AI.

## Caveats

- The built-in AI is King difficulty with no bonuses for either side, and both sides run the same tactical AI. "Beats" means beats Unciv's built-in decision-making for tech and policy, with everything else held equal.
- The score lead at a 20-turn horizon is a heuristic. CivHarness reports that in-game scores can mislead ("scoreboard traps").
- Duels are short and war-decided (mostly elimination by turn 250), so these results say nothing yet about 4-player free-for-all games.

## Held-out replication

Starts 30–59, same settings, never seen before: 34/60, per-start mean 0.567. The point estimate still clears the pre-registered bar (+3 points), but on its own the CI includes 0.5.

The two halves differ by 0.17, about 2.7 standard errors. Most likely the first 30 starts happened to suit the searcher, though the start sets may also differ in how much tech and policy matter (inferred).

Pooled over 60 starts, the effect is clearly positive (z = 4.7). To narrow the estimate, the next run should use 100+ fresh starts.

## Next

Stage 2: distil the search's choices into a policy network (expert iteration) so it plays at this strength without rollouts. Ablations worth running first:
- tech only vs policy only
- horizon 10/40
- more rollouts
