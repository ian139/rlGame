# rlGame

**An open 4X research environment where the rules can change.** The plan is to build the first learned agent that beats a Civ-class game's built-in AI, and then test whether that agent, and language models, keep winning when the rules change.

> Working title. The public name must not use "Civilization" or "Civ"; [Unciv's README](https://github.com/yairm210/Unciv) asks derivatives not to.

---

## The goal

Two claims, both unclaimed as of 2026-11-30:

1. **Beat the built-in AI with a learned agent.** In full Civ, Freeciv or Unciv games, no trained neural policy has been shown to beat the game's built-in AI. The wins that exist come from search, evolved heuristics, or code written by LLMs.
2. **Test whether the agent still plays well when the rules change.** Every Civ-class benchmark (CivRealm, CivBench, CivWorldBench) uses one fixed ruleset. Unciv's rules are data: JSON plus a rule language called "Uniques", with hundreds of community mods. That makes it the natural place to test whether an agent understands strategy or has only memorized one game.

What we ship: an open, headless, seeded environment with an RL API and an LLM text/MCP API, a public leaderboard, and a write-up of the results.

## Why this is open (evidence)

| Claim | Evidence |
|---|---|
| No trained policy beats the built-in AI | The largest Unciv RL effort ([WhoIsJohannes, 250k+ games](https://github.com/WhoIsJohannes/unciv-lab-findings)) plateaued at parity. CivRealm's PPO baselines play myopically. [CivMarshmallow](https://arxiv.org/abs/2610.41264), which trains Qwen3-8B on Freeciv, reports score gains, not a win rate vs the AI. Terra Nova trained no agents |
| That plateau was not a real ceiling | About 768 RL training games per seed, cloned from the built-in AI and kept close to it, smallest model size only, macro decisions only, one fixed opponent, noisy 4-player FFA metric. No search, no self-play league, no learned tactics ([diagnosis](research/option1/stepup-why-plateau.md)) |
| The recipe exists elsewhere | Polytopia: self-play from scratch, a critic that sees the whole board, a fast sim and a small 0.5M-param network won **48–0** against the hardest AI for under $500. Slay the Spire 2 (AlphaDefect): the real headless engine at about 5–10k decisions/s on one GPU beats the top difficulty ([recipes](research/option1/stepup-analog-recipes.md)) |
| Nobody tests rule changes in a 4X | GitHub searches came back empty. The closest work is GVGAI-LLM and Learn2Play (small games), and CivTelescope's judge, which claims to generalize to unseen rules ([notes](research/option1/README.md#ideas-for-making-it-distinct-2026-11-30)) |
| Real-game benchmarks are expensive and closed | CivBench (Civ VI): $31–229 and 2–8 h per game, paid closed game, one connection only, not reproducible |

## Milestones

Each stage has a pass bar and produces something useful even if work stops there.

| Stage | What | Pass bar | Produces |
|---|---|---|---|
| **0. Harness** | Headless Unciv: 1v1 duels, seeded, batched | Measured decisions/sec on this machine; the same seed reproduces the same game | The first fast, reproducible Unciv environment |
| **1. Search beats the AI** | Branch with `GameInfo.clone()` and run rollouts on top of the built-in AI for about 20–50 key decisions per game (city site, tech, war/peace, policy) | Positive 1v1 win rating on fresh maps and nations; ≥ +3 percentage points, holding on held-out seeds | Proof the built-in AI is beatable, and that the earlier plateau was not a limit of the game |
| **2. A learned agent beats the AI** | Expert iteration: distil the search into a policy network, add a league of past versions, then self-play with a whole-board critic | A network playing without search matches stage 1's margin | **The headline result** |
| **3. Rule-shift benchmark** | Score our agent, a small trained LLM strategist and frontier models on base rules, community mods and generated rule changes | Public leaderboard; short games (about 100 turns, small map) at under $5 per LLM game | **The distinctive contribution** |

Metrics: **1v1 duel win rate and rating on fresh seeds**, plus margin measures (turns to victory, score ratio). Avoid 4-player FFA win rate: it has a 25% base rate, kingmaking, and 87% of games end in a science victory.

## Non-goals

- A new game engine or Civ clone. We wrap [Unciv](https://github.com/yairm210/Unciv) (MPL-2.0).
- LLMs controlling every unit (about 54k tokens per turn in Vox Deorum, and no track record).
- Beating humans.
- Being first at "LLMs play Civ via MCP". That is done: [OpenCiv3 on Scale's AgentEnv](https://github.com/earakely-scale/agentenv-openciv-plugin), [civ6-mcp](https://github.com/lmwilki/civ6-mcp), and several Unciv forks.

## Design

```
            ┌──────────── Python ────────────┐
 RL trainer │ Gymnasium / PettingZoo vector env│  OpenEnv / verifiers adapters
 LLM agent  │ text + MCP tool interface        │  leaderboard runner
            └───────────────┬────────────────┘
                            │ gRPC or stdio (one long-lived JVM, N games)
            ┌───────────────┴────────────────┐
            │ Kotlin driver (separate module) │  reset(seed) · step(action) · clone()
            │  obs: per-civ fog view           │  legal-action masks
            └───────────────┬────────────────┘
                            │
                  Unciv core (unmodified where possible)
```

- **Engine:** Unciv runs headless today. `tests/.../OjhBenchmark.kt` boots with `HeadlessFiles` and loops `GameInfo.nextTurn()`. Gameplay code touches the `UncivGame` singleton in only about 20 places, all settings reads. Per-civ fog of war exists (`viewableTiles`, the `view/` classes).
- **Where the work is:** a uniform action layer. Unit actions can be listed via `UnitActions.getUnitActions`; production, tech, policy, diplomacy and trade are direct manager calls that need their own enumerators and masks.
- **Reuse:** [ptezhub/Unciv `agent-host`](https://github.com/ptezhub/Unciv) (an intent kernel plus MCP, MPL) and [WhoIsJohannes' featurizers and control hooks](https://github.com/WhoIsJohannes/unciv-ai-training) already cover parts of the action and observation layers.
- **Rule shifts:** rulesets are Unciv mods (JSON). Generated variants must pass a check that the built-in AI still plays sensibly on them.

Full code read with file and line references: [research/option1/unciv-code.md](research/option1/unciv-code.md).

## Known facts and constraints

| Topic | Fact |
|---|---|
| Speed | **Measured here:** in one JVM on 30 threads, **1,019 turns/s with 2 civs (about 24k 150-turn duels/hour, 41k decision points/s)** and 443 turns/s with 8 civs. One game on one thread: a 250-turn 2-civ game takes 13–21 s ([stage 0 results](research/benchmarks/2026-11-30-stage0-determinism-throughput.md), [single-game baseline](research/benchmarks/2026-11-30-ojh-m5-ultra.md)). Decisions/s with an external policy in the loop are not yet measured |
| Determinism | **Solved for games started from a save.** A save plus a key (the `gameId`) replays byte-identically across copies, processes, threads and run order. This needs a small Unciv patch (2 seeded shuffles, value-based `hashCode` on 4 classes) and the JVM flag `-XX:hashCode=2` ([how](engine/README.md#how-determinism-works)). New-game setup itself is still unseeded |
| Upstream | The maintainer rejected an MCP server PR (#15335) and earlier Python bindings: agent APIs "should live in a fork or a separate repo". His own action/observation redesign (["RFC: Views" #15280](https://github.com/yairm210/Unciv/issues/15280)) is a multi-year effort, so expect churn in the code we bind to |
| Licence | MPL-2.0 is file-level copyleft: modified Unciv files stay MPL. A wrapper in separate files or a separate process can use any licence (not legal advice) |
| Hardware | Apple M5 Ultra, 30 CPU cores, 64-core GPU, 96 GB unified memory, **no CUDA**. Small policy networks train on PyTorch MPS or MLX. LLM RL works locally via [mlx-lm-lora](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora) but is slow (about 17–33 h per 2k GRPO steps, inferred); rented H100s cost about $50–150 for the same run |
| Effort | About 14–26 person-weeks for a solid v1 of the environment; 6–8 for a text-only demo (estimate) |

## Risks

1. **The built-in AI may be near-optimal for macro play** in the base ruleset: war is negative-sum and science dominates. Stage 1 tests this directly, and duels (where war matters) are the place to look.
2. **Throughput.** If Unciv is too slow for self-play at scale, stage 3 of the step-up plan (self-play from scratch) needs a faster engine or rented compute. Stages 1–2 should still work.
3. **Competition.** The Freeciv group (CivHarness/CivMarshmallow) already has branch-and-replay tooling, and Scale contributors are building game envs on AgentEnv. Speed to a first result matters.
4. **Upstream churn** from the Views refactor.

## Getting started

One-time setup (macOS):

```bash
# 1. JDK 21. Homebrew's openjdk@21 is keg-only, so point JAVA_HOME at it (scripts default to it)
brew install openjdk@21
export JAVA_HOME=/opt/homebrew/opt/openjdk@21 PATH=/opt/homebrew/opt/openjdk@21/bin:$PATH

# 2. Unciv at the pinned commit, with rlGame's patches, kept outside this repo
#    (default ~/src/Unciv; override with UNCIV_DIR). The first build takes about 4 min.
scripts/unciv-setup.sh
```

Engine checks (see [engine/README.md](engine/README.md)):

```bash
scripts/engine.sh Determinism --turns 250 --players 4 --size medium --save /tmp/base.json
scripts/engine.sh Throughput  --threads 1,8,16,30 --games-per-thread 2 --turns-per-game 150 --players 2
scripts/ojh-bench.sh 2 250 1     # Unciv's own single-game turn-speed benchmark: players, turns, seed
```

Stage 0 results: [research/benchmarks/2026-11-30-stage0-determinism-throughput.md](research/benchmarks/2026-11-30-stage0-determinism-throughput.md).

**Stage 1 result** ([details](research/stage1/README.md)): the built-in AI plays everything, but rollout search makes the tech and policy choices. In 1v1 duels on 60 fixed starts this won **78/120 games (65%, 95% CI 59–71%)** against the unmodified built-in AI. Random choices over the same decisions won 20%. The held-out half alone came in weaker (57%, CI includes 50%), so a 100+ start run should come next.

```bash
scripts/engine.sh Duel --mode search --starts 30 --max-turns 300 --horizon 20 --rollouts 2   # about 25 min on 30 cores
```

Next (stage 2): distil the search's choices into a policy network that plays without rollouts.

## Repository layout

```
README.md                  this file: goal, plan, constraints
engine/                    Kotlin layer compiled against Unciv via a Gradle init script (see engine/README.md)
patches/                   Unciv patches and the pinned Unciv commit
scripts/
  unciv-setup.sh           clone Unciv at the pinned commit and apply patches
  engine.sh                run an engine entry point (Determinism, Replay, Throughput)
  ojh-bench.sh             Unciv's built-in single-game turn-speed benchmark
research/
  benchmarks/              measured results on this machine
  landscape.md             survey of game RL/LLM environments; whitespace ranking
  coverage.html            coverage heatmap
  board-abstract.md        chess, Go, euros, Diplomacy, frameworks
  card-roguelike.md        Balatro, Slay the Spire, CCGs, roguelikes
  strategy-4x.md           Civ, Polytopia, RTS, tactics, grand strategy
  llm-benchmarks-and-hubs.md  LLM game benchmarks and RL-for-LLM hubs
  deep/                    second-pass gap checks (4X, tactics, cards, packaging)
  option1/
    README.md              is the Unciv env novel? prior art, value, distinctive angles
    step-up.md             how to beat the built-in AI; the step-up ladder
    unciv-code.md          static read of Unciv's source, effort estimate
    unciv-prior-art.md     all 2,209 Unciv forks scanned; maintainer stance
    civ-prior-art.md       non-Unciv Civ-class projects
    value.md               demand signals and scoring
    stepup-*.md            detailed step-up reports
```

## Key references

- **Engine:** [Unciv](https://github.com/yairm210/Unciv) · [RFC: Views #15280](https://github.com/yairm210/Unciv/issues/15280) · [OJH benchmark PR #15698](https://github.com/yairm210/Unciv/pull/15698)
- **Closest prior work:** [unciv-lab-findings](https://github.com/WhoIsJohannes/unciv-lab-findings) · [CivHarness/CivMarshmallow (2610.41264)](https://arxiv.org/abs/2610.41264) · [Compiled Agency (2609.18996)](https://arxiv.org/abs/2609.18996) · [CIVVIS](https://github.com/MartinHalvorson/CIVVIS) · [ptezhub/Unciv agent-host](https://github.com/ptezhub/Unciv)
- **Recipes to copy:** [superhuman-polytopia-bot](https://github.com/kevinz917/superhuman-polytopia-bot) · [AlphaDefect (StS2)](https://github.com/hmty-CHEN/AlphaDefect-Public)
- **LLM Civ benchmarks:** [CivBench Civ VI (2609.02459)](https://arxiv.org/abs/2609.02459) · [CivBench Civ V (2604.07733)](https://arxiv.org/abs/2604.07733) · [Vox Deorum (2512.18564)](https://arxiv.org/abs/2512.18564) · [CivRealm (2401.10568)](https://arxiv.org/abs/2401.10568)

Facts are as of 2026-11-30. Star counts, speeds and claims are sourced in the `research/` files, which mark what was read directly and what is inferred.
