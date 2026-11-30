# Option 1 verdict: a headless Civ-class environment on Unciv (2026-11-30)

Detail reports in this folder:
- [unciv-prior-art.md](unciv-prior-art.md): all 2,209 Unciv forks were scanned, plus maintainer statements.
- [civ-prior-art.md](civ-prior-art.md): Civ-class projects that don't use Unciv.
- [value.md](value.md): demand signals from papers, community traction, and a score for the idea.
- [unciv-code.md](unciv-code.md): a static read of Unciv's source, with an effort estimate.

## Bottom line

**Nobody has built the whole thing, but the space is crowded with fragments, and the "LLMs play Civ" angle is taken.** The part still open is narrower than the original pitch: a *fast, seeded, multi-game RL environment* on open rules that are faithful to Civ V, plus a *cheap, reproducible, multi-agent leaderboard*. That is a real gap with documented demand. It is not a wide-open greenfield.

## What already exists

| Piece of Option 1 | Already done by | Gap left |
|---|---|---|
| LLM plays a Civ clone through MCP, graded, OpenEnv-compatible | [agentenv-openciv-plugin](https://github.com/earakely-scale/agentenv-openciv-plugin) (OpenCiv3, a Civ III clone, on Scale's AgentEnv). It is polished: 9-model frontier tasks, a Twitch show-match. By a Scale employee (inferred), who also built Warcraft III and 0 A.D. plugins | Slow (50 turns took 16 min), no vectorized RL, no leaderboard, Civ III rules |
| Headless Unciv game with an HTTP/MCP agent API | [ptezhub/Unciv `agent-host`](https://github.com/ptezhub/Unciv): one game per process, an intent validator, an interface conformance suite. Upstream PR #15335 (a 29-tool MCP server) was **rejected** | No parallel games, no reward, no Gym/PettingZoo, no hub adapter |
| RL on Unciv at scale | WhoIsJohannes `unciv-ai-training`: featurizers, behaviour cloning plus PPO, a hex-GNN policy, **250k+ games**. Result: RL **could not beat the built-in AI** except +3.1 points on city production | No standard env API, no packaging |
| PettingZoo env on Unciv | [ttronas/unciv-rl](https://github.com/ttronas/unciv-rl): AEC env over REST, idle 7 months | Slow (one REST call per step), stale |
| Prime verifiers adapter on Unciv | [HumanDotPy/UncivEnv](https://github.com/HumanDotPy/UncivEnv): a scaffold whose engine bridge is marked "not yet implemented" | Abandoned after 1 commit |
| LLM-vs-human product on Unciv | [varchasgopalaswamy/unciv-ai](https://github.com/varchasgopalaswamy/unciv-ai): its Show HN got 2 points and 0 comments | Not an env or benchmark |
| Fast Civ-like RL | Terra Nova (JAX, simplified rules, idle 12 months); [CIVVIS](https://github.com/MartinHalvorson/CIVVIS) (a very active Rust remake of Civ VI rules, no env API yet) | Terra Nova is not Civ V-faithful; CIVVIS could add a gym at any time |
| Real-game LLM benches | civ6-mcp/CivBench (252★, Civ VI), CivBench V, Vox Deorum, civ5-headless | Paid closed game, $31–229 and 2–8 h per game, one connection only, not reproducible |

## Facts that matter

1. **Throughput is good enough for macro-level RL and cheap evaluation, not for JAX-scale training.**
   - Unciv headless with all-AI civs: **~310 turns/min with 35 civs on 1,261 tiles**, and ~137 turns/min with 63 civs (M1 Pro, [PR #15698](https://github.com/yairm210/Unciv/pull/15698), obs).
   - A 1v1 AI duel takes about 12–16 s ([gaen3erich fork PR #3](https://github.com/gaen3erich/Unciv/pull/3), obs).
   - On a 30-core machine that is roughly thousands of games per hour (inference).
   - For comparison, FreeOrion turns are about 7× slower than Unciv's in the same benchmark (score 310 vs Unciv's 2,127, [OJH](https://github.com/Pr1nted/objective-judge-horizon)).
2. **The maintainer won't host it.** yairm210 rejected the MCP-server PR ("should live in a fork or a separate repo") and a 2021 proposal for Python bindings. He is building his own action/observation boundary ("RFC: Views", #15280), which he expects to take years. The env must be an external wrapper or a fork that tracks a moving core.
3. **The engine side is feasible.**
   - `OjhBenchmark.kt` already boots headless and loops `nextTurn()`.
   - Gameplay depends on the `UncivGame` singleton in only about 20 places, all settings reads.
   - Per-civ fog of war exists.
   - The missing piece is a uniform action layer for production, tech, policy, diplomacy and trade.
   - Estimated effort: about 14–26 person-weeks for a solid v1, or 6–8 for a text-only demo.
   - Determinism is unproven: seeds default to wall-clock time, and there are 22 raw RNG sites.
4. **Demand is documented, but community appeal is weak.**
   - The CivBench papers name the exact gaps: cost, a closed game, a single connection, no reproducibility, no leaderboard.
   - Attention goes to the *real* Civ VI with a good story (civ6-mcp 252★).
   - Unciv-based agent projects get roughly zero traction.
5. **Naming.** The Unciv README asks forks not to use the "Civilization" name.

## Is it a cool idea?

Yes for research, with two caveats. Scores from [value.md](value.md):

| Criterion | Score (1–5) |
|---|---|
| Novelty | 3 |
| Research value | 4 |
| Community appeal | 2 |
| Feasibility | 4 |
| Risk | moderate |

**Arguments for:**
- No open, faithful, reproducible, multi-agent Civ V-rules environment with published throughput exists.
- "RL can't beat the built-in AI even after 250k games" is a selling point: it makes this a *hard* benchmark, not a solved one.

**Arguments against:**
- The LLM-plays-Civ demo is already done twice: OpenCiv3/AgentEnv, and the ptezhub and benedikt90 Unciv MCP hosts.
- Pure-RL researchers prefer JAX speed.
- Scale's AgentEnv contributors look like they are building out a set of game envs, and Unciv would be a natural next one for them.

## If you build it, what makes it stand out

1. **Lead with the benchmark, not the infrastructure.** Short games (about 100 turns, small map) at under $5 per LLM game. Seeded and reproducible. True multi-agent play: LLM vs LLM vs the built-in AI. A public leaderboard. Measured throughput.
2. **Reuse the fragments, don't start over.** ptezhub's MPL `agent-host` (intent kernel, MCP, conformance tests) and WhoIsJohannes' featurizers and control hooks cover much of the hardest part, the action/observation layer.
3. **Ship one vectorized server** that hosts N games per JVM, with Gymnasium/PettingZoo, OpenEnv and verifiers fronts on top.
4. **Use an original name.**

## Ideas for making it distinct (2026-11-30)

Checked against the prior art. GitHub searches for these angles returned nothing; nearby work is listed under each.

1. **Rule-shift 4X (the top pick).** Train or prompt agents on the base ruleset, then test them on rulesets they have never seen. Unciv's rules are JSON plus a "Uniques" rule language, there are hundreds of community mods, and mutations can be generated procedurally.
   - Nearby work: GVGAI-LLM (2D arcade games), Learn2Play Bench (small text games), and Orak's intra-game generalization. None of these does it in a 4X game.
   - The Civ-class benches (CivRealm, CivBench, CivWorldBench) each use one fixed ruleset.
2. **Verifiable scenario tasks.** Seed short tasks from mid-game states taken from self-play games and score them by rollout. These are cheap and plug into the RL-for-LLM hubs.
   - Nearby work: CivHarness (arXiv 2610.41264) already branches and replays Freeciv states to compute rewards, and CivWorldBench and ForecastBench-Sim cover forecasting. So this angle is not unique on its own; it is the delivery format for #1.
3. **Exploit and balance finding for community mods.** Agents search mods for dominant strategies, which is useful to Unciv's modders. Nearby work: RuleSmith (arXiv 2602.06232) balances games with LLM agents, but not in a 4X game or as a service.
4. **Upstreamable AI-improvement benchmark.** Coding agents edit Unciv's built-in AI and are scored by paired-seed self-play. The maintainer has merged AI fixes before (#15240). Nearby work: Compiled Agency (arXiv 2609.18996), and Polytopia Bench, where models write bots.
5. **Binding-treaty diplomacy.** Treaties made in natural language compile to enforceable in-game trades, and the benchmark scores promise-keeping and betrayal. Nearby work: CivAgent (diplomacy chat) and AI_Diplomacy, neither of which has a 4X economy underneath.

## Has anyone trained a small model to play Civ? (2026-11-30)

Yes, in three ways, all partial:

| Kind of model | Who | Result |
|---|---|---|
| Small neural policy, about 250k parameters (hex-GNN, imitation plus PPO) | [WhoIsJohannes on Unciv](https://github.com/WhoIsJohannes/unciv-lab-findings), 250k+ games | Matched the built-in AI but could not beat it ("a broad plateau that direct RL could not climb off"). Every learner became about 10× more war-averse than the built-in AI. The only gain was +3.1 percentage points on city production |
| Small RL policies (tensor PPO) | [CivRealm](https://arxiv.org/abs/2401.10568) baselines on Freeciv; Terra Nova's JAX baseline | Myopic strategies, per the CivRealm paper; mostly evaluated on mini-games |
| Small fine-tuned LLM, Qwen2.5-7B | [CivHarness / CivTelescope / CivMarshmallow (arXiv 2610.41264, 2026-10-30)](https://arxiv.org/abs/2610.41264) on Freeciv | A 7B judge model, trained from branch-and-replay outcomes, that predicts which game position is better. It is used as the dense reward for training a gameplay agent over 120-turn games. The authors say it "generalizes to... unseen rules" |

**Not found:** a small LLM trained end to end with RL (GRPO/PPO on game outcomes) on an open Civ V-rules engine, then compared with the built-in AI and frontier models. GitHub searches for civilization/freeciv/unciv combined with grpo, qwen, fine-tune or self-play returned nothing relevant.

**Effect on the rule-shift idea:** CivTelescope's claim of generalizing to unseen rules is the closest prior art. It is a judge model on Freeciv, not a benchmark of agents across rulesets.
