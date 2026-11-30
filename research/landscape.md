# Game sandbox environment landscape (2026-11-30)

This file pulls together four domain scans and a second, deeper pass over the gaps. The detailed catalogs, with roughly 190 rows, sources and empty-search logs, are in:

- [board-abstract.md](board-abstract.md): chess, Go, euros, Diplomacy, plus frameworks such as OpenSpiel, Pgx and TAG
- [card-roguelike.md](card-roguelike.md): Balatro, Slay the Spire, CCGs, poker and mahjong, NetHack
- [strategy-4x.md](strategy-4x.md): Civ, Polytopia, RTS, tactics, colony and grand strategy
- [llm-benchmarks-and-hubs.md](llm-benchmarks-and-hubs.md): LLM game benchmarks, RL-for-LLM environment hubs, and a game-coverage matrix
- [deep/](deep/): the second-pass gap checks, in [4x.md](deep/4x.md), [tactics.md](deep/tactics.md), [cards-euro.md](deep/cards-euro.md) and [packaging.md](deep/packaging.md)

Star counts and last-push dates come from the GitHub API (`gh api`) on 2026-11-30. Some claims come only from arXiv snippets or README text; those are labelled in the detail files.

## 1. What already exists, by the games you named

| Game | Status | Best existing env(s) | What's still missing |
|---|---|---|---|
| **Chess** | **Saturated** | OpenSpiel, PettingZoo, Pgx (JAX, dormant since 2025-03), LightZero; Kaggle Game Arena (LLM leaderboard v2), ChessArena (ACL 2026), llm_chess; chess already used as an RL-with-verifiable-rewards (RLVR) domain for LLMs (arXiv 2507.00726) | Only a fast fog-of-war or Kriegspiel environment with an LLM interface (reconchess has been stale since 2022) |
| **Balatro** | **Covered** | [jackdaw-balatro](https://github.com/TylerFlar/jackdaw-balatro): Rust, claims bit-exact match with 1.0.1o, ~180k steps/s per env, Gymnasium API, MIT, 23★, one maintainer. Real-game routes: [balatrobot](https://github.com/coder/balatrobot) (81★) and [BalatroBench](https://balatrobench.com) | An LLM text interface and an RL-hub adapter on top of jackdaw. Legal grey area: jackdaw ports the game's Lua code |
| **Polytopia** | **Covered (late 2026)** | [polybots-engine](https://github.com/polybots-dev/polybots-engine): all tribes, 0.5–1M decisions/s, replays 1,097 recorded games exactly, Apache-2.0, 2★. [superhuman-polytopia-bot](https://github.com/kevinz917/superhuman-polytopia-bot): Rust, Bardur tribe only, plus Polytopia Bench, 40★. Also PolyEnv, bengreff/polytopia (needs a game copy), tribes-rl, and QMUL Tribes (stale). LLM side: [polytopia-bench](https://github.com/chaber15/polytopia-bench) on the real game | A standard Gym/PettingZoo wrapper with a text/LLM interface and a public leaderboard. All engines are unofficial and carry Midjiwan disclaimers |
| **Civilization** | **Partly covered: the biggest gap among your four** | RL: [Terra Nova](https://github.com/trevormcinroe/terra_nova) (JAX, "inspired by" Civ V with simplified rules, 28★, idle since 2025-11) and [CivRealm](https://github.com/bigai-ai/civrealm) (real Freeciv rules, but runs on a Docker web server, slow, stale since 2024-09). LLM: [civ6-mcp/CivBench](https://github.com/lmwilki/civ6-mcp) (252★), CivBench V and Vox Deorum (all need the paid game), CivAgent (Unciv diplomacy) | **No faithful, fast, headless, maintained Civ-class env.** [Unciv](https://github.com/yairm210/Unciv) (MPL-2.0, 11.7k★) can already run batch AI-vs-AI games (a third party ran 250k), but has no gym |

## 2. Saturated elsewhere: avoid

- Go, shogi, backgammon, Othello, Hex and Connect-4 (OpenSpiel, Pgx).
- Poker, mahjong and Dou Dizhu (RLCard, now unmaintained; PokerKit, Mortal, DouZero).
- Hanabi, which is in four or more places.
- Diplomacy, which appears in five benches.
- Pokémon battling (poke-env, PokéAgent at NeurIPS 2025).
- Slay the Spire 1 and 2 (sts_lightspeed, spire-mentor, SpireBench, SpireClimb).
- NetHack and Crafter/Craftax.
- Factorio (FLE, FactorioGym, Factoriax).
- Hearthstone Battlegrounds ([AutoTavern](https://github.com/MCG-NJU/AutoTavern): a faithful simulator plus a 960-task benchmark, 321★).
- Generals.io: a superhuman agent was published in 2026.
- Football management (FM-Bench, FromPitch2Board).
- Puzzle games. Sokoban, 2048, Sudoku, Wordle and Minesweeper each appear in four to seven RL-for-LLM hubs.

## 3. Structural findings

1. **Benchmarks for real strategy games almost all drive the paid commercial game.** That includes Civ V/VI, Polytopia, Balatro, Slay the Spire, Factorio, RimWorld and Orak. They run tens of games, not millions. Fast, faithful simulators exist only for Balatro, StS2, Polytopia and HS Battlegrounds.
2. **RL-for-LLM hubs contain only puzzles and simple classics.** This covers verifiers/Prime, OpenEnv, GEM, RAGEN, Reasoning Gym, Enigmata, ART and Atropos (which is archived). None of the games you named appears in any hub. The longest-horizon environments there are Diplomacy, TextWorld and BALROG.
3. **The canonical environments are aging.** Pgx has been dormant since 2025-03; RLCard since 2024-06; PySC2 and SMAC since 2024; Neural MMO since 2024-08. Hanabi LE, MiniHack, Polygames and Cicero are archived. Many surveys still point at these.

## 4. Whitespace: games without a usable env

The ranking below is my judgement, combining value for RL and LLM research, how empty the space is, and how legally shippable an env would be. The second pass ran at least six more queries per gap. It closed several gaps in part, so the table is split into games that are still open and games that are now partly covered.

### Still open after the second pass

| # | Opportunity | Why it's interesting | What exists (and why it falls short) | Build path / IP |
|---|---|---|---|---|
| 1 | **Faithful headless Civ-class 4X** | Hundreds of turns, fog of war, combinatorial actions, 2–8 players, diplomacy | Terra Nova (simplified, stale), CivRealm (slow, stale), LLM benches on the paid game. Second-pass leads: Unciv's in-tree batch-simulation code `Simulation.kt` (needs the game's global state, no Python or gym layer); a fork PR adding an `aiExperiment` task (fork only); [ptezhub/Unciv](https://github.com/ptezhub/Unciv) (an MCP agent host, 0★); [CIVVIS](https://github.com/MartinHalvorson/CIVVIS) (a work-in-progress Civ VI simulator, 16★); Freeciv LLM/MCP layers ([freeciv-llm](https://github.com/taso-labs/freeciv-llm), 12★) | Wrap **Unciv** (MPL-2.0) or **Freeciv** (GPL-2.0) as a vectorized environment with both tensor and text/MCP interfaces. Both licenses allow shipping it |
| 2 | **FreeOrion (space 4X, Master of Orion-like)** | Long horizon, economy plus research plus war, N players | Open game (1,069★, active) that already has a typed Python AI API with tests. **Every RL, LLM and gym query came back empty.** Open Master of Orion remakes exist too (1oom, 116★; openorion2), with no env | The lowest-IP-risk 4X available: the code is GPL and the assets are free. Check the COPYING file, because the GitHub API reports no licence |
| 3 | **Paradox-style grand strategy** (EU, CK, HoI, Stellaris, Victoria; also Old World, Humankind, Endless Legend, Age of Wonders) | Longest horizons, many actors, heavy diplomacy | Only LLM advisors, NPC mods and MCP tools that run on the paid real-time game, plus a computer-vision HoI4 agent (26★). Original "grand-strategy-lite" LLM arenas are appearing (agent-wars, 5★; pax-agentica, 1★), but none is a gym | Closed games, so this needs an original design |
| 4 | **Into the Breach-style puzzle tactics** | Deterministic play, telegraphed enemy moves, perfect information plus a roguelite campaign layer. Suits both search and LLM reasoning | Solvers and a bot that plays the real game through computer vision and a Lua bridge. **No gym, RL benchmark or LLM eval.** Fights in Tight Spaces and Tactical Breach Wizards: nothing | Clone the mechanics; Subset Games owns the content |
| 5 | **Small Balatro-like roguelites** (Monster Train, Peglin, Wildfrost, Cobalt Core, Slice & Dice, Dicey Dungeons, Ballionaire, Backpack Hero) | Compact, run-based, stochastic synergy-building; Balatro's appeal without its crowding | Mod frameworks only. The single-game agents are an Inscryption PPO agent (Kaycee's Mod only) and a Luck be a Landlord project abandoned on 2026-11-11 | Mechanics clones are easy |

### Partly covered after the second pass (no longer empty)

All of these have at most 19 stars and are mostly single-author; several have no licence. A standard, licensed, maintained env is still missing for each.

| Game | New finds | Still missing |
|---|---|---|
| **Advance Wars** | [carsonhu/awbw-ai](https://github.com/carsonhu/awbw-ai): Rust AWBW engine with an RL env. Its README claims 99.98% rule agreement and 43k steps/s; unverified, and the repo has **no licence**. [libaw](https://github.com/collinjackson/libaw) and [libaw-arena](https://github.com/collinjackson/libaw-arena): Apache-2.0 rules engine and bot arena. [reinforce-tactics](https://github.com/kuds/reinforce-tactics): Gymnasium AW-style game with LLM bots, 17★ | A licensed, standard gym with an LLM interface; Wargroove (nothing found) |
| **Battle for Wesnoth** | [momom2/Wesnoth-AI](https://github.com/momom2/Wesnoth-AI): its README claims a pure-Python simulator about 1000× faster than the game, plus behaviour cloning and self-play. No licence. [t66sun/wesnothLearning](https://github.com/t66sun/wesnothLearning): MIT, real-engine RL. The official replay archive holds about 17k games a month | A licensed gym API, an LLM interface, and a packaged replay dataset |
| **Twilight Struggle** | [DeepStruggle](https://github.com/mihaild/DeepStruggle): MIT, C++ engine with RL self-play and a leaderboard. struggler now includes an LLM bot | A gym API. Labyrinth and 1989 remain empty |
| **Terraforming Mars** | [tm-ai](https://github.com/rusliksu/tm-ai): an LLM player that drives the TypeScript server, 0★. [tfm-with-bots](https://github.com/niels32167/tfm-with-bots): Rust engine with about 260 cards and self-play | An RL env covering the full card pool |
| **Magic: The Gathering** | [arcana](https://github.com/levineuwirth/arcana): MIT Rust rules engine built "as a substrate for RL research"; its README claims 20,590 cards. [mtg-bench](https://github.com/zachmay/mtg-bench): full-game LLM benchmark on Forge (cube draft plus best-of-3 matches), 0★ | A gym or LLM API on arcana; a maintained leaderboard |

Also partly covered, from the first pass:
- Ticket to Ride, Root and Risk: student or hobby engines only.
- Lorcana: an open TypeScript engine (tcg-engines, 47★), but no benchmark. Netrunner and Flesh and Blood now also have engines, and Netrunner has an LLM MCP harness.
- The HoMM3 strategic map: vcmi-gym covers combat only.
- RimWorld: RLE, 9★.
- Dwarf Fortress: MCP tools only.

New niche entries from the second pass: [TowerMind](https://github.com/tb6147877/TowerMind) (tower defence for LLM agents, 16★), [hexfolk](https://github.com/federicolucca/hexfolk) (a minimal browser 4X used in arXiv 2611.28713), DungeonBench (D&D combat, arXiv 2607.29577) and [When Agents Rule](https://github.com/asp67/when-agents-rule) (a browser RTS testbed for LLMs, 29★).

## 5. Cross-cutting gap: packaging

The second pass cloned the fast simulators and grepped them. Results:

| Simulator | LLM text / MCP layer | RL-for-LLM hub adapter | Public leaderboard |
|---|---|---|---|
| jackdaw-balatro | none | none | yes ([Jackdaw Arena](https://arena.tylerflar.com)) |
| polybots-engine | none | none | none |
| superhuman-polytopia-bot | bots written by LLMs, not LLMs playing | none | yes, for those bots |
| spire-mentor (StS2) | yes, 35 MCP tools | none | code only, no live board |
| AutoTavern | yes, in-repo tool harness | none | no hosted board |
| Terra Nova (Civ-lite) | none | none | none |

**None of them has an adapter for OpenEnv, verifiers/Prime or GEM.** Neither hub's listing contains Balatro, Polytopia, Slay the Spire, Civ or tactics games (OpenEnv was checked in full; Prime's listing only in part). That adapter layer is the cleanest unclaimed piece; the LLM and leaderboard layers already exist for some of these games.

## 6. Recommendation

Closest to chess, Balatro, Polytopia and Civ, and still unbuilt after the second pass: **#1, a faithful headless Civ-class env on Unciv**, with **#2 FreeOrion** as the lower-IP-risk alternative. Each would ship both an RL tensor API and an LLM text/MCP API, plus OpenEnv and verifiers adapters. The second pass found that Unciv already has an in-tree batch-simulation loop (`Simulation.kt`), which cuts the engine work down to a driver plus bindings. If a smaller first step is wanted, **#4 (Into the Breach-like)** or **#5 (Balatro-like roguelite)** are compact enough to build as original-IP games with exact, fast simulators from day one. Advance Wars, Wesnoth, Twilight Struggle, Terraforming Mars and MTG are no longer empty, though each still lacks a standard, licensed env.

**Update after a focused check of Option 1:** see [option1/README.md](option1/README.md). Nobody has built the whole package, but about 10 Unciv forks from 2026 each cover part of it. An OpenCiv3 (Civ III clone) environment on Scale's AgentEnv already does "LLMs play Civ via MCP, OpenEnv-compatible", and the Unciv maintainer refuses to host an agent API. The gap that remains is narrower: fast, seeded, multi-game RL plus a cheap, reproducible, multi-agent leaderboard on rules faithful to Civ V.
