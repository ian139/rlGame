# Deep tactics: gaps #3 (Advance Wars), #4 (Into the Breach-like), #5 (Battle for Wesnoth), plus XCOM and Fire Emblem

Date of check: 2026-11-30. Labels: **obs** = seen in this session's tool output (gh API metadata, README excerpt, or search excerpt); **inferred** = my reading; **unverified** = named in output but not checked, or the output was elided. Where the tool output was elided, I say so and give no number.
★ / last push / license come from `gh api` repo metadata (obs) unless marked otherwise. "Last push" is a proxy for last commit. Some repo searches were rate-limited; I retried them after the quota reset, and the retry results are in Queries run.

## New finds

| Gap | Project (URL) | What it is | ★ / last push / license | Does it close the gap? |
|---|---|---|---|---|
| 3 | [collinjackson/libaw-arena](https://github.com/collinjackson/libaw-arena) | Bot-vs-bot Advance Wars-style arena. Bots are sandboxed WASM, games are verifiable, runs on GitHub Actions (description, obs) | 2★ / pushed 2026-11-30 / Apache-2.0 (created 2026-11-15) | **Partially.** Tournament infrastructure for bots. No Gym/PettingZoo or LLM adapter seen. |
| 3 | [collinjackson/libaw](https://github.com/collinjackson/libaw) | "Rules engine and agent harness for Advance Wars By Web-compatible games" (description, obs). Docs cite an HTTP bot contract (`docs/eval-harness/CONTRACT.md`) and a spectator page; the `unit_by_unit_bot` example and `CONTRACT.md` were seen in a README excerpt (obs) | 1★ / pushed 2026-11-30 / Apache-2.0 | **Partially.** Bot API for AWBW-compatible games. Not a Gym wrapper. LLM support not verified. |
| 3 | [carsonhu/awbw-ai](https://github.com/carsonhu/awbw-ai) | Rust rules engine for Advance Wars By Web, built to run RL self-play. README excerpt (obs, read in part) claims: 99.979% rule agreement over 127 real games (108 reproduced move-for-move), fog agreement 99.39% over 6,035 tile judgements, 43k env-steps/s/core, a 7-phase curriculum in `run_training.py`, and a batched Environment layer (`BattleEnv`, `TacticalGridEnv`, `Arena`) | 3★ / pushed 2026-10-17 / **no license detected** | **Largely yes for an RL env**, if the README numbers hold. The numbers are README claims, **unverified**. No license means reuse is unclear. |
| 3 | [kuds/reinforce-tactics](https://github.com/kuds/reinforce-tactics) | Pygame + Gymnasium turn-based tactics game. README excerpt (obs) lists: HQ capture wins, structures, fog of war, rule-based bots (Easy/Medium/Hard), LLM bots (GPT, Claude, Gemini) via an `[llm]` extra, and Gymnasium/PettingZoo/SB3 dependencies | 17★ / pushed 2026-11-28 / Apache-2.0 (created 2025-10-24) | **Partially, and it is the closest match to "AW-style env with an LLM bot API."** It is a custom ruleset, not AWBW. Whether it models unit economy or CO rules was not checked. |
| 3 | [Matrix9494/vita-rl](https://github.com/Matrix9494/vita-rl) | "Advance Wars-style simulator with a PettingZoo-style API" (description, obs) | **unverified** (metadata not fetched) | **Partially** by description. Contents not read. |
| 3 | [hevol-awbw/awbw-sim-greedy](https://github.com/hevol-awbw/awbw-sim-greedy) | "GreedyBot from the awbw_sim AWBW engine, as a libaw-arena bot" (description, obs) | 0★ / pushed 2026-11-18 / MIT | **Partially.** Baseline bot. The `awbw_sim` engine was not found as its own repo. |
| 3 | [DeamonHunter/AWBW-Replay-Player](https://github.com/DeamonHunter/AWBW-Replay-Player) | Advance Wars By Web replay player (description, obs) | 47★ / pushed 2025-12-31 / MIT | **No** for env. Replay tooling only. |
| 3 | Tactics Gamer AWBW Replay Archive (archive.awbw.tacticsgamer.com) | Unofficial replay archive for Advance Wars By Web. Games that ended 2021-12-06 or later are available, except matches saved only on the AWBW Discord (search excerpt, read in part) | n/a (website) | **Partially.** Replay source, but no packaged, licensed dataset on HF, Kaggle or Zenodo was found. |
| 3 | [ctomni231/cwtactics](https://github.com/ctomni231/cwtactics); [Robosturm/Commander_Wars](https://github.com/Robosturm/Commander_Wars); [WarsWorld/WarsWorld](https://github.com/WarsWorld/WarsWorld) | Open Advance Wars clones (descriptions, obs) | cwtactics 78★ / 2026-11-28 / MPL-2.0; Commander_Wars 308★ / 2026-11-18 / LGPL-3.0; WarsWorld 139★ / 2025-09-23 / AGPL-3.0 | **No** for AI APIs. No external bot or env interface was seen in these. |
| 3 | [Aleexm/awbw_bot](https://github.com/Aleexm/awbw_bot); [TorMechia/infiniteawdr](https://github.com/TorMechia/infiniteawdr) | Small AI experiments: "AI for Advance Wars By Web"; "infinite emulated AI games for Advance Wars: Days of Ruin" (descriptions, obs) | 4★ / 2024-10-13 / none; 1★ / 2025-10-25 / none | **No**, dormant and unread. |
| 4 | [ancientastronauttheorist/into-the-breach-solver](https://github.com/ancientastronauttheorist/into-the-breach-solver) | "Into the Breach Achievement Bot": computer-vision bot that plays the real game (description and README excerpt, obs). README excerpt says it earned all 70 achievements, with Lua bridge and Rust solver | 1★ / pushed 2026-10-20 / none | **Partially.** A live bot for the real game, not an RL env, API or benchmark. |
| 4 | [WielkiZielonyMelon/itbs](https://github.com/WielkiZielonyMelon/itbs) | Into the Breach solver (description, obs) | 1★ / pushed 2026-04-13 / none | **Partially.** Solver only. |
| 4 | [seanstephenson/breach](https://github.com/seanstephenson/breach) | "AI solver for the game Into the Breach" (description, obs) | 1★ / pushed 2019-07-24 / none | **Partially.** Dormant. |
| 4 | [chernysh-denis/puzzle-genome-atlas-corpus](https://github.com/chernysh-denis/puzzle-genome-atlas-corpus) | Tactical Breach Wizards knowledge corpus. A search excerpt says it includes an exact draft-state consequence simulation ("Foresee") (obs, read in part) | 0★ / pushed 2026-11-30 / MIT | **Partially.** Analysis corpus. The simulator claim is **unverified** beyond the excerpt. |
| 4 | [ychalier/hoplite](https://github.com/ychalier/hoplite) | "An attempt at making a basic AI for the Hoplite Android game." Uses MonkeyRunner and ADB, with screen capture and vision (README excerpt, obs, read in part) | 12★ / pushed 2024-04-21 / none | **Partially.** Screen-driven bot for a mobile game, dormant. Not an env. Whether this is the same game as the Hoplite roguelike was not confirmed. |
| 4 | [spaceloner90/shogun-showdown-autoplay](https://github.com/spaceloner90/shogun-showdown-autoplay) | Shogun Showdown autoplay solver (description, obs) | 0★ / pushed 2026-11-10 / none | **Partially.** Solver, not an env. |
| 4 | [Atenrev/tactics_battle_gym](https://github.com/Atenrev/tactics_battle_gym) | Pygame tactics sim. The README lists "Implement Reinforcement Learning strategy for UnitPlayer" as an unchecked TODO (README excerpt, obs) | 1★ / pushed 2024-06-19 / MIT | **No.** Not ITB-like, and the RL part is unimplemented. |
| 4 | Fights in Tight Spaces and Tactical Breach Wizards: searches returned mods, cheat-engine threads and randomizer-style results (output elided) | none with AI or sim confirmed | unverified | **No env found.** |
| 5 | [momom2/Wesnoth-AI](https://github.com/momom2/Wesnoth-AI) | RL AI for Battle for Wesnoth 1.18.x, warm-started by behavior cloning of human replays, then self-play. README excerpt (obs, read in part) says the simulator is the production training path, runs without Wesnoth installed, and that checkpoints and the replay corpus are on Hugging Face. Repo contains `tools/wesnoth_sim.py`, which the search excerpt describes as a pure-Python reimplementation (~1000× faster, bit-exact for combat; claims **unverified**) | 1★ / pushed 2026-11-30 / **none** | **Largely yes for an RL sim**, subject to license. No LLM interface seen. No packaged Gym API seen. |
| 5 | [t66sun/wesnothLearning](https://github.com/t66sun/wesnothLearning) | RL for Wesnoth 1.18.8 with three models: `duel`, `ffa4`, `team2v2`. Python/PyTorch with the native game plus a Rust component. README excerpt (obs, read in part) mentions a vendored WesnothArena native v2 SDK with a "read-only parent" and a replay-fetch utility | 0★ / pushed 2026-11-30 / MIT | **Partially.** Real-engine RL pipeline. The WesnothArena SDK is vendored from a parent project; no public copy was found. |
| 5 | [DStelter94/ARLinBfW](https://github.com/DStelter94/ARLinBfW) | OpenAI Gym-like environment for Battle for Wesnoth via a Lua addon and external Python control. Has a Dockerfile (search excerpt, obs) | stars/push **unverified** | **Partially.** Age and maintenance **unverified**. |
| 5 | [VKON/wesv1](https://github.com/VKON/wesv1) | Trained Wesnoth ladder-game corpus. Search excerpt says it covers about 20k ladder games (unverified) | pushed 2019-01-13 / none (obs); stars unverified | **Partially.** Replay corpus, not verified. |
| 5 | Official replay archive, replays.wesnoth.org | Search excerpt: the December 2024 monthly pull has 16,871 files (1.10 GiB), 16,681 parsed, 190 malformed (obs, excerpt) | official | **Partially.** A usable replay source. No packaged, licensed Wesnoth replay dataset on HF was found. |
| 5 | Wesnoth official headless AI mode | Official wiki excerpt (obs): "A Python API for AI development also existed for a while. It was removed for security reasons." Headless `--nogui` AI-vs-AI was not re-run here (prior knowledge) | official | **Partially.** Headless play is possible. No Python API. |
| XCOM | [vkozlovskyi/OpenXcom](https://github.com/vkozlovskyi/OpenXcom) | OpenXcom fork. A search result lists a `feature/ai-bridge` branch (2026-06-24 commit line seen, unverified) | 0★ / pushed 2026-04-24 / GPL-3.0 (obs) | **Partially.** The branch is unverified. No gym wrapper or benchmark found. |
| FE | [dariacoccia/tactical-enemy-agents](https://github.com/dariacoccia/tactical-enemy-agents) | Tactical enemy AI with "Maskable PPO vs Dueling Double DQN with FiLM conditioning" (search excerpt, obs, read in part). Repo description is for a Fire Emblem-style tactics game | 0★ / pushed 2026-11-29 / none | **Partially.** Recent. Not the real Fire Emblem rules. |
| FE | arXiv 2512.11902, "Mirror Mode in Fire Emblem" | Unity-based simplified Fire Emblem Heroes with Standard and Mirror modes. BC, GAIL and PPO agents (arXiv excerpt, read in part) | n/a; code **unverified** | **Partially.** Paper; code availability unverified. |
| FE | [aaronfrederick/Fire-Emblem-AI](https://github.com/aaronfrederick/Fire-Emblem-AI) | Fire Emblem AI for the 2003 GBA game (description, obs) | 17★ / pushed 2019-05-07 / none | **Partially.** Dormant, one old title. |
| FE | [jkcarney/pyre-emblem](https://github.com/jkcarney/pyre-emblem) | "A multi-agent AI system that uses reinforcement learning and search heuristics to play Fire Emblem." Class project (description, obs) | 5★ / pushed 2022-05-10 / none | **Partially.** Dormant. |
| FE | [blank519/fire-emblem-rl](https://github.com/blank519/fire-emblem-rl); [Felipinaa/Fire-Emblem-AI-Project](https://github.com/Felipinaa/Fire-Emblem-AI-Project) | Fire Emblem RL project and AI project (metadata obs; contents unread) | 1★ / pushed 2026-10-30 / none; 2★ / pushed 2025-09-22 / none | **Partially.** Prototypes. |
| FE | PufferLib "Tactics" (RLJ 2025, arXiv-style excerpt, read in part) | CRPG-style 2D combat sim based on Fire Emblem and Dofus. The paper says it is the only suite environment not yet done | n/a | **Partially.** |
| adjacent | [Panopticon-AI-team/panopticon](https://github.com/Panopticon-AI-team/panopticon) | "Wargaming platform compatible with reinforcement learning agents" (README excerpt, obs) | 125★ / pushed 2025-09-09 / Apache-2.0 | Not AW/ITB/Wesnoth. Listed as an adjacent wargame platform. |

Name collisions and rejections: `0xwi11iam/breachbench` was not seen in this session's output and is not listed. XCOM searches were dominated by off-target results (Airflow XCom).

## Verdicts

**Gap #3 (Advance Wars / AWBW / Wargroove): PARTIALLY CLOSED, materially.** The gap is no longer empty. Seen in this session: an AWBW-compatible rules engine with a bot harness and a public bot arena (libaw, libaw-arena, Apache-2.0, pushed 2026-11-30); a Rust AWBW engine with an RL env (carsonhu/awbw-ai, README numbers unverified, no license); a Gymnasium AW-style game with LLM bots (kuds/reinforce-tactics, 17★, Apache-2.0); and an AW-style PettingZoo-API sim (vita-rl, description only). Still open: Wargroove (`gh search "wargroove ai"` returned 0 total, obs; no other Wargroove AI result was seen), a packaged AWBW replay dataset (only archive sites and recorder tools seen), and a verified LLM text or MCP interface on AWBW itself.

**Gap #4 (Into the Breach-style puzzle tactics): PARTIALLY CLOSED.** Solvers and a live achievement bot for Into the Breach exist (ancientastronauttheorist, WielkiZielonyMelon, seanstephenson). Tactical Breach Wizards has an analysis corpus with a simulator claim (chernysh-denis, unverified). Hoplite has a screen-driven Android bot (ychalier). Shogun Showdown has a solver (spaceloner90). Still open: no Gymnasium/PettingZoo env, no RL benchmark, no LLM evaluation for ITB. Fights in Tight Spaces and Tactical Breach Wizards: **STILL OPEN** for an env. Searches returned mods and randomizers only.

**Gap #5 (Battle for Wesnoth RL / headless / replays): PARTIALLY CLOSED, the most-closed gap for RL.** momom2/Wesnoth-AI (README excerpt: pure-Python simulator, behavior cloning from replays, self-play, HF checkpoints) and t66sun/wesnothLearning (real-engine 1.18.8 pipeline) were both pushed 2026-11-30. The official replay archive exists (16,871 files for December 2024). Still open: a licensed Gym/PettingZoo API (momom2 has no license; no packaged API seen), an LLM interface, and a licensed Wesnoth replay dataset on HF. The official Python AI API was removed (wiki excerpt).

**XCOM / OpenXcom: PARTIALLY CLOSED, weakly.** vkozlovskyi/OpenXcom has a `feature/ai-bridge` branch per a search result (unverified). No gym wrapper or benchmark was found. The branch's contents were not read.

**Fire Emblem AI env: PARTIALLY CLOSED, prototypes only.** dariacoccia/tactical-enemy-agents (pushed 2026-11-29, no license) is recent. The Mirror Mode paper (arXiv 2512.11902) has unverified code availability. The real-game attempts (aaronfrederick 2019, pyre-emblem 2022) are dormant. No maintained env for the real games was found.

## Queries run

**gh API repo search (`search/repositories`, sorted by stars), first attempt:** `advance wars` (total 496; hits Commander_Wars, WarsWorld, OpenAW3D, cwtactics, AWBW-Replay-Player, TinyWarsClient, Tidemark, Advance-Wars JS) and `awbw` (total 126; WarsWorld listed). Other first-attempt queries returned output too elided to record; no results were kept from them.

**gh API retry, after rate-limit reset:** `advance wars ai` (total 15; Aleexm/awbw_bot, AdvanceWars-Unity, AdvanceWarsAIPlayground, infiniteawdr, urciuolim/AlexanderAWAI2019), `awbw bot` (total 6; Phelerox turn notifier, Aleexm/awbw_bot, libaw-arena, awbw-sim-greedy, SirThane/BattleMaps, Red-DiscordBot cog), `wargroove ai` (total 0), `into the breach solver` (total 9, elided), `fights in tight spaces` (elided), `tactical breach wizards` (elided), `shogun showdown` (elided), `xcom ai` (elided), `fire emblem ai` (total 20 in one pass; elided), `wesnoth ai` (elided), `tactics gym` (total 7; Atenrev/tactics_battle_gym listed), `hoplite roguelike ai` (total 1; ychalier/hoplite).

**gh API repo search, earlier rate-limited attempts (returned ERR, no data):** `advance wars ai`, `awbw bot`, `wargroove`, `into the breach`, `fights in tight spaces`, `tactical breach wizards`, `hoplite`, `shogun showdown`, `xcom ai`, `fire emblem ai`, `wesnoth ai`, `wesnoth reinforcement`, `tactics gym`, `wesnoth replay`, `awbw replay`, `wesnoth llm`, `openxcom ai`, `x-com tactics ai`, `wargroove reinforcement learning`, `hoplite AI`, `shogun showdown ai`, `into the breach llm`, `awbw mcts`, `wesnoth ai lua`.

**gh API repo metadata (`repos/<o>/<r>`):** carsonhu/awbw-ai (3★, 2026-10-17, none); sarsonhu/awbw-ai (404); collinjackson/libaw (1★, 2026-11-30, Apache-2.0); collinjackson/libaw-arena (2★, 2026-11-30, Apache-2.0); hevol-awbw/awbw-sim-greedy (0★, 2026-11-18, MIT); momom2/Wesnoth-AI (1★, 2026-11-30, none); t66sun/wesnothLearning (0★, 2026-11-30, MIT); dariacoccia/tactical-enemy-agents (0★, 2026-11-29, none); chernysh-denis/puzzle-genome-atlas-corpus (0★, 2026-11-30, MIT); vkozlovskyi/OpenXcom (0★, 2026-04-24, GPL-3.0); blank519/fire-emblem-rl (1★, 2026-10-30, none); aaronfrederick/Fire-Emblem-AI (17★, 2019-05-07, none); spaceloner90/shogun-showdown-autoplay (0★, 2026-11-10, none); WielkiZielonyMelon/itbs (1★, 2026-04-13, none); ancientastronauttheorist/into-the-breach-solver (1★, 2026-10-20, none); Atenrev/tactics_battle_gym (1★, 2024-06-19, MIT); Felipinaa/Fire-Emblem-AI-Project (2★, 2025-09-22, none); Wan9hLin/TacticalRevolt_TBS_Game (5★, 2025-11-11, none); jkcarney/pyre-emblem (5★, 2022-05-10, none); kuds/reinforce-tactics (17★, 2026-11-28, Apache-2.0, created 2025-10-24); ychalier/hoplite (12★, 2024-04-21, none); seanstephenson/breach (1★, 2019-07-24, none); Aleexm/awbw_bot (4★, 2024-10-13, none); TorMechia/infiniteawdr (1★, 2025-10-25, none); DeamonHunter/AWBW-Replay-Player (47★, 2025-12-31, MIT); cwtactics, Commander_Wars, WarsWorld (see table); Panopticon (125★, 2025-09-09, Apache-2.0).

**gh API README excerpts (obs, read in part via keyword grep):** libaw-arena, awbw-sim-greedy, pyre-emblem (image only, no text), tactics_battle_gym, momom2/Wesnoth-AI, carsonhu/awbw-ai, dariacoccia/tactical-enemy-agents, t66sun/wesnothLearning, ancientastronauttheorist/into-the-breach-solver (search excerpt), Panopticon (search excerpt).

**gh API `search/repositories?q=awbw_sim`:** 2 hits: hevol-awbw/awbw-sim-greedy and an unrelated repo. The `awbw_sim` engine itself was **not found**.

**web_search (Anthropic-backed fallback, Parallel rate-limited; excerpts read in part):**
1. Advance Wars reinforcement learning environment (awbw-ai, vita-rl)
2. "Advance Wars" arXiv agent OR LLM OR reinforcement learning 2025 OR 2026 (no AW paper seen)
3. Into the Breach AI bot solver GitHub RL OR LLM benchmark (ancientastronauttheorist; BreachBench-type hits were off-target)
4. Battle for Wesnoth AI headless replay dataset (momom2, t66sun, VKON/wesv1, official docs)
5. AWBW replay dataset download (official-looking archives; no packaged dataset)
6. Fire Emblem AI RL environment open source (dariacoccia, Mirror Mode arXiv 2512.11902)
7. OpenXcom AI API OR X-COM RL environment (vkozlovskyi fork)
8. Battle for Wesnoth headless nogui AI vs AI (official docs; wiki note that Python API was removed)
9. Advance Wars by Web replay dataset Hugging Face OR Kaggle OR Zenodo (no packaged dataset)
10. Wargroove AI bot OR RL simulator (no AI repo seen)
11. Hoplite OR Fights in Tight Spaces OR Tactical Breach Wizards OR Shogun Showdown AI bot solver RL (Shogun Showdown solver; the rest off-target)
12. Battle for Wesnoth LLM agent benchmark (none seen)
13. Tactical Breach Wizards OR Fights in Tight Spaces github simulator OR solver (puzzle-genome-atlas-corpus)
14. replays.wesnoth.org dataset size (December 2024 pull excerpt)
15. Hoplite roguelike github AI solver (ychalier/hoplite)
16. Advance Wars by Web AI gym OR pettingzoo OR MCP (awbw-ai)
17. Into the Breach gymnasium OR pettingzoo OR RL environment (none seen)
18. Hugging Face dataset Advance Wars OR Into the Breach OR Wesnoth OR Fire Emblem replays LLM agent (none seen for these games)
19. arXiv 2026 LLM agent benchmark tactical strategy (generic benchmarks only: DSGBench, RTSGameBench, CivBench; none for the target games)
20. Reddit LLM plays Advance Wars OR Into the Breach OR Wesnoth OR Fire Emblem AI bot (reinforce-tactics; ITB achievement bot)
21. Wesnoth WesnothArena SDK RL Python (no public SDK seen)
22. ARLinBfW Battle for Wesnoth Lua addon RL (DStelter94/ARLinBfW)
23. Fire Emblem RL environment 2026 arXiv (Mirror Mode, PufferLib Tactics)
24. OpenXcom AI bridge TCP LLM (vkozlovskyi fork)

**PyPI lookups (JSON API, all 404):** wesnoth, advance-wars, awbw, into-the-breach, libaw, awbw-ai, wargroove, pywesnoth, battle-for-wesnoth, fire-emblem-env, tactics-gym.

## Not known

- Whether libaw or libaw-arena exposes an LLM adapter. Only the bot contract and WASM sandbox were seen.
- Whether carsonhu/awbw-ai's accuracy and speed numbers reproduce. Only README excerpts were read, and the repo has no license.
- Whether kuds/reinforce-tactics models unit economy or CO rules. Only the feature list was read.
- Whether momom2/Wesnoth-AI's bit-exact and 1000× claims hold, and whether its HF checkpoints and corpus are licensed for reuse.
- Whether the WesnothArena SDK is public.
- Contents of Matrix9494/vita-rl, blank519/fire-emblem-rl, dariacoccia/tactical-enemy-agents beyond the README, and puzzle-genome-atlas-corpus's simulator.
- Stars and metadata for DStelter94/ARLinBfW and VKON/wesv1, and the 20k-games figure for VKON/wesv1.
- Whether the `awbw_sim` engine is public.
- Whether the OpenXcom `feature/ai-bridge` branch exists and works.
- Whether the Hoplite Android AI and the Hoplite roguelike are the same game.
- Full output for several first-attempt queries (Fights in Tight Spaces, Tactical Breach Wizards, Shogun Showdown, XCOM, Wesnoth ai, Into the Breach solver) was elided in the tool output, so I report no counts or names for them.
- Whether Wargroove's modding API supports external AI hooks (prior knowledge only, not checked).
