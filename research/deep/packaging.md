# Deep packaging: packaging gap (A) and missed-envs sweep (B)

Date: 2026-11-30. Labels: **obs** = read this session (gh core API, shallow clone in /tmp/deep-packaging, or fetched page/abstract). **third party** = web-search snippet, not opened. **inferred** = my reasoning. **unverified** = name or snippet only, not opened. GitHub code search was rate-limited (403) for the whole session, so code claims come from shallow clones and file greps. The Prime hub live listing was not reached (see Not run).

## New finds

### (B) Missed-envs sweep. Each item was grep-checked against research/*.md and is not in the catalogs unless noted.

| Gap | Project (URL) | What it is | ★ / last push / license (gh obs) | Does it close the gap? |
|---|---|---|---|---|
| Slay the Spire 2 (agent) | [hmty-CHEN/AlphaDefect-Public](https://github.com/hmty-CHEN/AlphaDefect-Public) (paper arXiv 2611.31076) | PPO agent for StS2 at Ascension 10, trained on the game's own rules, headless; code, networks, seeds and per-seed results | 96★ / 2026-11-28 / MIT (obs) | Partially. A strong agent, not a reusable env. The paper's claim that it is the strongest public StS2 agent is third party. |
| Strategy 4X (browser) | [federicolucca/hexfolk](https://github.com/federicolucca/hexfolk) | Minimal turn-based hex 4X for the browser, TypeScript + Canvas 2D; the testbed of arXiv 2611.28713 | 1★ / 2026-11-27 / MIT (obs) | No. No RL or LLM interface seen in the README snippet (obs). |
| Strategy 4X (paper) | arXiv 2611.28713, "Legal Is Not Good" (Lucca) | Pre-registered benchmark of low-cost LLMs and decision models on hexfolk, with a deterministic engine and one agent interface (abstract read, obs) | arXiv only | Partially. A benchmark over hexfolk, not a packaged env. |
| Tower defence (LLM) | [tb6147877/TowerMind](https://github.com/tb6147877/TowerMind) | Tower-defence learning environment and benchmark for LLM agents (repo description, obs). Level count, baselines and arXiv id not verified. | 16★ / 2026-08-31 / MIT (obs) | Yes for LLM benchmarking of tower defence, if the repo is usable. Install and API were not checked. |
| Tactics / D&D combat | arXiv 2607.29577, DungeonBench (abstract read via search snippet, third party) | Rules-rich 2014 SRD combat engine and benchmark, with encounter and day tracks | Code repo not located (unverified) | Partially. Code release unverified. |
| Tactics / D&D (engine) | [MaximilianVII/dungeon-gym](https://github.com/MaximilianVII/dungeon-gym) | "Deterministic SRD 5.1 dungeon-crawler engine for training and benchmarking bot..." (description, obs) | 0★ / 2026-11-30 / NOASSERTION (obs) | Unverified fit. Brand new and unstarred. Not checked for an RL interface. |
| Misc (agent social rules) | [Nitrix119/Arbiter-Arena](https://github.com/Nitrix119/Arbiter-Arena) | Environment for testing how AI models act as agents inside a system of social rules (description, obs; truncated) | 2★ / 2026-11-27 / Apache-2.0 (obs) | Unverified. Content not read. |
| Board / card (LLM) | arXiv 2602.13214, BotzoneBench (abstract read, third party) | Graded anchors on the Botzone platform across eight board and card games, from 177,047 state-action pairs of five flagship models | arXiv only | Partially. Benchmark over Botzone AI, not a packaged env. Grep reported it as not in catalogs; recheck before citing. |
| Wargame / roguelike (LLM) | arXiv 2609.18996, "Compiled Agency" (abstract read, third party) | Gauntlet protocol for agents that build game controllers; includes a privately written roguelike and StarCraft II and Civ harnesses | arXiv only | Partially. Research protocol, not a packaged env. |

### (A) Packaging gap, per project

Columns: LLM text or MCP interface; RL-hub adapter (OpenEnv, verifiers, Prime, GEM); public leaderboard.

| Project | Engine | LLM text / MCP | RL-hub adapter | Public leaderboard |
|---|---|---|---|---|
| [TylerFlar/jackdaw-balatro](https://github.com/TylerFlar/jackdaw-balatro) (23★, MIT, 2026-11-30) | Rust sim with a Gymnasium wrapper (`BalatroGymnasiumEnv` in README, obs) | **None** in a 450-file clone; no llm, mcp or prompt hits (obs) | **None**; `openenv`, `verifiers`, `prime` grep 0 hits (obs) | **Yes, hosted.** [arena.tylerflar.com](https://arena.tylerflar.com) is "hosted, verifiable evaluation for Balatro agents" (page meta, obs). Leaderboard rows not read. |
| [coder/balatrollm](https://github.com/coder/balatrollm) (115★, MIT, 2026-08-09) + [coder/balatrobot](https://github.com/coder/balatrobot) (81★, MIT, 2026-11-11) | Real game, through a mod API | **Yes**, for the real game (balatrollm is linked from BalatroBench, obs). Not the jackdaw engine. | None found (not checked in depth; unverified) | **Yes**: [balatrobench.com](https://balatrobench.com) is a "leaderboard benchmarking LLMs playing Balatro: rounds, tool-call reliability, cost, speed" (page meta and table header, obs). Ranking rows not read. |
| [polybots-dev/polybots-engine](https://github.com/polybots-dev/polybots-engine) (2★, Apache-2.0, 2026-11-23) | Rust engine, CPU/CUDA benches | **None** (clone grep 0 hits, obs) | **None** (obs) | **None** (obs) |
| [kevinz917/superhuman-polytopia-bot](https://github.com/kevinz917/superhuman-polytopia-bot) (40★, Apache-2.0, 2026-11-12) | Rust bot and sim | Partial. The "Polytopia Bench" in its benchmark folder is an LLM-authored-bot benchmark (README, obs); LLMs do not play through text or MCP. | **None** (`verifiers` hits are "verify" false positives, obs) | **Yes, for LLM-authored bots.** Leaderboard docs exist in `benchmark/runner/docs/skirmish/` (obs file names). Score formula and match counts not read. Relation to polybots-engine not confirmed. |
| [chaber15/polytopia-bench](https://github.com/chaber15/polytopia-bench) (0★, MIT, 2026-11-06) | Real game (per README, not fully read) | **Yes**: `harness/mcp_poly.py` exists (obs), and a stdio MCP harness is in the README (obs grep). Tool names not read. | None (obs) | **Yes**: site and README leaderboard (obs file list). Scores not read. |
| Polytopia LLM Bench (web search, third party; URL not opened) | Built-in Polytopia AI replicas, 1v1 on fixed maps (14x14, 16x16 grids, per search snippet) | Yes: LLMs play the game (search snippet) | Unverified | **Yes**: results frozen 2026-11-26 for five frontier models, per search snippet. URL and repo not opened. Treat as a lead. |
| [tfriedel/spire-mentor](https://github.com/tfriedel/spire-mentor) (26★, MIT, 2026-11-27) | Headless C# harness on the real StS2 code, plus Python (obs) | **Yes**: `sts2-pycli/python/sts2_mcp.py` defines 35 MCP tools (obs count). | None (obs) | **Partial.** `spire_bench/leaderboard.py` builds a season leaderboard from verified transcripts (obs code). No live published board found. |
| sts_lightspeed | (not located) | unverified | unverified | unverified |
| [SpireBench](https://arxiv.org/abs/2610.12596) (Lowe & Keemink, 2026-10-08, third party) | Full commercial StS, 20 LLMs at max difficulty (abstract, obs) | Yes, a harness with tools (abstract) | unverified | Results in the paper; no hosted board checked. Already listed in landscape as saturated. |
| [MCG-NJU/AutoTavern](https://github.com/MCG-NJU/AutoTavern) (321★, MIT, 2026-11-04) | Rust crate `taverngym` (obs file path) | **Yes, in-repo**: `tavernbench/run_tools` gives an OpenAI-compatible model two tools, `test_play` and `inspect` (docs/TAVERNBENCH.md, obs). Not MCP. | **None** (obs) | **No hosted board found.** Scoring is `tavernbench.report` over released answers (docs, obs). |
| [trevormcinroe/terra_nova](https://github.com/trevormcinroe/terra_nova) (28★, MIT, 2025-11-24) | JAX env (README, obs) | **None** (clone grep 0 hits, obs) | **None** (obs) | **None** (obs). Maps on [HF datasets](https://huggingface.co/datasets/trevormcinroe/terra_nova_maps) (README, obs). |

Side note, outside the assigned list: [bigai-ai/civrealm](https://github.com/bigai-ai/civrealm) (166★, GPL-3.0, last push 2024-09-11, obs). The catalog already lists it as Gymnasium plus LLM. Its LLM agent files were not re-read in this session.

### Hubs (checked)
- **Prime Intellect community-environments** (270★, Apache-2.0, 2026-09-07, obs): `environments/` holds **109** directories (obs). The visible directory listing has no Balatro, Polytopia, Spire, StS, Civ, tavern, terra or tactics entries. The listing was read in part, so this is not a full scan.
- **openenv/OpenEnv** (`envs/`, obs): chess_env, connect4_env, openspiel_env, textarena_env and others. No balatro, polytopia, StS, civ or terra entries. The HF openenv org had no game envs beyond chess (earlier pass; counts not re-verified).
- **HF search** for balatro, polytopia and autotavern (obs): autotavern returned 0 spaces and 0 datasets. Other counts were not in the retained record and are omitted.

## Verdicts

**Packaging gap (A).**
- **jackdaw-balatro: PARTIALLY CLOSED.** The hosted Jackdaw Arena covers the leaderboard layer (obs site meta). The repo itself has no LLM text or MCP interface and no hub adapter (obs). The LLM-plus-leaderboard combination exists only on the real game through balatrollm and BalatroBench. That does not close the gap for the jackdaw engine.
- **polybots-engine / superhuman-polytopia-bot: PARTIALLY CLOSED.** superhuman has a public leaderboard for LLM-authored bots (obs file list). polybots has no layer at all (obs). An LLM play-through leaderboard for Polytopia exists on the real game or replicas (third party, Polytopia LLM Bench, and chaber15's MCP harness, obs). The hub adapter is absent everywhere (obs).
- **spire-mentor / sts_lightspeed: PARTIALLY CLOSED.** spire-mentor ships a 35-tool MCP server (obs), so the LLM layer is covered. A season-leaderboard module exists, but no live board was found (obs). The hub adapter is absent (obs). sts_lightspeed was not located, so it is unverified.
- **Terra Nova: STILL OPEN.** No LLM interface, hub adapter or leaderboard (obs).
- **AutoTavern: PARTIALLY CLOSED.** An in-repo tool-use harness exists (obs). No hub adapter and no hosted board were found (obs).

Overall (inferred): **no project in the assigned list has an RL-hub adapter**, so that layer is the cleanest unclaimed piece. The LLM and leaderboard layers already exist for Balatro (real game), Polytopia (real game or replicas, plus LLM-bot benchmark), StS2 (MCP) and Tavern (tool harness).

**Missed-envs sweep (B).**
- **Strategy 4X and tactics: STILL OPEN for a maintained Civ-class env.** hexfolk and TowerMind are small or niche, and neither is a Civ-class env.
- **Slay the Spire agents: STILL SATURATED.** AlphaDefect (96★) adds a strong agent, not a reusable env.
- **Tactics and D&D: NEW ENTRIES, unverified as usable envs.** DungeonBench (paper, third party) and dungeon-gym (0★, obs).

## Queries run

Only queries present in the retained record are listed. Empty = no relevant hit.

GitHub (gh api):
1. Repo-search `hexfolk` — **relevant** (hexfolk).
2. Repo-search queries for the packaging terms — **rate limited (403)**.
3. Core-API repo lookups for 16 repos (stars, push, license, archived) — **relevant**, all verified in re-check.
4. Core-API `contents/environments` on PrimeIntellect-ai/community-environments — **relevant** (109 dirs).
5. Core-API `contents/envs` on openenv/OpenEnv — **relevant** (chess_env and others, no game hits beyond chess).
6. Shallow clones of 7 repos (jackdaw-balatro, polybots-engine, superhuman-polytopia-bot, spire-mentor, AutoTavern, terra_nova, polytopia-bench) with keyword greps — **relevant**.

Hugging Face (public API):
7. `openenv` org listing — **relevant** (chess only).
8. `autotavern` — **empty** (0 and 0).
9. `hearthstone`, `balatro`, `slay-the-spire` — **partially relevant**; counts not retained.

Web search:
10. "AlphaDefect Slay the Spire 2 PPO agent code github" — **relevant**.
11. "DungeonBench D&D combat benchmark github code Gymnasium" — **relevant** (paper; repo not located).
12. "Slay the Spire 2 MCP server LLM agent play mod HTTP API" and related variants — **relevant** (STS2 MCP mods).
13. "Balatro MCP server agent OR verifiers OR OpenEnv Environments Hub" — **empty** for Prime hub.
14. "Prime Intellect Environments Hub Slay the Spire Balatro Polytopia..." — **empty**.
15. "reddit reinforcementlearning 2026 Balatro OR Polytopia OR Slay the Spire gym" — **empty** (no Reddit thread found; one indirect attempt).
16. arXiv API sweep over 2026 game and RL terms (tower-defense, roguelike, wargame, "reinforcement learning" AND game, Board Game Arena, etc.) — **relevant** (TowerMind, Compiled Agency, BotzoneBench, AlphaDefect, Legal Is Not Good, DungeonBench).
17. "Board Game Arena LLM benchmark 2026" and related — **relevant** (BGA is 2508.03368, already catalogued).
18. "Polytopia LLM agent MCP / Environments Hub leaderboard 2026" — **relevant** (Polytopia LLM Bench, third party).
19. "Compiled Agency Coding Agents as Game AI Researchers arXiv 2609.18996" — **relevant**.

Local catalog grep (research/*.md): hexfolk, AlphaDefect, 2611.31076, 2607.29577, TowerMind, 2609.18996, 2611.28713, Arbiter-Arena, dungeon-gym — **not in catalogs**. BotzoneBench (2602.13214) was reported as not in catalogs; recheck before citing.

## Not run

- **Prime Environments Hub live listing** at app.primeintellect.ai. The dashboard is client-rendered. The `prime` CLI install in /tmp failed on an import error (`CommandRequest` from `prime_sandboxes`). Next step: pin `prime-sandboxes`, or call the Prime API directly.
- **GitHub code search** for `openenv`, `verifiers` and `leaderboard` on target repos (403 quota).
- **sts_lightspeed** repo (not located; no guessed owner opened).
- **DungeonBench code release**, **dungeon-gym** and **Arbiter-Arena** contents beyond descriptions.
- **AlphaDefect** repo contents beyond the README snippet.
- **SpireBench** repo or board.
- **BalatroBench ranking rows** and **Jackdaw Arena leaderboard rows**.
- **Polytopia LLM Bench** URL and repo (search snippet only).
- **Kaggle 2026 competitions**, **NeurIPS 2026 competitions**, **PufferLib ocean envs list**: not searched.
- **Reddit (r/reinforcementlearning, r/MachineLearning) and Hacker News**: only one indirect web search.
- **PyPI** for balatro, polytopia, slay-the-spire, terra nova and autotavern packages.
- **Discords and modding forums** for the target games.
