# Option 1: prior art outside Unciv (2026-11-30, updated after the follow-up)

## Findings
"obs" means I read it via gh api or arXiv in this session. Stars, last push and licence come from `gh api repos/...` today.

| Project | Rules fidelity | Speed / headless | RL API | LLM API | Hub adapter | Leaderboard | Maintained? |
|---|---|---|---|---|---|---|---|
| [Terra Nova](https://github.com/trevormcinroe/terra_nova): 28★, MIT, 3 forks, last push 2025-11-24 (obs) | "Inspired by Civ V" (obs). The whole README, read twice, contains **no rule-coverage list**; it points to an external docs site (trevormcinroe.github.io), which I did not read | JAX, with environments sharded across a GPU mesh; ships 10k procedurally generated maps on HF (obs). **The README gives no throughput number** (obs, full README) | Its own JAX API plus a demo training script, network and buffer. Not Gymnasium or PettingZoo (inferred) | None (obs) | None | None | **No**: idle for 12 months, single author ([arXiv 2511.15378](https://arxiv.org/abs/2511.15378)) |
| [CIVVIS](https://github.com/MartinHalvorson/CIVVIS): 16★, MIT, created 2026-07-21, last push 2026-11-29 (obs) | Rust reimplementation of **Civ VI**, checked against the real game. Repo languages: Rust about 37 MB, Python 11 MB (obs) | Native Rust simulator; runs self-play games (obs). Its goal is a better Civ VI AI that plays the real game through Hot Seat | No gym or Python env API found in the tree; `tools/civ6_env.py` only locates the Civ VI install (obs) | None found | None | Its own tournament results against the Firaxis AI (civvis.ai) | **Very active**, but one developer and not an env product |
| [CivRealm](https://github.com/bigai-ai/civrealm): 166★, GPL-3.0, last push 2024-09-11 (obs) | Real Freeciv | Docker plus Freeciv-web; slow (prior scan) | Gym-style | LLM agents | None | None | **No** |
| [freeciv-llm](https://github.com/taso-labs/freeciv-llm): 12★, AGPL-3.0, last push 2026-08-12 (obs) | Real Freeciv (freeciv3d) | Docker; not vectorized (inferred) | None | WebSocket JSON (obs) | None | None | Light activity |
| [civ5-headless](https://github.com/ruskyandrei/civ5-headless): 6★, GPL-3.0, last push 2026-11-01 (obs) | Real Civ V: runs the SDK game DLL and is verified against the real game (obs) | Runs several games in parallel; one game reached turn 404 in 31 minutes (obs) | None (AI autoplay only) | None | None | None | Active, but it **needs the paid Civ V files** and runs on Windows |
| [agentenv-openciv-plugin](https://github.com/earakely-scale/agentenv-openciv-plugin): 2★, Apache-2.0, last push 2026-10-16 (obs) | OpenCiv3, an open-source Civ III remake ([C7-Game/Prototype](https://github.com/C7-Game/Prototype): 708★, MIT) | Real-time: one 50-turn match took 16 minutes (obs) | A task in the AgentEnv framework, and AgentEnv tasks are **OpenEnv envs** (see below) | 16 MCP tools; the agents can talk to each other (obs) | AgentEnv, and therefore OpenEnv; bundles can come from the HF Hub (obs) | Grading plus a Twitch showmatch. No public leaderboard seen | New |
| **CivWorldBench** ([arXiv 2610.16450](https://arxiv.org/abs/2610.16450), CUHK/UIUC et al., 2026-10-12) (obs abstract and §1–2) | **Freeciv** with 5 source patches to the AI's traits and diplomacy | Not a fast env. It is an offline forecasting benchmark: 475 worlds, 1,900 decision points, 561k per-turn state records, 400–1,200 turns, 3–10 AI civs | None: an MDP **without reward**; it evaluates prediction, not control | Text prompts of 18k–78k tokens | None | It is a benchmark of 11 models | Code: [Leon-Francis/CivWorldBench](https://github.com/Leon-Francis/CivWorldBench) ("engine patches and evaluation code"; data release "in preparation"). I did not gh-check the repo |
| **SAGA** ([arXiv 2606.29932](https://arxiv.org/abs/2606.29932), 2026-06-29) (obs abstract) | Runs **on CivRealm** (Freeciv) | Ships no env; it is an LLM multi-agent framework | No | It is the LLM agent | No | No | Code: [Kazecloudk/SAGA-…](https://github.com/Kazecloudk/SAGA-Scene-Aware-Goal-Evolving-Agents-for-Long-Horizon-Strategy-Game-Planning) (not gh-checked) |
| CivHarness ([arXiv 2610.41264](https://arxiv.org/abs/2610.41264)) | Freeciv branch-and-replay system for long-horizon rewards; no fast-env claim (obs abstract) | | | | | | |
| CivBench Civ V and Civ VI, Vox Deorum, civ6-mcp, CivAgent | Already catalogued; these need the paid games | | | | | | |

### Scale AgentEnv (follow-up item 2)
- [scaleapi/agentenv-framework](https://github.com/scaleapi/agentenv-framework): **456★, Apache-2.0, pushed today, under Scale AI's official org** (obs). It is a framework, not a hub. It has a registry and plugins, runs bundles published in HF Hub datasets, and every task in a bundle is an OpenEnv env (via the `openenv` extra). Its README mentions no leaderboard (obs, read in part via grep).
- The OpenCiv plugin sits under the personal account `earakely-scale` (Edgar Arakelyan; the GitHub profile lists no company). The "-scale" suffix and the run of plugins suggest a Scale employee [inferred]. That account has published many plugins: hf, portsim, vfs, airops, gridsim, genesis, sandbox-index, **wc3** (Warcraft III), plus a shared `agentenv-game-env` base. Another `-scale` account published `agutmanstein-scale/agentenv-0ad-plugin` (0 A.D., an open-source RTS) (obs, gh search). This looks like **Scale staff building a set of game environments on AgentEnv** [inferred]. None of these repos is under the official `scaleapi` org (obs).
- Whether a Civ environment appears on Scale's public leaderboards (SEAL, labs.scale.com) is **not checked**.

### Hubs
The search turned up no Civ-like env in OpenEnv, TextArena, BALROG or Game Arena. TextArena issue [#222](https://github.com/TextArena/TextArena/issues/222) (2026-11-27) is only a proposal for a text world-war game (snippet). I did not query the Prime Intellect Hub or GEM directly.

## Verdict
**Partially covered, not fully.** No project combines faithful open Civ rules, a fast vectorized RL API, an LLM/MCP interface, and hub adapters with a leaderboard.
- CivWorldBench and SAGA are both Freeciv-based (CivWorldBench patches Freeciv directly; SAGA runs on CivRealm). Neither ships a fast environment.
- Terra Nova is the only fast RL option, and it is simplified and stale.
- The nearest competitor is the OpenCiv3 AgentEnv plugin. It already pairs MCP tools with an OpenEnv-compatible task on an open-source Civ clone, which covers parts (b) and (c) of Option 1. It is slow and real-time, has no vectorized RL API, and has no leaderboard.
- Scale staff appear to be building game envs on AgentEnv (Civ III, Warcraft III, 0 A.D.), so the RL-for-LLM channel for Civ is getting crowded.
- Option 1's distinct value is faithful Civ V rules (via Unciv), fast, headless and vectorized.

## Queries run
- gh api: READMEs of terra_nova (all of it), CIVVIS, civrealm, freeciv-llm, civ5-headless, agentenv-openciv-plugin, agentenv-framework; repo metadata for C7-Game/Prototype; the CIVVIS file tree, languages and docs; `users/earakely-scale`
- gh search: `civilization environment reinforcement pushed:>2025-06-01`; `agentenv plugin`
- web_search: Civ-like 4X RL/LLM environments in 2026; Civ/Freeciv on OpenEnv, TextArena, Game Arena, BALROG and the Hub
- arXiv: 2511.15378, 2610.41264, 2606.29932 (abstracts); 2610.16450 (abstract plus §1–2)

## Not known
- Terra Nova's throughput and how much of Civ V's rules it covers: these are in the docs site and the paper body, which I did not read.
- Whether a Civ env is on Scale's public leaderboards, and whether the earakely-scale plugins are an official Scale project.
- Activity and star counts of the CivWorldBench and SAGA repos.
- Whether CIVVIS's simulator can run without Civ VI data, and its IP exposure.
- Whether the Prime Intellect Environments Hub or GEM have a 4X env.
