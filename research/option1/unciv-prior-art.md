# Unciv prior art for Option 1 (2026-11-30)

Evidence labels: **obs** means read this session through `gh api` or a web page; **inferred** means a conclusion drawn from obs; **unverified** means not checked. Star counts and last-push dates come from `gh api` today.

## Findings

### A. Upstream (yairm210/Unciv) and what the maintainers think
- **obs**: PR [#15335](https://github.com/yairm210/Unciv/pull/15335) by benedikt90, "Implement v1 headless MCP server for LLM counterparty control". It had 29 MCP tools over stdio, filtered by fog of war, and the agent sat in a human multiplayer slot. It was **closed without merging**. yairm210 (2026-08-09): "I do not plan on supporting this… should either live in a fork or in a separate repo entirely… should wait for completion of #15280 since this is explicitly another instance of 'external API to the game'". The code survives on branch `benedikt90/Unciv:llm-mcp-counterparty`.
- **obs**: [#15280 "RFC: Views"](https://github.com/yairm210/Unciv/issues/15280) by yairm210 is open and was marked stale on 2026-11-18. It proposes per-player views of the game state plus discrete, permissioned actions. yairm210 expects it to "take a while" (he compares it to the Uniques migration, which took about 1.5 years) and wants it done in upstream, not a fork. **Inferred**: this would become the official action/observation boundary. Nothing has shipped yet.
- **obs**: [#15698](https://github.com/yairm210/Unciv/pull/15698) was merged on 2026-10-08. It adds the `ojh` test task (`OjhBenchmark.kt`), which measures headless AI-turn speed and GUI frame rate for Pr1nted's "Objective Judge Horizon" benchmark of game engines. That benchmark measures engine performance, not agents. yairm210: "could run in its own fork… worst case we'll remove it later."
- **obs**: [#5552](https://github.com/yairm210/Unciv/issues/5552) and [#5608](https://github.com/yairm210/Unciv/pull/5608) (will-ca, 2021) proposed a CLI, an IPC protocol and Python bindings. Both were closed without merging. yairm210 at the time: "an entirely new separate project."
- **obs**: [#15448](https://github.com/yairm210/Unciv/issues/15448) (open) reports the WhoIsJohannes 250k-game study. One reply was "AI slop 😔" (AwesomePhoenix-0). SomeTroglodyte, a core contributor, accepted AI tooling. Small AI fixes from this work were merged ([#15240](https://github.com/yairm210/Unciv/pull/15240)).
- **Stance (inferred from the above)**: the maintainers do not want bot, LLM or training APIs in upstream. Option 1 must live in a fork or as an external wrapper, and must track an upstream that is still changing internally (Views RFC).
- Issue/PR search found nothing relevant for "gym" (1 unrelated hit) or "reinforcement learning" (0 hits).

### B. Forks and repos that build agent, RL or headless layers (newest activity first)

| Repo | ★ / last push / licence | What it is | Fast vectorized RL? | LLM/MCP? |
|---|---|---|---|---|
| [ptezhub/Unciv](https://github.com/ptezhub/Unciv) branch `agent-host` | 0 / 2026-11-19 / MPL-2.0 | **obs**: `agent/` module, 52 commits ahead of upstream. One JVM process runs **one** game with no window or libGDX loop. It exposes HTTP/JSON routes (`/new`, `/load`, `/intent`, `/briefing`, `/city/{id}`, previews) and MCP `tools/list`/`tools/call`. A single "Kernel" validates and applies every intent, with idempotent intent IDs and tokens per civ. It also does file sync and SSE so the official client can join, and has a 100-point interface-conformance suite (`agent/docs/BENCHMARK.md`). Its design rule is that the API exposes only what the UI shows (human parity). | No. One game per port, no reward, no Gym, no parallel envs (obs README) | Yes (MCP over HTTP) |
| [varchasgopalaswamy/unciv-ai](https://github.com/varchasgopalaswamy/unciv-ai) | 0 / 2026-11-27 / GPL-3.0 | **obs**: "Play Unciv against LLM opponents". Unciv is a submodule; Python `civ-agent` runs LLM players in Podman containers. It has many architecture docs (memory, economy and military managers, turn recovery) and a match dashboard. Created 2026-09-06 and active. | No | Yes (LLM opponents for humans) |
| [gaen3erich/Unciv](https://github.com/gaen3erich/Unciv) | 0 / 2026-11-12 | **obs**: 11 fork PRs. #3 adds `:desktop:aiExperiment` (paired-seed AI-vs-AI with confidence intervals; a duel takes about 12–16 s and 200 duels about 15 min on 4 cores) and stops `Simulation` reading `UncivGame.Current.gameInfo` (it still reads `.settings`). #1/#2/#4/#9/#10 add an LLM gateway CLI (`llmGatewayCli`), compact prompts, an LLM playing AI civs in the GUI game, and `LlmCommander`. #11 is a doc PR, still open. | Batch AI-vs-AI only, no external policy API | Yes (internal LLM controller) |
| [WhoIsJohannes/unciv-ai-training](https://github.com/WhoIsJohannes/unciv-ai-training) plus [unciv-lab-findings](https://github.com/WhoIsJohannes/unciv-lab-findings) | 0 / 2026-08-22 / MPL-2.0 | **obs** (HARNESS.md, NEURAL.md): the **most serious RL work found**. Branch `seamfix-perpetual` has a data plane with featurizers and control hooks for 7 decision classes, a training loop (`python/unciv_train/run_loop.py`: behaviour cloning + PPO/CRR), a hex-GNN policy with about 250k parameters, and ONNX export. It also includes a pure-Kotlin inference port (ArmiNet). The eval entry point is `./gradlew selfPlay`. They ran 250k+ games. Result: RL could not beat the built-in AI except for +3.1pp from one construction head. | A training harness, but tied to the gradle/env-var setup; no Gym/PettingZoo API and no packaging (obs) | No |
| [ttronas/unciv-rl](https://github.com/ttronas/unciv-rl) | 0 / 2026-04-16 / MPL-2.0 | **obs**: fork, 19 commits ahead. Adds a **PettingZoo AEC env** (`rl_env/`) that talks to `/rl/*` REST endpoints on Unciv's `server` module when started with `--rl`. The observation is a Dict (22 scalars, 512×32 entities, 14×2048 map planes, action masks). Copilot-generated; a branch named `increase-parallelization-options` exists. Idle for 7 months. | PettingZoo yes; REST per step, so slow (inferred); vectorization unknown | No |
| [HumanDotPy/UncivEnv](https://github.com/HumanDotPy/UncivEnv) | 0 / 2026-08-07 (1 commit, 2026-07-23) / MIT | **obs**: "trainer-independent Unciv environment and RLVR benchmark harness" targeting **Prime Verifiers v1**. Its README says the **Kotlin GameInfo bridge, legal-action extraction and observation projection are "Not yet implemented"**; only a contract/mock backend exists. Abandoned scaffold (inferred from a single commit). | Not working | Prime adapter only |
| [afgonczol/unciv-ai](https://github.com/afgonczol/unciv-ai) | 1 / 2026-08-22 / MIT | **obs**: README only: LLM plus an MCP server for the Unciv engine, with OpenRouter/Ollama/llama.cpp support and a heuristic advisor. | No | Yes |
| [benedikt90/Unciv `llm-mcp-counterparty`](https://github.com/benedikt90/Unciv) | 0 | **obs**: source of rejected PR #15335 (stdio MCP, multiplayer slot). | No | Yes |
| [fuxiAIlab/CivAgent](https://github.com/fuxiAIlab/CivAgent) / CivSim ([arXiv 2502.20807](https://arxiv.org/abs/2502.20807)) | 169 / 2025-03-17 / MPL-2.0 | **obs**: LLM diplomacy agent. Players use the normal client, which syncs through a Fuxi multiplayer server; the patched fork is `asdqsczser/Unciv@release/fuxi_ver`. It works through multiplayer saves and is **not** a fast headless sim (inferred from the README's setup steps). Stale. | No | LLM |
| [LucaVecchietti/RL-per-Unciv](https://github.com/LucaVecchietti/RL-per-Unciv) | 0 / 2026-06-01 | **obs**: SB3 PPO plus Gymnasium that reads and writes Unciv JSON save files without changing the game. Toy. | Toy | No |
| Others (**obs**: names and descriptions only; contents unverified): [atimics/civ-kingdoms](https://github.com/atimics/civ-kingdoms) (Claude controls nations, 2026-03), [ollealm/telegram-civ](https://github.com/ollealm/telegram-civ) (LLM advisors, pushed 2026-11-30), [FailproofAI/failproof-arcade](https://github.com/FailproofAI/failproof-arcade) (Claude plays Unciv among other games), [MilkMilk233/agent-civ](https://github.com/MilkMilk233/agent-civ) (75 AI-tuning commits on `feat/mvp-agents`, 2026-04), Adam9044/Unciv-LLM (0 commits ahead), AwesomePhoenix-0/Unciv-ranked-Bot (6 trivial commits). | | | | |

Fork scan: all **2,209** forks were listed with `forks?sort=newest` (22 pages) and filtered by name or description for ai, agent, rl, llm, gym, headless, mcp, bot, learn, neural, simul, train, bench, server or api. The hits are the rows above.

### C. Papers and datasets
- **obs**: [Digital Player / CivSim, arXiv 2502.20807](https://arxiv.org/abs/2502.20807) is the only paper found that is built on Unciv. DSGBench ([2503.06047](https://arxiv.org/pdf/2503.06047)) cites CivSim. Terra Nova, Vox Deorum, CivBench and CivWorldBench use other substrates; they were already catalogued.
- I found no HF dataset of Unciv games. **Unverified**: I did not run a dedicated HF search. WhoIsJohannes publishes only telemetry CSVs and two models.

## Verdict
**Nobody has shipped a fast, vectorized, headless Unciv environment with RL and LLM APIs.** The pieces exist separately, mostly as 0★ fork work from 2026:
- headless single-game MCP/HTTP hosts: ptezhub, benedikt90, afgonczol;
- LLM-opponent products: varchasgopalaswamy, gaen3erich, CivAgent;
- a private-style RL training lab: WhoIsJohannes;
- a slow REST-based PettingZoo env: ttronas;
- a Prime Verifiers scaffold that never got its engine bridge: HumanDotPy.

The closest prior art:
- **For the LLM/MCP half, ptezhub `agent-host`.** It is truly headless, with intent validation, MCP and a conformance suite. It lacks parallel or vectorized games, rewards, Gym/PettingZoo, RL-hub adapters, a leaderboard and throughput numbers.
- **For the RL half, WhoIsJohannes `seamfix-perpetual`.** It has featurizers, control hooks and PPO at 250k-game scale, but no standard env API and no packaging. Its main published finding is a caveat for Option 1: RL struggles to beat Unciv's built-in AI.
- **For hub adapters, HumanDotPy/UncivEnv** targeted exactly the Prime Verifiers part of Option 1, but stopped before the Kotlin bridge.

Option 1 is therefore **novel as an integrated, packaged product**. It is crowded with fragments, at least two of which were started this year with similar intent. Upstream will not host it.

## Queries run
- `gh api`: repos/ptezhub/Unciv (meta, commits, branches, compare to `agent-host`, `agent/README.md`, BENCHMARK.md, PROTOCOL.md); gaen3erich/Unciv pulls (all states) plus bodies of #3 and #10; yairm210/Unciv issue #15448 with comments; #15335, #15280, #15698, #5552 and #5608 with comments; WhoIsJohannes/unciv-lab-findings README, tree, HARNESS.md, NEURAL.md; unciv-ai-training meta; varchasgopalaswamy/unciv-ai README, tree, commits; fuxiAIlab/CivAgent README; ttronas/unciv-rl compare and branch README; HumanDotPy/UncivEnv README and commits; afgonczol/unciv-ai and RL-per-Unciv READMEs; compares for Adam9044, MilkMilk233, benedikt90, AwesomePhoenix-0 and asdqsczser.
- Upstream issue search terms: gym, reinforcement learning, machine learning, neural, python api, headless, bot api, MCP, LLM. "AI training" and "simulation api" timed out and were not rerun.
- All 2,209 forks listed and filtered.
- Repo search: unciv plus gym, reinforcement, llm, agent, mcp, benchmark.
- One web search on Unciv RL environments, benchmarks and arXiv.

## Not known
- Speed of any external-policy loop (steps or games per second): ptezhub, ttronas and WhoIsJohannes publish none. The only number found is gaen3erich's 12–16 s per AI-vs-AI duel, which runs with no external policy.
- Whether ptezhub or varchasgopalaswamy plan parallel or RL support, and whether they are building toward a benchmark. I read READMEs and commits only, not the code.
- Discord and Reddit (r/Unciv) discussion was not searched: the web-search budget hit a rate limit.
- I did not run a dedicated Hugging Face dataset search.
- The upstream issue searches for "AI training" and "simulation api" did not finish.
