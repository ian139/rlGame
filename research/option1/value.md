# Option 1 value assessment (Unciv-based headless 4X env)

## Findings
Labels: obs = read this session (via gh API, HN API, or search-result excerpts from primary pages); 3p = search-engine summary only; unverified = from memory or the prompt.

**Demand signals in the papers**
- **CivBench Civ VI (arXiv 2609.02459):** "Each full-game run costs approximately $31–229 in API fees and takes 2–8 hours on a local consumer machine running Civilization VI." Other excerpts: "Civilization VI introduces version and licensing dependencies; the FireTuner protocol supports a single connection (limiting multi-agent setups)"; "intended primarily as a benchmark artifact rather than a leaderboard in this release." Episodes run 300+ turns with thousands of tool calls across 76 MCP tools. (obs, excerpts only; read in part)
  - These excerpts name the gaps Option 1 would fill: cost/speed, the paid closed game, the single-connection multi-agent limit, and the missing leaderboard.
- **CivBench Show HN** (HN 47152571): 12 points, 24 comments. The thread says "running Claude Opus 4.6 cost us $1200 one match." (obs: HN API for the score; the quote comes from a search excerpt)
- **CivBench Civ V (2604.07733)** (obs, arXiv HTML read in part):
  - It complains that existing game benchmarks "resort to simplified settings or mini-games … constraining evaluation to step-level reasoning".
  - On reproducibility: "Exact game-level reproduction is infeasible due to Civilization V's inherent stochasticity."
  - Compute cost: inference "estimated at $10,497"; CPU "24 hours/game × 4 cores × (307+50+194) games = 52,896 core-hours".
  - The LLM only steers the built-in AI's strategic parameters (Vox Populi AI). The paper concedes the "interface … creates a confounding factor".
  - **This supports seeded, deterministic runs and a cheap engine.**
- **Vox Deorum (2512.18564)** (obs, Limitations §7):
  - "Due to resource constraints, testing was restricted to tiny maps with four players."
  - It ran on a "pre-release version (5.0.0-alpha3) of Vox Populi, which may contain bugs."
  - "Each game in Civilization V is a complex system with immense innate randomness."
  - "LLMs cannot directly control diplomatic decisions."
  - "A single turn's text representation can grow to 100,000 tokens."
  - It reports about $0.86 per game per LLM player with OSS-120B under the hybrid LLM+X design.
  - **So a hybrid design with a built-in tactical AI makes LLM games cheap. A minimal leaderboard could reuse Unciv's own AI the same way.**
- **CivRealm (2401.10568)** (obs, read in part):
  - It states its environment's limits less than its agents' limits: "tensor methods often yielding myopic strategies, and LLM-based agents still struggling with intricate reasoning".
  - On context: "the context length limitation of LLMs restricts their analysis to short time-frames."
  - It used Ray to parallelize "to mitigate the on-policy sample complexity of PPO".
  - I found no explicit speed quote. "Freeciv-web is slow" remains unverified.
- **Terra Nova (2511.15378)** (obs, read in part): it pitches JAX `shard_map` so "researchers can achieve higher throughput during training by scaling compute via parallel games". I found no explicit limitations section in the HTML (about 30k characters of text).
- **Digital Player/CivAgent (2502.20807)** (obs, §6):
  - Limitations: "restriction to a single gaming scenario and the absence of experiments on how human feedback data can be further utilized".
  - It also notes that worker simulation is "time-consuming in the rule-based strategy" in its Unciv-derived simulator.
  - **This hints at a Unciv speed bottleneck.**
- **CivWorldBench (2610.16450)** (obs, Appendix B):
  - "All dynamics come from one engine [Freeciv] and its built-in AI."
  - Frontier models were run on only "190 shared frozen decision points, 10% of the benchmark, to bound API cost".
  - **It is a Freeciv-based, frozen-decision-point benchmark, not a live env, so another active Civ-class line.**

**Uptake (Semantic Scholar citationCount, queried 2026-11-30; obs)**

| Paper | arXiv | Citations |
|---|---|---|
| CivRealm (ICLR'24) | 2401.10568 | 50 |
| Digital Player | 2502.20807 | 7 |
| Vox Deorum | 2512.18564 | 6 |
| CivBench V | 2604.07733 | 3 |

Terra Nova, CivWorldBench and CivBench VI returned HTTP 429 (unknown).

- **Trend:** 7 papers in about 34 months, five of them in 2025-26 (two in the last 3 months). The line is growing in paper count, but citations per paper are low apart from CivRealm (inferred).
- **Need:** every Civ V/VI paper runs on a closed, paid, stochastic, slow engine. CivRealm and CivWorldBench use Freeciv. Nobody uses an open Civ-V-rules engine at scale except CivAgent (stale).

**Community signals**
- **lmwilki/civ6-mcp:** 252★, MIT, pushed 2026-10-13 (obs). Blog post "I Gave an AI a Civilization to Run. It Built a Nuke" (lwilko.com) has a live leaderboard. Running it needs a copy of Civ VI. (obs, excerpt)
- **"Show HN: GPT Plays Civilization" (HN 50668715), posted 2026-11-27:** 2 points, 0 comments (obs, HN API). It is a Unciv fork with agent endpoints, varchasgopalaswamy/unciv-ai: 0★, GPL-3.0 host code, pushed 2026-11-27 (obs). The author claims GPT beats the built-in AI (3p excerpt).
  - **README (obs, gh api):** "Play Unciv against LLM opponents." It needs Linux with rootless Podman, JDK 21+, Python 3.12, and an OpenAI subscription sign-in. A per-turn "decision model" (Jev/Winnow-12B or OpenAI Luna) picks the effort level. The human plays through a browser play URL. The engine runs in containers in the background.
  - **So it is a human-vs-LLM play product, not an RL/benchmark env.** I found no Gym API, vectorization or leaderboard in the README (read in part, first ~4k characters).
  - **It overlaps only Option 1's LLM-agent interface part, and got no traction (2 points, 0 comments).**
- **ptezhub/Unciv:** 0★, MPL-2.0, pushed 2026-11-19, "headless agent host: intent kernel, MCP over HTTP" (obs). This is a second overlap on the MCP part.
- **Older projects:** CivAgent 169★ (last push 2025-03-17); CivRealm 166★ (last push 2024-09-11) (obs). Both are stale, so the earlier academic Civ environments are abandoned.
- **Attention pattern** (inferred): Civ-with-LLM gets attention mainly when it uses the real commercial game and tells a story (civ6-mcp at 252★, a blog post, a nuke anecdote). Unciv-based agent forks get about zero. Next to other game benchmarks, Civ attention is modest.

**Research value**
- A Civ-class game tests:
  - 300+ turn horizons
  - compounding economy
  - multi-agent diplomacy
  - a combinatorial per-turn action set (many units and cities)
  - fog of war
- CivBench VI's results show long-horizon failure modes:
  - Victory monitoring is only 0.05–0.29% of tool calls.
  - Agents follow through on their own stated plans only 48–66% of the time (RAG@10).

  (obs, excerpt) So the domain does tell models apart.
- No open, fast environment that matches Civ V rules and runs many games in parallel is known (obs from the prior 4x.md scan, plus this session's repo checks).

**Risks**
- **Trademark:** the Unciv README says not to use the Civilization name or impersonate the games (obs, excerpt). The environment would need a non-"Civ" name.
- **Upstream stance:** in #15536 (an iOS fork), yairm210 approves forks that abide by the license (obs, excerpt). I found no statement on bots.
- **MPL-2.0:** this is file-level copyleft. Modified Unciv files must stay MPL and be published; a separate Python wrapper can use any license (docs-level knowledge, not re-read).
- **JVM speed:** expected to be orders of magnitude below JAX (Terra Nova), but probably above Freeciv-web (inferred, unmeasured).
- **LLM eval cost:** about $31–229 per game on CivBench (obs). An open engine removes the game licence and the slow GUI but not the token cost. A smaller map or fewer turns is needed for a leaderboard to be affordable.
- **Revival risk:** Terra Nova or CivRealm could restart development (unknown).

## Verdict
**Scores** (1–5):

| Criterion | Score | Evidence |
|---|---|---|
| Novelty | 3 | Two Unciv agent forks exist, but unciv-ai is a human-vs-LLM product (containers, browser GUI, no gym or benchmark) and ptezhub is unread. civ6-mcp covers LLM+leaderboard, but only on the paid Civ VI. The open gap is only the vectorized RL API plus RL-hub adapters plus a leaderboard together, done well. |
| Research value | 4 | CivBench shows that 300-turn play exposes monitoring and commitment failures, and its own limits are cost, a single connection, and a paid game. |
| Community appeal | 2 | The Unciv-based Show HN got 2 points; real-Civ projects get the attention (252★). Appeal depends on a leaderboard and a story, not on the infrastructure. |
| Feasibility | 4 | The engine is mature and MPL-licensed, and fork work shows the singleton can be removed. Throughput is unmeasured. |
| Risk | 3 (moderate) | Naming must avoid "Civ". Overlapping forks may consolidate first. Token cost limits how many LLM games can be run. |

**Overall: a cool and valuable idea in research terms, and only partly novel, since the open RL/benchmark gap is real but the LLM-play angle is taken, and appeal is weak unless it becomes the standard.**
- **For:** CivBench's own limitations ask for exactly this: a cheap, open, reproducible, multi-agent, leaderboard-able Civ-class environment. Nothing open and full-fidelity offers RL-scale throughput.
- **Against:** the LLM-play part already exists as Unciv forks and got no traction. Pure-RL users prefer JAX speed (Terra Nova).

**Minimal compelling version:**
- a pip-installable headless Unciv server
- a PettingZoo/Gym API with N parallel games, plus a measured throughput number
- a text/MCP interface
- an OpenEnv/verifiers adapter
- a short-game (e.g. 100-turn, small map) leaderboard with costs under $5 per game

The differentiators are reproducible seeds, true multi-agent play (LLM vs LLM vs built-in AI), and published throughput.

**Revision note (2nd pass):** Novelty raised from 2 to 3 after reading the unciv-ai README. Research value stays at 4: Vox Deorum's tiny maps and CivBench V's 52,896 core-hours with non-reproducible games are direct evidence of need.

## Queries run
- 2nd pass:
  - arxiv.org/html limitation passages for 2401.10568, 2511.15378, 2604.07733, 2512.18564, 2502.20807, 2610.16450
  - Semantic Scholar citationCount for 7 IDs (3 hit 429)
  - gh api unciv-ai README; HN item 50668715
- web_search:
  - CivBench limitations, tokens, cost
  - "Claude plays Civ VI MCP" on Reddit/HN
  - Unciv: yairm210 statements on AI bots, forks and trademark
- gh api repos: varchasgopalaswamy/unciv-ai, ptezhub/Unciv, lmwilki/civ6-mcp, yairm210/Unciv, fuxiAIlab/CivAgent, bigai-ai/civrealm
- HN Firebase API: items 50668715 and 47152571
- Local: grep of research/deep/4x.md

## Not known
- **Citations and Terra Nova:** citation counts for Terra Nova, CivWorldBench and CivBench VI (Semantic Scholar returned 429); Terra Nova's explicit limitations (none found in its HTML).
- **Engine and fork details:**
  - Unciv headless turns per second.
  - What unciv-ai and ptezhub actually implement (no gym API in either is confirmed).
- **Community data:** Reddit r/Unciv and r/reinforcementlearning signals, and the civ6-mcp blog's view counts.
- **Upstream stance:** the maintainers' view on an upstream headless/RL API.
