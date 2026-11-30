# Landscape: 4X / grand strategy / tactics / RTS / sim environments (second pass, 2026-11-30)

Labels: **[obs]** = read from the primary source this session (GitHub stats come from the GitHub API on 2026-11-30, in the form ★ / last push / SPDX license); **[known]** = prior knowledge, not re-checked; **[inf]** = inferred. "pushed" means the last push date. It is a proxy for the last commit.

## Catalog

|Game|Env / project|Type|Players & info|Obs / action|Speed / impl|Maturity [obs unless noted]|License|Notes|
|---|---|---|---|---|---|---|---|---|
|**Civ-like (Civ V-inspired)**|[Terra Nova](https://github.com/trevormcinroe/terra_nova) ([arXiv 2511.15378](https://arxiv.org/abs/2511.15378))|JAX RL env|6-player FFA, imperfect info, diplomacy/trade/war, 4 win conditions [obs]|large structured obs; factorized action space of ~450 sub-spaces, sizes 2–2772 [obs, via search summary]|**JAX, shard_map across GPU mesh**; 10k procedural maps on HF [obs]|28★, pushed 2025-11-24, single author|MIT|Closest thing to a fast Civ env. "Inspired by" Civ V, so rules are simplified/original [inf]. No activity for ~12 months|
|Civ (Freeciv)|[CivRealm](https://github.com/bigai-ai/civrealm)|Gymnasium + LLM|N-player, imperfect|tensor + text; full Freeciv action set|Python client → **Freeciv-web Docker server**, Selenium for screenshots; slow|166★, pushed 2024-09-11, ICLR'24|GPL-3.0|Real Freeciv rules; stale for 2+ years|
|Civ (Freeciv)|[freeciv-bot](https://github.com/chris1869/freeciv-bot)|bot API|N|structured|Python websocket|18★, 2023-08-14|GPL-3.0|Ancestor of CivRealm|
|Civ (Freeciv)|[freeciv](https://github.com/freeciv/freeciv) / [freeciv-web](https://github.com/freeciv/freeciv-web)|open-source game (C)|N|server protocol, Lua scripting|C server; can run headless|1,639★ pushed 2026-11-29 / 2,220★ pushed 2026-03-27|GPL-2.0 / NOASSERTION|Basis for any faithful headless Civ-like. No Rust/JAX rewrite found|
|Civ V clone|[Unciv](https://github.com/yairm210/Unciv)|open-source game (Kotlin)|N|JSON saves, AutoPlay feature ([#10176](https://github.com/yairm210/Unciv/issues/10176))|JVM; AI-vs-AI simulation is feasible: a third party ran **250k simulated games** ([#15448](https://github.com/yairm210/Unciv/issues/15448), [unciv-lab-findings](https://github.com/WhoIsJohannes/unciv-lab-findings))|11,683★, pushed 2026-11-30|MPL-2.0|Most faithful open Civ V ruleset; no official gym|
|Civ V clone|[CivAgent](https://github.com/fuxiAIlab/CivAgent) / [Digital Player](https://arxiv.org/abs/2502.20807)|LLM agent on Unciv|N, diplomacy chat|text|Unciv + Python|169★, pushed 2025-03-17|MPL-2.0|Focus is human-like diplomacy|
|Civ V clone|[RL-per-Unciv](https://github.com/LucaVecchietti/RL-per-Unciv)|toy Gymnasium|1P|7-dim obs, 7 actions [obs]|via JSON save files|0★, 2026-06-01|MIT|Toy|
|Civ V clone|[unciv-ai](https://github.com/varchasgopalaswamy/unciv-ai)|unknown|—|—|—|0★, 2026-11-27|GPL-3.0|README not read|
|Civilization V|[Vox Deorum](https://github.com/vox-deorum/vox-deorum) ([arXiv 2512.18564](https://arxiv.org/abs/2512.18564))|hybrid LLM+X AI mod|N|LLM for macro strategy; tactics delegated to the algorithmic AI or RL [obs]|real Civ V + Vox Populi (paid, Windows) [inf]|113★, pushed 2026-11-30|NOASSERTION|Active; LLM-focused|
|Civilization V|[CivBench (Civ V, COLM 2026)](https://arxiv.org/abs/2604.07733)|LLM bench|N|text|real game|2026|paper CC BY-NC-SA|Progress-based scoring|
|Civilization VI|[civ6-mcp](https://github.com/lmwilki/civ6-mcp) / [CivBench (Civ VI)](https://arxiv.org/abs/2609.02459)|LLM bench via MCP|N, partial obs|76 MCP tools; >300 turns per game [obs]|real Civ VI (paid); slow|252★, pushed 2026-10-13|MIT|23-run pilot [obs]|
|Civ IV|[ConQueror](https://github.com/SKRYMr/ConQueror)|RL agent|—|—|real Civ IV|0★, 2026-02-25 (search result)|—|Hobby|
|Civ-like|[DSGBench](https://arxiv.org/abs/2503.06047)|LLM multi-game|varies|text|—|2025|—|read in part|
|Civ-likes|C-evo, FreeCol, Clash of Civilizations|open-source games with AI plugin APIs|N|internal|Delphi/Java|[known]|GPL|No gym found|
|**Polytopia**|[superhuman-polytopia-bot](https://github.com/kevinz917/superhuman-polytopia-bot) + [Polytopia Bench](https://github.com/kevinz917/superhuman-polytopia-bot/blob/main/benchmark/INDEX.md) ([blog](https://thekevinz.com/blog/polytopia-bot))|Rust engine + JAX/CUDA sim + RL + LLM-writes-bot bench|1v1 and 4-FFA, fog|planes + globals; autoregressive actions with legal masks|~120k samples/s in distributed training [obs]|40★, pushed 2026-11-12|Apache-2.0|Steam 2.17.3 rules, **Bardur only**; validated on 27,785 transitions; beats Crazy AI 48–0. Bench: 13 models, 23,400 games [obs]|
|Polytopia|[polybots-engine](https://github.com/polybots-dev/polybots-engine)|vectorized engine (Rust + Python, CPU/CUDA)|2–4P, fog views + legal moves|numpy arrays|**517k decisions/s on 18 CPU cores; 664k on GPU at 65k games; ~1M on 8×8** [obs]|2★, pushed 2026-11-23|Apache-2.0|Rules v124 (game 2.18), **all tribes including the 4 special tribes**, boards 11–30; 1,097 recorded games replay exactly; no rewards; explicit Midjiwan trademark disclaimer [obs]|
|Polytopia|[bengreff/polytopia](https://github.com/bengreff/polytopia)|headless real-game rules + RL|1v1 World Championship format, all 12 regular tribes, fog|—|runs **the game's own compiled GameLogicAssembly** headlessly; you need your own game copy [obs]|1★, pushed 2026-11-28|none|98% vs Crazy AI; imitation of 7,732 human games [obs]|
|Polytopia|[PolyEnv](https://github.com/FryOne2137/PolyEnv)|Python + C++ env|2P+, 12 regular tribes, no special tribes|numpy; VectorGameEnv, MctsPool, SelfPlayPool [obs]|C++|8★, pushed 2026-11-09|MIT|Unofficial "Polytopia-like"|
|Polytopia|[Polyfish](https://github.com/HenBOMB/Polyfish)|Rust engine + extractor|1v1|fog obs|Rust|19★, pushed 2026-11-30|NOASSERTION (engine Apache-2.0 per kevinz917's notices)|Upstream of the kevinz917 rules|
|Polytopia|[Tribes (QMUL)](https://github.com/GAIGResearch/Tribes)|Java framework|2–4P|forward model|Java|111★, pushed 2022-08-25|none|Older approximation; stale|
|Polytopia|[tribes-rl](https://github.com/pham-tuan-binh/tribes-rl)|PufferLib C env|2P|tensors|C|18★, pushed 2026-07-08|NOASSERTION|Based on Tribes|
|Polytopia|[PolyVision](https://github.com/NeoLorenzo/PolyVision) / [polytopia_rl](https://github.com/ClaireBookworm/polytopia_rl)|narrow RL|1P economy|—|Java via Py4J|1★, 2026-09-30|none|10-turn economy task|
|Polytopia-like|[polyterra-env](https://github.com/raphael-64/polyterra-env)|PettingZoo|N|—|Python|0★, 2026-02-06|none|Toy|
|Polytopia|[Bibliofile/polytopia](https://github.com/Bibliofile/polytopia), [polytopia_python](https://github.com/DylanHannaScience/polytopia_python)|battle sims|—|—|—|4★ 2020 / old|MIT / —|Abandoned|
|Generic TBS|[Stratega](https://github.com/GAIGResearch/Stratega)|C++ framework|N|forward model|C++/Python|58★, pushed 2025-06-10|none|Configurable|
|Generic TBS|[reinforce-tactics](https://github.com/kuds/reinforce-tactics)|TBS gym|2P|—|Python|17★, pushed 2026-11-28|Apache-2.0|Original game|
|Blood Bowl|[Botbowl](https://github.com/njustesen/botbowl)|gym|2P, stochastic|spatial + non-spatial|Python|140★, pushed 2026-03-30|NOASSERTION|Low activity|
|RTS|[MicroRTS](https://github.com/Farama-Foundation/MicroRTS) / [MicroRTS-Py](https://github.com/Farama-Foundation/MicroRTS-Py)|gym + competition|2P|grid; MultiDiscrete|Java via JPype|369★ / 296★, both pushed 2025-08-11|GPL-3.0 / MIT|Toy RTS|
|RTS|[Deep RTS](https://github.com/cair/deep-rts)|gym|2P|grid/pixels|C++|[known]|MIT|Old|
|StarCraft II|[PySC2](https://github.com/google-deepmind/pysc2), [SMAC](https://github.com/oxwhirl/smac), [SMACv2](https://github.com/oxwhirl/smacv2)|RL / MARL|2P / micro|feature layers|real SC2 binary|8,341★ pushed 2024-07-23; 1,377★ / 334★ pushed 2024-02|Apache-2.0 / MIT|Effectively unmaintained|
|StarCraft II|TextStarCraft2 / LLM-PySC2|LLM bench|2P|text|real SC2|[known]|—|—|
|Brood War|BWAPI / SSCAIT|bot API|2P|C++|real game|[known]|LGPL|—|
|Dota 2|OpenAI Five|closed|5v5|—|—|[known]|—|No public env|
|Lux AI|[S1](https://github.com/Lux-AI-Challenge/Lux-Design-2021), [S2](https://github.com/Lux-AI-Challenge/Lux-Design-S2), [S3](https://github.com/Lux-AI-Challenge/Lux-Design-S3)|competition, JAX (S2/S3)|2P|grid|JAX|904★/398★/354★; pushed 2022-07 / 2024-01 / 2025-02|Apache-2.0|Seasons have ended|
|Halite|Kaggle Halite I–IV|competition|2–4P|JSON|Python|[known]|MIT|Ended|
|Neural MMO|[environment](https://github.com/NeuralMMO/environment)|MARL|128+ agents|structured|Python|581★, pushed 2024-08-30|MIT|Stale|
|Generals.io|[generals-bots](https://github.com/strakam/generals-bots) + [superhuman agent paper](https://arxiv.org/abs/2606.23348)|gym/PettingZoo (JAX)|2P, fog|grid|JAX|133★, pushed 2026-10-10|NOASSERTION|Superhuman via self-play (2026)|
|Age-like|[Age of LLM](https://arxiv.org/abs/2606.24391)|LLM 1v1 bench|2P, fog, diplomacy|JSON actions on a 13×7 grid|**private engine**|2026|—|Not open|
|Wesnoth|[wesnoth](https://github.com/wesnoth/wesnoth) Lua AI ([AI framework](https://wiki.wesnoth.org/Wesnoth_AI_Framework), [ML Recruiter](https://wiki.wesnoth.org/Machine_Learning_Recruiter))|mod hook|2–N, stochastic|Lua|real game, GPL|7,014★, pushed 2026-11-30|GPL-2.0|No maintained gym|
|Wesnoth|[tgambim/wesnoth-rl-agent](https://github.com/tgambim/wesnoth-rl-agent), [ARLinBfW](https://github.com/DStelter94/ARLinBfW), [wesnoth-2077](https://github.com/mattiabestiaccia/wesnoth-2077), [momom2/Wesnoth-AI](https://github.com/momom2/Wesnoth-AI)|hobby RL / agent layers|—|—|—|2★ 2023; 3★ 2020; 0★ 2026-10; 1★ 2026-11|— / MIT|Toy or abandoned; wesnoth-2077 includes a headless smoke test [obs, description only]|
|HoMM III|[vcmi-gym](https://github.com/smanolloff/vcmi-gym) → MMAI shipped in VCMI 1.7 ([VCMI](https://github.com/vcmi/vcmi))|Gym (**combat only**)|2P tactical battles|—|VCMI C++ (open engine; needs original HoMM3 assets)|41★, pushed 2026-11-30; VCMI 6,052★|Apache-2.0 / GPL-2.0|The adventure-map/strategic layer has no env [obs: the README says combat AI]|
|MoO-like|[FreeOrion](https://github.com/freeorion/freeorion) ([Python AI API](https://freeorion.org/index.php/AI_Python_API))|open-source space 4X with a Python AI|N, imperfect|Python AI client|C++ server|1,069★, pushed 2026-11-29|GPL (no SPDX)|**No RL or LLM env found**|
|Red Alert|[OpenRA](https://github.com/OpenRA/OpenRA)|mod hook|N|C#|real engine|17,877★, pushed 2026-11-22|GPL-3.0|No standard gym|
|0 A.D.|[0ad/0ad](https://github.com/0ad/0ad) mirror (has a zero_ad RL interface [known])|RL interface|N|JSON|real game|2,827★; **GitHub mirror archived**, pushed 2024-08|NOASSERTION|Development moved to Gitea [inf]|
|Factorio|[FLE](https://github.com/JackHopkins/factorio-learning-environment) ([paper](https://arxiv.org/abs/2503.09617))|LLM bench|1P+|Python code|real headless server|1,224★, pushed 2026-09-18|NOASSERTION|Crowded niche|
|Factorio|[FactorioGym](https://github.com/divagr18/FactorioGym), [Factoriax](https://arxiv.org/abs/2610.05569)|RL / JAX|1P|grid|C sim / JAX|5★, 2026-10-01|Apache-2.0|—|
|OpenTTD|[OpenTTD](https://github.com/OpenTTD/OpenTTD) NoAI/GS|mod hook|N|Squirrel|real game|8,545★, pushed 2026-11-30|NOASSERTION (GPL-2.0)|No gym found|
|Mindustry|[Mindustry](https://github.com/Anuken/Mindustry)|mod hook|N|Java|real game|30,023★, pushed 2026-11-18|GPL-3.0|No gym found|
|Dwarf Fortress|[df-ai](https://github.com/BenLubar/df-ai), [DFHack](https://github.com/DFHack/dfhack), [dwarf_fortress_mcp](https://github.com/Dicklesworthstone/dwarf_fortress_mcp), [df-llm](https://github.com/ma9o/df-llm)|scripted AI / MCP for LLMs|1P|Lua/C++/MCP|real game|282★ 2022 (Zlib); 2,068★ 2026-11; 27★ 2026-11-30 (MIT); 0★|mixed|LLM control layers emerging; no benchmark|
|RimWorld|[RLE](https://github.com/AppSprout-dev/RLE) ([site](https://rle.appsprout.dev/)), [rimagent](https://github.com/zorrobyte/rimagent)|LLM bench / agent|1P colony|MCP / mod bridge|real game (paid)|9★ 2026-10-23; 70★ 2026-09-22|MIT|Exists, still young|
|SimCity|[gym-city](https://github.com/smearle/gym-city)|RL gym|1P|map tensors|Micropolis C++|167★, pushed 2026-06-05|MIT|Revived recently|
|Hearts of Iron IV|[hoi4-agent-harness](https://github.com/Xocas12/hoi4-agent-harness)|LLM harness|N|delta text|real game, real-time|5★, pushed 2026-11-30|MIT|Hobby|
|Europa Universalis / CK|[eu4-llm-diplomacy](https://github.com/yuufey/eu4-llm-diplomacy), EU5 advisors ([grand-strategist](https://github.com/filipferris/grand-strategist)), CK3 [Voices of the Court](https://github.com/Voices-of-the-Court/VOTC)|LLM NPC/advisor mods|—|—|real game|6★; —; 20★ (GPL-3.0)|—|Flavor/advisor tools, not benchmarks or envs|
|Advance Wars|[awbw_bot](https://github.com/Aleexm/awbw_bot), [KAWAI](https://github.com/Ardamax/KAWAI), [aw_ai_v2](https://github.com/LunacyN-gh/aw_ai_v2), [infiniteawdr](https://github.com/TorMechia/infiniteawdr), [WarsWorld](https://github.com/WarsWorld/WarsWorld), [sp00nznet/advancewars](https://github.com/sp00nznet/advancewars), [AWGW](https://github.com/CBSkarmory/AWGW), [PyWars](https://github.com/dsimon96/PyWars)|bots / clones / port|2–4P|—|—|4★ 2024; 0★; 0★ 2026-09; 1★ 2025; 139★ 2025-09 (AGPL); 4★ 2026-10 (MIT); 8★; 7★ 2019|mixed|**No gym or benchmark**|
|Into the Breach|[breach](https://github.com/seanstephenson/breach), [gist solver](https://gist.github.com/CyberShadow/156f1582b2fc8108e74b5e12965fccc0)|solvers|1P|—|—|hobby|—|No env|
|XCOM|[OpenXcom](https://github.com/OpenXcom/OpenXcom); [XCOM-inspired MCTS paper](https://cspages.ucalgary.ca/~richard.zhao1/publications/2023exag-convolutional_autoencoder.pdf)|engine / academic toy|1P vs AI|—|C++|2,259★, pushed 2026-09-28|GPL-3.0|Needs original assets; no gym|
|Hex wargames|[atlatl](https://github.com/brianwade1/atlatl-public), [solo-wargame-ai](https://github.com/AlexBatrakov/solo-wargame-ai), [arXiv 2502.13918](https://arxiv.org/abs/2502.13918), [WGSR-Bench](https://arxiv.org/abs/2506.10264)|research toys / LLM bench|2P / 1P|—|Python|0★ 2026-10; 1★ 2026-05|MIT|Small|
|CMO|Command: Modern Operations Lua API, pycmo|mod hook|N|Lua|paid|[known]|proprietary|—|
|Football management|[FM-Bench](https://arxiv.org/abs/2608.18423), [FromPitch2Board](https://arxiv.org/abs/2609.34710)|LLM benches|1P vs league|26 tools; 20 seasons; ~340–400 decisions [obs]|deterministic sims|2026|—|Now covered|
|Sports GM|[ZenGM](https://github.com/zengm-games/zengm)|open sim (TS)|1P vs league|—|TS|482★, pushed 2026-11-29|NOASSERTION|No gym found|
|Multi-game|[Orak](https://arxiv.org/abs/2506.03610), [Eurogames arena](https://arxiv.org/abs/2610.35773), [BattleAgentBench](https://github.com/THUDM/BattleAgentBench), [LMGame-Bench](https://arxiv.org/abs/2505.15146)|LLM benches|varies|text|—|2025–26|—|Shallow coverage per game|

## Notable details
- **Polytopia is saturated for RL as of Nov 2026 [obs].** Four independent engines exist:
  - kevinz917's engine (Apache-2.0, Bardur only, plus Polytopia Bench).
  - **polybots-engine** (Apache-2.0, all tribes including special tribes, boards 11–30, 2–4 players, ~0.5–1M decisions/s on CPU/GPU, replays 1,097 recorded online games exactly).
  - bengreff (runs the game's own compiled logic and requires a game copy).
  - PolyEnv (C++, the 12 regular tribes).

  IP posture: all are unofficial and carry Midjiwan trademark disclaimers. polybots-engine ships rule *data* written from the game's own rule data, so there is some legal exposure if Midjiwan objects [inf]. What remains open is a polished standard Gym/PettingZoo + LLM-text wrapper and a public leaderboard [inf]; none of these engines has a community following yet (≤40★).
- **Civ, for RL:** Terra Nova (JAX, 6-player FFA, ~450 factorized sub-actions) is the only fast Civ-like engine found. It has one author and 28★, its last push was 2025-11, and its rules are original ("inspired by") [obs]. CivRealm is real Freeciv but slow and stale since 2024-09 [obs]. Unciv can run batch AI-vs-AI simulations at scale (a third party ran 250k games), but it has no gym [obs].
- **Civ, for LLMs:** civ6-mcp/CivBench (252★, active), CivBench V, Vox Deorum (113★, active) and CivAgent. All of them drive real paid games or Unciv, and none suit RL-scale training [obs/inf].
- **Searches for a Civ engine in Rust/JAX** ("civilization jax environment", "4X strategy gymnasium environment 2026", "freeciv rust rewrite engine", `gh` "freeciv gym") found only Terra Nova. The `gh` search for "freeciv gym" returned 0 repos [obs].
- RTS staples are aging: SMAC/SMACv2 and PySC2 have had no push since 2024; MicroRTS was last pushed 2025-08; Lux S3 2025-02; Neural MMO 2024-08; the 0 A.D. GitHub mirror is archived [obs].
- **Newly covered since the first pass:** HoMM3 combat (vcmi-gym, whose model shipped as the MMAI AI in VCMI 1.7), football management (FM-Bench, FromPitch2Board), RimWorld (RLE) and Generals.io (superhuman agent paper) [obs].

## Gaps (ranked)
1. **Faithful, maintained, headless Civ-class 4X with RL and LLM interfaces.** It is still under-served:
   - Terra Nova is fast but has one author, has been idle for a year, and uses an original ruleset.
   - CivRealm is slow, stale and Docker/browser-bound.
   - The LLM benches need paid games and run tens of games, not millions.

   Opportunity: wrap **Unciv** (MPL-2.0; batch simulation is already shown feasible) or the **Freeciv** server (GPL-2.0, active) as a vectorized headless env with tensor and text interfaces. Both licenses allow shipping it. Searches: listed in Notable details.
2. **Advance Wars-style tactics.** AWBW gives a large PvP community and replay corpus. The genre has CO powers, fog, luck rolls and a medium horizon. What exists: about 8 hobby bots and clones (≤8★ apart from WarsWorld's 139★ human-play web app), and no gym or benchmark [obs]. IP: Nintendo owns it, so ship a mechanics-equivalent clone with original art [inf]. Queries: "Advance Wars reinforcement learning environment github AWBW bot", "Advance Wars gym environment python", "AWBW AI bot machine learning", "Advance Wars AI self-play neural network", "\"Advance Wars\" LLM benchmark agent", `gh` "advance wars ai".
3. **Open-source space and fantasy 4X: FreeOrion and the HoMM3 strategic layer.**
   - FreeOrion (GPL, active, 1,069★) already has a Python AI client API, but no RL or LLM env was found (queries: "FreeOrion AI python reinforcement learning", "FreeOrion LLM agent").
   - VCMI's adventure map, the strategic layer of HoMM3, has no env; vcmi-gym covers combat only.

   Low IP risk for FreeOrion. VCMI needs the original HoMM3 assets [obs].
4. **Battle for Wesnoth.** It is GPL, active (7,014★) and fully shippable, with stochastic combat and campaigns. The RL attempts are 0–3★ and abandoned or embryonic: tgambim 2023, ARLinBfW 2020, wesnoth-2077 2026 [obs]. Queries: "Battle for Wesnoth reinforcement learning gym", "wesnoth gym environment deep learning", "Wesnoth AlphaZero", "Wesnoth LLM agent", `gh` "wesnoth reinforcement".
5. **Paradox-style grand strategy (EU, CK, HoI, Stellaris) and modern 4X (Old World, Humankind, Endless Legend, Age of Wonders).** What exists is only LLM advisor or NPC-dialogue mods and one 5★ HoI4 harness; there is no env or benchmark [obs]. All are closed games, so the env must be an original "grand-strategy-lite" design [inf]. Queries: "Europa Universalis LLM agent", "Europa Universalis reinforcement learning environment", "Crusader Kings LLM AI mod", "Stellaris AI agent LLM mod benchmark", "grand strategy game reinforcement learning environment open source 2026", "Old World Mohawk AI modding LLM", "Humankind OR Endless Legend AI research", "Age of Wonders AI reinforcement learning". All returned forum posts or mods only.

Also uncovered: Into the Breach/XCOM (hobby solvers only; queries: "Into the Breach reinforcement learning OR solver", "\"Into the Breach\" LLM benchmark", "XCOM reinforcement learning environment tactics", "OpenXcom AI reinforcement learning"), Northgard, Against the Storm, Anno (nothing relevant found), OpenTTD and Mindustry (mod hooks only), ZenGM (no gym).

**Verdicts.** Polytopia is *covered*: several fast exact engines exist, including one with all tribes. Civ is *partially covered*: one fast simplified JAX clone, slow or real-game LLM benches, and no faithful fast env.

## Sources
GitHub API (`gh api repos/...`) on every repo linked above, 2026-11-30. READMEs read: kevinz917/superhuman-polytopia-bot (+INDEX.md, THIRD_PARTY_NOTICES.md), polybots-engine (read in part), bengreff/polytopia (read in part), PolyEnv, vcmi-gym (read in part), terra_nova (read in part), unciv-lab-findings (read in part), RL-per-Unciv, bigai-ai/civrealm. Issue: https://github.com/yairm210/Unciv/issues/15448. arXiv abstracts: 2401.10568, 2502.20807, 2503.06047, 2503.09617, 2511.15378 (via search summary), 2512.18564, 2604.07733, 2606.23348, 2606.24391, 2608.18423, 2609.02459, 2609.34710, 2610.05569. Others: https://thekevinz.com/blog, https://ojs.aaai.org/index.php/AIIDE/article/download/7438/7287/10882, https://wiki.wesnoth.org/Machine_Learning_Recruiter, https://vcmi.eu/Mod%20Repository/AI/MMAI, https://freeorion.org/index.php/AI_Python_API, https://rle.appsprout.dev/.

## Not known
- Terra Nova's exact rule coverage and throughput: the paper was not read; its details come from a search summary.
- CivBench (Civ V) code release status.
- Whether Midjiwan has commented on the community engines.
- 0 A.D.'s current upstream RL interface status: the Gitea repo was not checked.
- TextStarCraft2, BWAPI, OpenAI Five and CMO rows remain [known], not re-verified.
