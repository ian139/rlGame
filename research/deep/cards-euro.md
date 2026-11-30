# Deep research: gaps #6–#9 (cards, wargames, TFM, MTG/TCG, roguelites)
Date: 2026-11-30. Partial pass. Context ran short, so searches stopped early. Labels: **obs** = read this session (gh TSV or README text). **prior** = from the existing rlGame scan, not re-checked. **inf** = my inference. "README in part" = only the first part of a README was read. Stars and push dates are from `gh api` search results (obs). Where a field was not in the readable output, it is marked "unverified".

Rate note: the GitHub search bucket (30/min) was exhausted at the start. Paced retries worked. Some eval output was elided in the record, so some results could not be recovered and are listed under "Not run".

## New finds

| Gap | Project (URL) | What it is | ★ / last push / license | Does it close the gap? |
|---|---|---|---|---|
| #6 TS | [mihaild/DeepStruggle](https://github.com/mihaild/DeepStruggle) | C++ Twilight Struggle engine (Deluxe ed.), player-plug interface, tournaments, NashPG self-play RL stack, web leaderboard (README in part) | 8★ / 2026-11-30 / MIT (obs) | **Partially.** Strongest TS RL stack found. No gymnasium/PettingZoo API seen. |
| #6 TS | [alekpinel/struggler](https://github.com/alekpinel/struggler) | Python TS engine "built so AI agents can be trained and evaluated"; includes an **LLM bot** that reads rules and a strategy guide (README in part) | 3★ / 2026-08-20 / MIT (obs) | **Partially.** Engine plus LLM harness. Prior scan said "no LLM harness"; that is now wrong. |
| #6 TS | [glowsplint/twilight-struggle-py](https://github.com/glowsplint/twilight-struggle-py) | CLI Python port; stated goal is an RL player (README in part; RL not yet shown) | 12★ / 2026-04-14 / none (obs) | No. Intent only. |
| #6 TS (mirror?) | [dustinheestand/DeepStruggle](https://github.com/dustinheestand/DeepStruggle), [JamesYouL2/struggler](https://github.com/JamesYouL2/struggler) | Same READMEs as the two projects above | unverified | Probably forks/mirrors. Not counted as separate work. |
| #6 COIN | [sellmerfud/fitl](https://github.com/sellmerfud/fitl) | Scala implementation of the Tru'ng bots for GMT's *Fire in the Lake* (console app, v1.55) | 17★ / 2026-10-17 / MIT (obs) | **Partially.** Bot for COIN, not a headless env. |
| #6 COIN | [joeloverbeck/fire-in-the-lake](https://github.com/joeloverbeck/fire-in-the-lake) | "Software to run the bots" of *Fire in the Lake* (README 293 chars) | unverified | Partially, as above. |
| #6 PoG | [ramyahoo88/Paths_of_Glory_solo](https://github.com/ramyahoo88/Paths_of_Glory_solo) | "General Staff" card-driven solo bot for either side over the full campaign (branch `claude-bot`; README in part) | unverified | **Partially.** A bot, not an env. |
| #6 PoG | [rally-the-troops/paths-of-glory](https://github.com/rally-the-troops/paths-of-glory) | Digital implementation of *Paths of Glory* with GMT permission; source by Nathan Forget and Tor Andersson, Copyright 2025 (README in part) | unverified | Possibly a rules engine (inf). Headless API not verified. |
| #6 Imperial Struggle | [oga8867/imperial-struggle-releases](https://github.com/oga8867/imperial-struggle-releases) | Unofficial Windows adaptation with solo AI, local 2P and online play (README in part) | unverified; source availability unverified | Partially. Only if source/API exists. |
| #6 Labyrinth | [S2000Erwin/labyrinth](https://github.com/S2000Erwin/labyrinth) | Work-in-progress Stanza GUI for *Labyrinth* (2022); no AI in readable README | unverified | No. |
| #6 Labyrinth | [tharkad/lwotai](https://github.com/tharkad/lwotai) | Python CLI for *Labyrinth: War on Terror*; does not track deck or cards (README in part) | unverified | No. Assistant tool; AI role unclear. |
| #7 TFM | [rusliksu/tm-ai](https://github.com/rusliksu/tm-ai) | **LLM player**: a Python server makes moves via any OpenRouter model; drives a fork of bafolts/terraforming-mars (the TS server); chain-of-thought per move (README in part) | 0★ / 2026-11-28 / Apache-2.0 (obs) | **Partially.** Contradicts the prior claim that nobody wrapped the TS engine. LLM only. No RL, no standard API, full card pool not confirmed. |
| #7 TFM | [mcouquetes/terraforming-mars-ai](https://github.com/mcouquetes/terraforming-mars-ai) | Python TFM engine (base + Corporate Era + Prelude, 2–5P, draft); rule bot, MCTS, ridge-regression card-strength learning (README in part, Italian) | 1★ / 2026-10-26 / GPL-3.0 (obs) | **Partially.** Simulator with a card-strength learner. Not a full-pool env; no gym API seen. |
| #7 TFM | [niels32167/tfm-with-bots](https://github.com/niels32167/tfm-with-bots) | Rust rules engine + browser GUI, "about 260 unique cards", AI ladder trained on human and self-play games, goal: beat a human in 2P without seeing hidden cards (README in part) | unverified | **Partially.** Closest to a full-pool, RL-targeted TFM engine. Engine coverage vs full pool unverified. |
| #7 TFM | [jankeromnes/terraforming-mars-bot](https://github.com/jankeromnes/terraforming-mars-bot) | Proof-of-concept bot for bafolts' TS server (README in part) | 13★ / 2024-03-22 / MIT (obs) | No. Stale. |
| #7 TFM | MarsMind (web-search snippet only) | AI advisor at a physical table; Claude and Codex each played one seat online | unverified; no repo found | Unverified. Not counted. |
| #7 Ares | none found | Only a review page (lottespeelt.nl) | — | No env found. |
| #8 MTG | [zachmay/mtg-bench](https://github.com/zachmay/mtg-bench) | **Full-game LLM benchmark on Forge**: 8 agents cube-draft, deck-build, play round-robin Bo3, Bradley-Terry ratings, token/cost analytics (README in part) | unverified | **Partially, most of the way.** Closest to a full-game LLM bench. Draft + constructed, not a gym. |
| #8 MTG | [lumlaolao/spike-eval](https://github.com/lumlaolao/spike-eval) | LLM takes a seat in Forge vs human, Forge AI, or another model; eval is Magic puzzles (README in part) | unverified | Partially. Puzzle eval, not full games. |
| #8 MTG | [levineuwirth/arcana](https://github.com/levineuwirth/arcana) | Rust MTG rules engine: "20,590 cards implemented", zero `unsafe`, web client (README in part); RL/LLM interface not seen | unverified; license unverified | **Partially.** Big card-pool engine. No gym or LLM API seen. Candidate substrate. |
| #8 MTG | [loopflowstudio/manabot](https://github.com/loopflowstudio/manabot) | RL self-play bots ("superhuman MTG"), action-scoring network (README in part) | unverified | Partially. RL project, not a published env. |
| #8 MTG | [jacklionheart/managym](https://github.com/jacklionheart/managym) | C++ MTG engine for RL | 1★ / 2026-01-17 / none / **archived: true** (obs) | No. Archived. |
| #8 MTG | [anchapin/manamind](https://github.com/anchapin/manamind) | "superhuman" MTG RL agent | 1★ / 2026-11-30 / none (obs) | Partially. Agent, no env API seen. |
| #8 MTG | [joistef/claude-mtg](https://github.com/joistef/claude-mtg) | Claude as LLM opponent in Forge | 0★ / 2026-03-26 / none (obs) | Partially. Single-opponent harness. |
| #8 MTG | [mattshoe/mtg-battle-bots](https://github.com/mattshoe/mtg-battle-bots) | AI agents play at speed, full decision transcripts | 0★ / 2026-09-27 / MIT (obs) | Partially. Engine unverified. |
| #8 MTG | [KoalaTrapLord/commander-ai-lab](https://github.com/KoalaTrapLord/commander-ai-lab) | Commander platform: Forge sim + Monte Carlo, LLM deck builder | 4★ / 2026-04-06 / none (obs) | Partially. Deck-building focus. |
| #8 MTG | [WillWroble/MageZero](https://github.com/WillWroble/MageZero) | Framework for deck-local RL agents (each deck is a subgame) (README in part) | unverified | Partially. Engine not confirmed in readable text. |
| #8 MTG | Forge [Card-Forge/forge](https://github.com/Card-Forge/forge), XMage [magefree/mage](https://github.com/magefree/mage) | Rules engines | Forge 2941★ / 2026-11-30 / GPL-3.0; XMage 2424★ / 2026-11-29 / MIT (prior, re-checked via search TSV for Forge only) | Base engines, not envs. |
| #8 FAB | [FinlaMor/FAB_Sim](https://github.com/FinlaMor/FAB_Sim) | Python Flesh and Blood engine "built as a research platform for training RL agents", FAB Comprehensive Rules, combat chain, LIFO stack (README in part) | unverified | **Partially.** Engine with RL intent. Gym API unverified. |
| #8 FAB | [fyendal.net](https://fyendal.net/) / its repo | Server-authoritative FaB platform with matchup-aware practice bots (README in part) | unverified | Partially. Practice bots, no env. |
| #8 Netrunner | [mtgred/netrunner](https://github.com/mtgred/netrunner) | Jinteki.net rules engine (Clojure), card implementation sheet (README in part) | unverified | Base engine. |
| #8 Netrunner | [lelongg/netrunner](https://github.com/lelongg/netrunner) ("Pocket Rig") | Jinteki engine in-browser; **MCP server lets an LLM join a game and play** (README in part) | unverified | **Partially.** LLM harness on Jinteki. |
| #8 Netrunner | [nicanadian/nzg-netrunner](https://github.com/nicanadian/nzg-netrunner) | "Netrunner · Local Table" offline game, v0.3.0 alpha (README in part) | unverified | No env observed. |
| #8 Lorcana | [TheCardGoat/tcg-engines](https://github.com/TheCardGoat/tcg-engines), [ngroover/lorcana](https://github.com/ngroover/lorcana) | Lorcana engine and simulator (prior; README output for these was elided) | ~8★ / 4★ (prior) | Engine exists. No benchmark found. Not re-read this session. |
| #8 SWU / One Piece | [Harsh-Patel73/One-Piece-Mono-Repo](https://github.com/Harsh-Patel73/One-Piece-Mono-Repo) | Repo description "For simulator + AI training" (submodule, no README read) | 0★ / 2026-04-23 / none (obs) | No. Too thin. |
| #8 SWU | [SWU-Petranaki/SWUOnline](https://github.com/SWU-Petranaki/SWUOnline) | Star Wars Unlimited engine/bot (README output elided) | unverified | Unverified. Not checked. |
| #8 LLM bench (TCG) | PTCG-Bench, arXiv 2605.29653 (web search, EMNLP 2026 Findings) | LLM agents on Pokémon TCG (prior/snippet) | — | Not in gap; shows TCG LLM benches exist for Pokémon only. |
| #9 LBAL | [andy35p/luck-be-a-landlord-ai](https://github.com/andy35p/luck-be-a-landlord-ai) | Chinese-language Luck be a Landlord project with a rules env, heuristics, predictor, behaviour cloning; **project stopped 2026-11-11** (README in part). V158 frozen, V159 HOLD; "complete game-rule coverage" gaps remain | unverified | **Partially.** Abandoned; the rules env is incomplete. |
| #9 Inscryption | [Andre-PSa/Inscryption-ML-Model](https://github.com/Andre-PSa/Inscryption-ML-Model) | PPO agent on an engine written from scratch for Kaycee's Mod; v1.0 **wins 95.7%** of 33 transcribed encounters vs 6.6% random (README in part) | unverified | **Partially.** One mod, one frozen version. Engine ties to Kaycee's Mod, not base game. |
| #9 Monster Train | [Monster-Train-2-Modding-Group/Trainworks-Reloaded](https://github.com/Monster-Train-2-Modding-Group/Trainworks-Reloaded) | BepInEx 5 modding framework for MT2 (README in part). No bot or env. | 5★ / 2026-11-26 / MIT (obs) | No. |
| #9 Cobalt Core | [Shockah/Nickel](https://github.com/Shockah/Nickel), [Shockah/Cobalt-Core-Mods](https://github.com/Shockah/Cobalt-Core-Mods) | Mod API / loader (no sim or bot) | 11★ / 2026-05-17 / Apache-2.0; 10★ / 2026-10-12 / Apache-2.0 (obs) | No. Mod API only. |
| #9 Ballionaire | [Ballionaire/mods](https://github.com/Ballionaire/mods) | Mod examples and docs; exports the game's Lua objects (README in part) | 11★ / 2025-03-12 / MIT (obs) | No. Mod docs only. |
| #9 D&D Gamblers | [DnDGMod/DnDGMod](https://github.com/DnDGMod/DnDGMod) | Mod loader, **deprecated and archived** per README | unverified | No. |
| #9 Backpack Hero | [yacine20005/Backpack-Hero](https://github.com/yacine20005/Backpack-Hero) | Java re-implementation as an OOP course project; no AI (README in part) | unverified | No. Not an env. |

## Verdicts

**#6 Twilight Struggle / card-driven wargames: PARTIALLY CLOSED.** Twilight Struggle now has at least three engines: DeepStruggle (8★, pushed today, MIT, C++ engine with an RL self-play stack and a player-plug interface), struggler (3★, MIT, Python engine with an LLM bot), and glowsplint's port (12★, intent only). None of them is a standard gymnasium or PettingZoo env as far as the readable material shows (inf). COIN has a *Fire in the Lake* bot app (sellmerfud/fitl, 17★, MIT) and a *Paths of Glory* solo bot. Neither is a headless env. Labyrinth is still OPEN: no AI or env found (the Stanza project is a GUI WIP). 1989 was not searched. Imperial Struggle has an unofficial AI-enabled Windows game of unverified source. The gap of "no gym, no LLM harness" for Twilight Struggle no longer holds.

**#7 Terraforming Mars (full pool): PARTIALLY CLOSED.** The prior claim that nobody wraps the TS engine is contradicted by rusliksu/tm-ai, an LLM player that drives a fork of the TS server (0★, Apache-2.0, pushed 2026-11-28). It is LLM-only and not an RL env. Two Python/Rust engines also exist (mcouquetes, niels32167 with "~260 cards"). None is confirmed to cover the full card pool, and no gym API was seen. Ares Expedition: no repo found, only a review page, so it is still OPEN.

**#8 MTG and other TCGs: PARTIALLY CLOSED.** MTG has moved from "drafting only" to several full-game attempts. zachmay/mtg-bench runs an 8-agent cube-draft, deck-build and Bo3 round-robin benchmark through Forge, which is the closest existing thing to the requested full-game LLM benchmark. spike-eval and claude-mtg put LLMs in Forge seats. arcana (Rust, 20,590 cards implemented, per README) is a candidate substrate, but no RL or LLM API was seen in the read text. managym (C++ MTG RL engine) is archived. For the other games: Flesh and Blood has FAB_Sim (RL-research engine) and fyendal.net (practice bots). Netrunner has the Jinteki engine plus an MCP server (lelongg). Lorcana has an engine (prior). Star Wars Unlimited and One Piece have no env verified (SWUOnline was not read). Still OPEN: a standard MTG gym API, and any SWU or One Piece benchmark.

**#9 Small Balatro-likes: PARTIALLY CLOSED, mostly still OPEN.** Two single-game agents exist. Inscryption has a PPO agent (README: 95.7% win on 33 encounters for Kaycee's Mod). Luck be a Landlord has a rules env plus predictor in andy35p's repo, but the project was stopped on 2026-11-11 and its rules coverage is incomplete. Monster Train, Cobalt Core, Ballionaire and D&D Gamblers have mod frameworks only (D&D Gamblers archived). Peglin, Wildfrost, Slice & Dice, Dicey Dungeons, Backpack Hero: no AI or env found in the searches run (Backpack Hero is an OOP course project).

## Queries run

GitHub repo search (`gh api search/repositories`), with rate-limit waits:
- "twilight struggle": hits (jjt/TwiStrug 66★, mindreader counter 12★, glowsplint 12★, DeepStruggle 8★, struggler 3★, xelrach/TSEspionage 6★). Relevant: DeepStruggle, struggler.
- "twilight struggle ai": relevant (struggler).
- "twilight struggle reinforcement learning": hits in elided output; relevant DeepStruggle surfaced via "twilight struggle" query.
- "twilight struggle bot": relevant (CameronEzraJones/twilight-struggle-jev-bot; README 107 chars, Jev-based move picker).
- "terraforming mars gym": empty.
- "terraforming mars environment python agent": empty.
- "terraforming mars bot": relevant (jankeromnes 13★, mcouquetes 1★, miou irrelevant).
- "magic the gathering gymnasium environment": empty.
- "magic the gathering forge python reinforcement learning": empty.
- "mtg" short-term set (managym, open-gathering, anchapin/manamind, claude-mtg, mattshoe, commander-ai-lab, Card-Forge/forge, sellmerfud/fitl): relevant.
- "forge mtg llm": in elided output.
- "xmage gym": empty.
- "lorcana reinforcement learning": empty.
- "star wars unlimited simulator python": empty.
- "one piece card game reinforcement learning": empty. Short-term "one piece" hit: Harsh-Patel73 (0★).
- "flesh and blood reinforcement learning": empty. Earlier "fyendal" and FAB_Sim hits came from README reads, not from the search string.
- "netrunner reinforcement learning": empty.
- "labyrinth war on terror AI": empty.
- "paths of glory AI bot": irrelevant only (translate repo).
- "coin wargame reinforcement learning": empty.
- "monster train simulator": empty.
- "peglin AI bot": empty.
- "backpack hero AI": empty.
- "wildfrost AI bot": empty.
- "cobalt core AI": irrelevant only.
- "cobalt core mod": relevant mod frameworks (Nickel, Shockah, Nibbs).
- "slice and dice AI": irrelevant only.
- "ballionaire AI bot": empty.
- "dicey dungeons reinforcement learning": empty.
- "balatro-like roguelite reinforcement learning": rate-limited on the first try; not successfully rerun.

Web search (Anthropic-backed; Parallel MCP was rate-limited):
- "Lorcana OR Star Wars Unlimited OR One Piece Card Game OR Flesh and Blood LLM agent benchmark reinforcement learning environment 2026": PTCG-Bench (EMNLP 2026 Findings), TCG-Bench (ACL 2026 Findings, card-game reasoning), Orak (arXiv 2506.03610). No Lorcana, SWU, One Piece or FaB LLM bench found.
- "Terraforming Mars LLM benchmark OR Ares Expedition simulator AI bot 2026": MarsMind (unverified), tm-ai, Python engines, MarsWorld (arXiv 2611.29856, world-model proposal, not a game env), an Ares review page.

Local reads:
- Prior rlGame landscape: landscape.md, card-roguelike.md, board-abstract.md, llm-benchmarks-and-hubs.md (all read).
- READMEs via `gh api repos/<r>/readme` for about 40 repos (DeepStruggle, struggler, twilight-struggle-py, mcouquetes, tm-ai, tfm-with-bots, jankeromnes, arcana, manabot, MageZero, spike-eval, mtg-bench, FAB_Sim, lelongg, mtgred, nicanadian, Inscryption, LBAL, Trainworks, Nickel, Ballionaire, DnDG, fitl, fire-in-the-lake, Paths of Glory, imperial-struggle-releases, Labyrinth, lwotai, Gursch). Repos whose output was elided (ngroover/lorcana, tcg-engines, corycunanan/optcg-sim, LordHoboDojo, SWUOnline, fyendal, Netrunner others) are **not read**.

## Not run
- 1989 (any search, repo or arXiv).
- Individual searches for Andean Abyss, Cuba Libre, Falling Sky, A Distant Plain; Labyrinth stars; "Labyrinth gym" or "COIN gym".
- Ares Expedition repo search (only a web search).
- gh stars for arcana, tm-ai, mtg-bench, spike-eval, FAB_Sim, lelongg, niels32167, Inscryption, LBAL, andy35p, Paths of Glory repos, oga8867/imperial-struggle, rally-the-troops (stars/license not fetched).
- README reads for tcg-engines, ngroover/lorcana, corycunanan/optcg-sim, LordHoboDojo, SWUOnline (output elided).
- Individual repo searches for Peglin, Wildfrost, Slice & Dice, Dicey Dungeons, Backpack Hero (only combined queries, plus "backpack hero AI" which was run), Monster Train 2 AI, Cobalt Core AI beyond mods.
- Balatro-like roguelite search after the rate limit.
- Hugging Face, Reddit (r/boardgames, r/reinforcementlearning, game subreddits), Hacker News, PyPI, BGG, arXiv 2025–2026 queries for any gap game (none run this session).
- Netrunner and Star Wars Unlimited / One Piece gh searches (only the short-term set above).
- Check of mtg-llm-benchmark (wingedsheep), LearnForge, ai.kvasir, and the 2605.06066 MTG causal-RL paper (prior-only).
- Engine-coverage check for tfm-with-bots and arcana against the full card pool.
