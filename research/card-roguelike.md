# Landscape: card games, deckbuilders, roguelikes (2026-11-30, pass 2)

Labels:
- **obs**: read from a source this session. Stars, last-push date, license and archived status come from the GitHub REST API, fetched 2026-11-30.
- **known**: from prior knowledge, not re-checked.
- **inf**: my inference.

## Catalog
|Game|Env / project|Type|Players & info|Obs / action|Speed / impl|Maturity (obs unless noted)|License|Notes|
|---|---|---|---|---|---|---|---|---|
|Balatro|[jackdaw-balatro](https://github.com/TylerFlar/jackdaw-balatro)|RL gym + sim clone|1P, hidden draw, stochastic, seeded|Entity obs; factored action space or Discrete(500) with masks|Rust + PyO3; ~180k steps/s per env, >1M/s vectorized on 8 threads|23★, 21 forks, v0.2.0, started Mar 2026|MIT|Claims bit-exact fidelity to 1.0.1o: all jokers, consumables, tags, vouchers, bosses, decks, challenges, RNG. Lockstep-checked against the live game. Hosted Arena benchmark with secret seeds|
|Balatro|[coder/balatrobot](https://github.com/coder/balatrobot)|bot API / mod hook|1P|JSON API on the real game|Real game speed|81★, pushed 2026-11-11|MIT|Needs the paid game plus Steamodded/Lovely|
|Balatro|[coder/balatrollm](https://github.com/coder/balatrollm) + [balatrobench](https://github.com/coder/balatrobench), [balatrobench.com](https://balatrobench.com/about.html)|LLM text bench|1P|Text/tools|Real game|balatrollm 115★, pushed 2026-08-09|MIT|Public leaderboard for LLMs|
|Balatro|[Michael-Andrzejewski/balatro-bench](https://github.com/Michael-Andrzejewski/balatro-bench)|LLM bench|1P|JSON-RPC on the real game|Real game|~3 mo old|unverified|Fixed seeds; compares Claude, GPT, a human and a rule bot|
|Balatro|[cassiusfive/balatro-gym](https://github.com/cassiusfive/balatro-gym)|RL gym (sim)|1P|Gymnasium|Python|42★, pushed 2025-07-26|MIT|Partial fidelity (inf)|
|Balatro|[evanofslack/balatro-rs](https://github.com/evanofslack/balatro-rs) ([DeepWiki](https://deepwiki.com/evanofslack/balatro-rs/10-reinforcement-learning-environment))|sim + RL env|1P|structured|Rust|15★, pushed 2026-10-21|none declared|Subset of the jokers (known)|
|Balatro|[balatroagent](https://github.com/jahankazimi078/balatroagent), [balatro-rl](https://github.com/taggarttufte/balatro-rl), [csc4631](https://github.com/Schreibert/csc4631_final_project)|hobby sims + agents|1P|structured|Rust / custom|small|—|balatro-rl reports its win-rate plateau is limited by exploration, not network size|
|Slay the Spire|[CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod)|mod hook|1P, stochastic|JSON over stdin|Real game|157★, last push 2023-01-20|MIT|Needs the paid game|
|StS|[sts_lightspeed](https://github.com/gamerpuppy/sts_lightspeed)|sim clone|1P|structured|C++, fast|111★, last push 2024-08-10|MIT|Mainly Ironclad; used by [Slay_RL](https://github.com/DavidSnoble/Slay_RL) and [sts-rl-agent](https://slaythespire.dev/projects/sts-rl-agent-jialeiv/)|
|StS|[spirecomm](https://github.com/ForgottenArbiter/spirecomm)|Python client|1P|—|Real game|105★, last push 2019|MIT|Dormant|
|StS|[SpireBench, arXiv 2610.12596](https://arxiv.org/abs/2610.12596)|LLM bench|1P|text|—|Oct 2026|CC BY-NC-SA (paper)|Long-horizon agentic benchmark|
|StS2|[Communication_Mod_STS2](https://github.com/Manuelbbl/Communication_Mod_STS2), STS2MCP (via [STS2FableBot](https://github.com/cicero225/STS2FableBot))|mod hook|1P|JSON / REST|Real game|2026|unverified|Paid game|
|StS2|[spire-mentor](https://slaythespire.dev/projects/spire-mentor/), [AlphaDefect](https://github.com/hmty-CHEN/AlphaDefect-Public), [sts2-rl-agent](https://github.com/vvsuby/sts2-rl-agent), AgenticSTS ([registry](https://slaythespire.dev/projects))|sim + RL/LLM agents|1P|—|Rust headless simulator (spire-mentor)|2026|unverified|AlphaDefect uses PPO at Ascension 10 with all 6 characters|
|Into the Breach|[ITB-ModLoader](https://github.com/itb-community/ITB-ModLoader) (Lua hooks, v2.9.4), [IntoTheBreachLua](https://github.com/AUTOMATIC1111/IntoTheBreachLua)|mod hook (not an env)|1P, deterministic, perfect information|Lua hooks|Real game|Active modding scene|GPL|No bot or gym on top of it|
|Into the Breach|[seanstephenson/breach](https://github.com/seanstephenson/breach), [CyberShadow solver](https://gist.github.com/CyberShadow/156f1582b2fc8108e74b5e12965fccc0), [pzk3 clone](https://github.com/pzk3/Into-The-Breach-game-implementation)|solver / toy|1P|—|—|old / toy|—|Single-turn solvers only|
|Monster Train 1/2|[Trainworks-Reloaded](https://github.com/Monster-Train-2-Modding-Group/Trainworks-Reloaded) (4★), [Conductor](https://github.com/Monster-Train-2-Modding-Group/Conductor), [MonsterTrainConsole](https://github.com/nedsociety/MonsterTrainConsole), [mt-leaderboard](https://github.com/matthieuvion/mt-leaderboard)|content-mod frameworks|1P|—|Real game (C#/Harmony)|active modding|MIT|No control API, bot or simulator|
|Luck be a Landlord|[LBAL-Modding-Docs](https://github.com/TrampolineTales/LBAL-Modding-Docs) (31★), [Luckloader](https://github.com/FeldrinH/Luckloader)|mod docs / loader|1P|—|Godot|—|—|No env|
|Marvel Snap|[prfalken/Marvel-snap-simulator](https://github.com/prfalken/Marvel-snap-simulator) (5★, MIT), [marvel-snap-bot](https://github.com/AdriaGual/marvel-snap-bot) (computer vision + ADB), [Chaos Dynamics case study](https://chaosdynamics.ai/case-study-ai-playtesting-for-ccg-games.html)|toy clone / screen bot / proprietary|2P, simultaneous, imperfect|—|Python|small|MIT|No serious env|
|Lorcana|[TheCardGoat/tcg-engines](https://github.com/TheCardGoat/tcg-engines) (TS Lorcana engine, simulator, replay tools, "agent tooling"; ~8★, Jan 2026 per [skill-gallery](https://www.skill-gallery.jp/en/skills/TheCardGoat/lorcana-test-generation)), [ngroover/lorcana](https://github.com/ngroover/lorcana) (4★, "AI and simulator")|engine clone|2P, imperfect|structured|TypeScript / Python|early|MIT|Engine exists; no RL/LLM benchmark|
|Pokémon TCG|[PTCG-Bench, arXiv 2605.29653](https://arxiv.org/abs/2605.29653) (EMNLP Findings 2026)|LLM bench|2P, imperfect|text|—|2026|paper CC BY-NC-SA|—|
|Hearthstone|[Fireplace](https://github.com/jleclanche/fireplace)|sim clone|2P, imperfect|structured|Python|750★, pushed 2025-12-19|AGPL-3.0|Old card sets (known)|
|Hearthstone|SabberStone (HearthSim/SabberStone)|sim clone|2P|—|C#|repo returned 404 (obs); moved or deleted, location unverified|—|Hearthstone AI Competition is dormant (known)|
|LOCM|[Strategy-Card-Game-AI-Competition](https://github.com/acatai/Strategy-Card-Game-AI-Competition), [IEEE paper](https://ieeexplore.ieee.org/document/9961110)|research CCG|2P, imperfect|structured|Java|28★, last push 2023-07|MIT|Dormant|
|MTG|[Forge](https://github.com/Card-Forge/forge)|rules engine|2–N, imperfect|Java API|Java|2941★, pushed 2026-11-30|GPL-3.0|Its AI is rule-based, not trained|
|MTG|[XMage](https://github.com/magefree/mage)|rules engine / server|2–N|Java|Java|2424★, pushed 2026-11-29|MIT|More permissive than Forge|
|MTG|[MageZero](https://github.com/WillWroble/MageZero), [LearnForge](https://github.com/thesilencelies/LearnForge), [ai.kvasir](https://github.com/cahyaong/ai.kvasir), [commander-ai-lab](https://github.com/KoalaTrapLord/commander-ai-lab), [mtg-llm-benchmark](https://github.com/wingedsheep/mtg-llm-benchmark), [arXiv 2605.06066](https://arxiv.org/html/2605.06066)|RL / LLM projects|2P|—|—|small|mixed|No standard gym (inf)|
|Yu-Gi-Oh|[ygo-agent](https://github.com/sbl1996/ygo-agent)|RL on ygopro|2P, imperfect|structured|C++ / JAX|179★, last push 2024-08|NOASSERTION|Stale|
|Pokémon battles|[poke-env](https://github.com/hsahovic/poke-env), [PokeChamp](https://github.com/sethkarten/PokeChamp), [metamon](https://github.com/UT-Austin-RPL/metamon), [PokéAgent](https://pokeagent.github.io/) ([arXiv 2603.15563](https://arxiv.org/html/2603.15563))|RL + LLM on the Showdown server|2P, imperfect, stochastic|structured / text|Node + Python|545★ / 191★ / 151★, all pushed in 2026|MIT / NOASSERTION / MIT|NeurIPS 2025 competition; best in class|
|Card suite|[RLCard](https://github.com/datamllab/rlcard)|RL gym|1–4P|structured|Python|3589★, last push 2024-06-26|MIT|Covers Dou Dizhu, UNO, Gin Rummy, Mahjong, Hold'em, Blackjack; unmaintained|
|Card suite|[OpenSpiel](https://github.com/google-deepmind/open_spiel)|RL framework|N|structured|C++ / Python|5629★, pushed 2026-11-14|Apache-2.0|Includes bridge, hearts, poker, hanabi, gin rummy|
|Poker|[PokerKit](https://github.com/uoftcprg/pokerkit), Slumbot API (known)|engine|2–N|structured|Python|530★, pushed 2026-11-29|MIT|—|
|Hanabi|[Hanabi Learning Environment](https://github.com/google-deepmind/hanabi-learning-environment)|RL gym|2–5, cooperative|structured|C++|671★, **archived**, last push 2023|Apache-2.0|Also available in OpenSpiel|
|Mahjong|[Mjx](https://github.com/mjx-project/mjx), [Mortal](https://github.com/Equim-chan/Mortal), Suphx (closed)|RL|4P, imperfect|structured|C++ / Rust|210★ (2024-04) / 1629★ (2025-09)|MIT / AGPL-3.0|—|
|Dou Dizhu / Big Two|[DouZero](https://github.com/kwai/DouZero), [Big 2 self-play, arXiv 2605.28863](https://arxiv.org/html/2605.28863v2)|RL|3–4P|structured|Python|4704★, last push 2024-06|Apache-2.0|Well covered|
|NetHack|[NLE (NetHack-LE)](https://github.com/NetHack-LE/nle) (144★, pushed 2026-11-18; the [facebookresearch fork](https://github.com/facebookresearch/nle) is archived, 984★), [MiniHack](https://github.com/facebookresearch/minihack) (518★, archived)|RL gym|1P|tty / structured|C|Active under NetHack-LE|NetHack GPL-like / Apache-2.0|Canonical|
|Crafter / Craftax|[Craftax](https://github.com/MichaelTMatthews/Craftax) (482★, 2026-10), [crafter](https://github.com/danijar/crafter) (608★, 2024-01)|RL gym|1P|pixels / symbolic|JAX|active|MIT|—|
|DCSS|[dcss-ai-wrapper](https://github.com/dtdannen/dcss-ai-wrapper)|wrapper|1P|tty / structured|Real game, open source|47★, pushed 2026-08-17|MIT|—|
|Rogue|[rogueinabox](https://github.com/rogueinabox/rogueinabox)|wrapper|1P|tty|—|31★, last push 2018|GPL-3.0|Abandoned|
|Spelunky 2|[spelunky2rl (PyPI)](https://pypi.org/project/spelunky2rl/)|RL gym on the real game|1P|—|Real game|v0.1.4, ~1 mo old|unverified|Paid game|
|Multi-game|[Orak, arXiv 2506.03610](https://arxiv.org/html/2506.03610v2)|LLM bench|—|text|—|2025|—|Game list not checked|
|Diablo / Isaac|[DevilutionX-AI](https://github.com/rouming/DevilutionX-AI) (28★), [isaac-rl-agent](https://github.com/Monster7704/isaac-rl-agent)|RL / toy|1P|—|—|small|—|—|

## Notable details
- **Balatro is well covered (obs).** Jackdaw is a fast, bit-exact, headless simulator with an Arena benchmark. BalatroBot (81★, active) and BalatroLLM/BalatroBench cover the real game and LLMs. Jackdaw has one maintainer and sits in a legal grey area because it ports the game's Lua code (inf).
- **Slay the Spire 1 and 2 are crowded (obs):** fast simulators, mod APIs, a registry site, PPO agents at Ascension 10, and a new SpireBench paper (Oct 2026).
- **Pokémon** is covered on both sides: Showdown/PokéAgent for battles and PTCG-Bench (2026) for the trading card game (obs).
- **Canonical card envs are aging (obs).** RLCard's last push was 2024-06. Hanabi LE, MiniHack and the facebookresearch NLE fork are archived (NLE lives on at NetHack-LE). DouZero and Mjx have been dormant since 2024. SabberStone's GitHub repo returns 404.
- **MTG** has two active engines (Forge under GPL, XMage under MIT) but no maintained RL/LLM gym (obs/inf).

## Gaps (ranked, after stress-testing)
1. **Into the Breach.** Perfect information, deterministic, telegraphed enemy moves, plus a long campaign layer. Ideal for planning and LLM reasoning.
   - Exists: Lua mod loader with hooks, single-turn solvers, a toy clone. No gym, bot or benchmark found.
   - Searches with no env result: "Into the Breach simulator AI bot github"; "Into the Breach gymnasium OR pettingzoo OR reinforcement learning agent" (returned only generic PettingZoo); "ITB-ModLoader bot autoplay".
   - IP: the mechanics are clonable; Subset Games' content is not (inf).
2. **Monster Train 1/2.** Multi-floor positional deckbuilder with clan combinations and a daily-challenge leaderboard.
   - Exists: content-mod frameworks only (Trainworks-Reloaded, Conductor), a console mod, a leaderboard scraper.
   - Empty searches: "Monster Train … reinforcement learning environment github"; "Monster Train modding API bot automate run"; "Monster Train 2 AI agent".
3. **A standard MTG gym or benchmark.** Very deep game with hidden information, the stack and huge branching. Engines are active, but RL/LLM wrappers are scattered and tiny. XMage's MIT license makes a wrapper legally easier than one on Forge (GPL).
4. **Marvel Snap.** Simultaneous turns with imperfect information, only 6 turns per game, and a "snap" betting layer. Only a 5★ Python clone and screen-reading bots exist. Card IP belongs to Disney/Marvel; a mechanics clone is feasible (inf).
5. **Small Balatro-like roguelites (Luck be a Landlord, Peglin, Backpack Hero, Inscryption, Wildfrost, Cobalt Core, Slice & Dice, Dicey Dungeons, Shogun Showdown).**
   - Empty searches: a combined LBAL/Peglin/Backpack Hero/Inscryption bot query (returned only LBAL modding docs and loaders); a combined Wildfrost/Cobalt Core/Slice & Dice/Dicey Dungeons/Shogun Showdown/Griftlands query (no relevant hits).
   - Not searched individually: Ballionaire, Dungeons & Degenerate Gamblers, Card Crawl, Hand of Fate, Darkest Dungeon, Hades, Noita, Risk of Rain. A combined Spelunky/Noita/RoR/Hades/Darkest Dungeon query surfaced only spelunky2rl.

Demoted:
- **Lorcana** has an open TypeScript engine with a simulator and agent tooling (tcg-engines), so it is only partly a gap: there is still no benchmark.
- **Balatro** is not a gap. Remaining whitespace is only multi-agent play or generalizing to mod content (inf).

## Sources
API-verified repos (GitHub API, 2026-11-30): datamllab/rlcard, google-deepmind/open_spiel, uoftcprg/pokerkit, google-deepmind/hanabi-learning-environment, jleclanche/fireplace, acatai/Strategy-Card-Game-AI-Competition, sbl1996/ygo-agent, mjx-project/mjx, Equim-chan/Mortal, kwai/DouZero, NetHack-LE/nle, facebookresearch/nle, facebookresearch/minihack, MichaelTMatthews/Craftax, danijar/crafter, dtdannen/dcss-ai-wrapper, gamerpuppy/sts_lightspeed, ForgottenArbiter/CommunicationMod, ForgottenArbiter/spirecomm, coder/balatrobot, coder/balatrollm, cassiusfive/balatro-gym, evanofslack/balatro-rs, hsahovic/poke-env, sethkarten/PokeChamp, UT-Austin-RPL/metamon, magefree/mage, Card-Forge/forge, rogueinabox/rogueinabox. HearthSim/SabberStone returned 404.

Other sources: https://github.com/TylerFlar/jackdaw-balatro · https://deepwiki.com/evanofslack/balatro-rs/10-reinforcement-learning-environment · https://balatrobench.com/about.html · https://github.com/Michael-Andrzejewski/balatro-bench · https://slaythespire.dev/projects · https://arxiv.org/abs/2610.12596 · https://github.com/Manuelbbl/Communication_Mod_STS2 · https://github.com/hmty-CHEN/AlphaDefect-Public · https://github.com/itb-community/ITB-ModLoader · https://github.com/seanstephenson/breach · https://github.com/Monster-Train-2-Modding-Group/Trainworks-Reloaded · https://github.com/TrampolineTales/LBAL-Modding-Docs · https://github.com/prfalken/Marvel-snap-simulator · https://github.com/TheCardGoat/tcg-engines · https://github.com/ngroover/lorcana · https://arxiv.org/abs/2605.29653 · https://github.com/WillWroble/MageZero · https://arxiv.org/html/2605.06066 · https://chaosdynamics.ai/case-study-ai-playtesting-for-ccg-games.html · https://pokeagent.github.io/ · https://arxiv.org/html/2603.15563 · https://arxiv.org/html/2605.28863v2 · https://pypi.org/project/spelunky2rl/ · https://arxiv.org/html/2506.03610v2

## Not known
- Where SabberStone moved.
- tcg-engines' exact star count and how complete its Lorcana card coverage is.
- The rest of the long-tail roguelites in item 3 of the request; they were only covered by combined queries, not one search each.
- Whether Reddit or Hugging Face hold private or unlisted projects for the gap games. Reddit and Hugging Face were not searched.
