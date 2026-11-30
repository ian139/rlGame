# Landscape: LLM-agent game benchmarks, arenas, RL-for-LLM env hubs, classic RL platforms (pass 2, verified)

**Method.** Pass 2 queried the GitHub REST API with `gh api repos/<r>` for stars, last push and SPDX license, and listed environment directories (`gh api repos/<r>/contents/<envdir>`) to get exact game lists. Data is as of 2026-11-30. These values are labeled **[obs-gh]**. Facts read from arXiv, blogs or web-search snippets are labeled **[obs]**. **[prior]** means background knowledge not re-verified this session, and **[inferred]** means the researcher's own reasoning. "Last push" is GitHub `pushed_at`, which includes any branch.

## Catalog

### A. LLM game benchmarks / arenas
|Game(s)|Env / project|Type|Players & info|Obs / action|Speed / impl|Maturity|License|Notes|
|---|---|---|---|---|---|---|---|---|
|~105 text games. Verified dir list includes Chess, Checkers, Othello, Stratego, Santorini, Tak, Breakthrough, LinesOfAction, Alquerque, Hanabi, Codenames, Coup, SecretMafia, TwoRoomsAndABoom, Diplomacy, **SettlersOfCatan**, Bohnanza, HighSociety, Poker, KuhnPoker, LeducHoldem, LiarsDice, Blackjack, Briscola, GermanWhist, Golf, Klondike, SpiteAndMalice, Battleship, Bomberman, Snake, Sokoban, Sudoku, Wordle, 2048, Minesweeper, RushHour, Mastermind, negotiation/auction/iterated-matrix games|[TextArena](https://github.com/TextArena/TextArena)|LLM text bench + gym|1P/2P/N; perfect & imperfect|text|Python|441★, push 2026-10-05 [obs-gh]|MIT [obs-gh]|Simplified text rules; the de facto game substrate for RL-for-LLM work|
|Kuhn Poker, TicTacToe, Simple Negotiation [prior: from paper]|[SPIRAL](https://github.com/spiral-rl/spiral)|RL-for-LLM self-play|2P zero-sum|text|Python on TextArena|211★, 2026-03-27 [obs-gh]|MIT [obs-gh]|Self-play on games → transfer to math|
|BabyAI-text, Crafter, TextWorld, Baba Is AI, MiniHack, NetHack (NLE)|[BALROG](https://github.com/balrog-ai/BALROG)|LLM/VLM bench|1P|text ± image|Python wrappers|279★, 2026-04-09 [obs-gh]|MIT [obs-gh]|NetHack largely unsolved [prior]|
|2048, Sokoban, Candy Crush, Tetris, Doom, Pokémon Red, Super Mario Bros, Ace Attorney, 1942, TicTacToe, Texas Hold'em|[lmgame-Bench / GamingAgent](https://github.com/lmgame-org/GamingAgent)|LLM/VLM bench + harness|1P (2 PettingZoo 2P)|pixels/text|Python; retro emulators need ROMs|1016★, 2025-11-16 [obs-gh]|MIT [obs-gh]|ICLR 2026 [obs]|
|Air Land & Sea, Arctic Scavengers, Are You the Traitor, Codenames, Hive, Pit, Santorini, Sea Battle, TicTacToe, Two Rooms and a Boom|[GameBench](https://github.com/Joshuaclymer/GameBench)|LLM bench|2P/N, mostly hidden info|text|Python|21★, 2024-06-27 (stale) [obs-gh]|MIT [obs-gh]|Board/card-game focus|
|TicTacToe, Connect 4, Chess, Hanabi, Diplomacy, PDDL planning|[SPIN-Bench](https://github.com/spinbench/spinbench)|LLM bench|2P/coop/7P|JSON text|Python + Stockfish/solvers|30★, 2026-05-30 [obs-gh]|MIT [obs-gh]||
|Game Boy (Pokémon Red/Crystal, Kirby, Zelda…) and DOS (Doom II, Civilization I, Warcraft II, Quake…), browser games [obs README: `--game` civ, warcraft2, doom2, quake, kirby, pokemon_red]|[VideoGameBench](https://github.com/alexzhang13/videogamebench)|VLM bench (real-time)|1P|pixels only|PyBoy/JS-DOS emulators|378★, 2025-05-30 [obs-gh]|NOASSERTION [obs-gh]|GB ROMs user-supplied [obs]|
|Baba Is You, Darkest Dungeon, Her Story, Minecraft, Pokémon Red, PWAAT (Ace Attorney), Slay the Spire, StarCraft II (1P & multi), Stardew Valley, Street Fighter III (1P & multi), Super Mario, 2048|[Orak](https://github.com/krafton-ai/Orak)|LLM bench via MCP + SFT data|1P/2P|text/pixels|real games, several paid|175★, 2025-06-17 [obs-gh]|MIT [obs-gh]|Real commercial games|
|Rock-Paper-Scissors, 2-armed bandit, Tower of Hanoi, Messenger, Crafter, MineDojo creative|[SmartPlay](https://github.com/microsoft/SmartPlay)|LLM bench|1P|text|Python|145★, 2024-04-11 (stale) [obs-gh]|CC-BY-4.0 [obs-gh]||
|TicTacToe, Connect-4, Breakthrough, Nim, Blind Auction, Kuhn Poker, Liar's Dice, Negotiation, Pig, Iterated PD|[GTBench](https://github.com/jinhaoduan/GTBench)|LLM game-theory bench|2P|text|OpenSpiel|74★, 2024-09-06 [obs-gh]|MIT [obs-gh]|NeurIPS 2024|
|LLM-generated novel 2P games|[gg-bench](https://github.com/vivek3141/gg-bench)|LLM bench|2P|text|Python (generated gyms)|25★, 2025-07-30 [obs-gh]|MIT [obs-gh]|Contamination-resistant|
|51 puzzle/arcade games, incl. Sokoban, Tetris, 2048, Snake, Minesweeper, Spider Solitaire, Sudoku, Wordle, Plants-vs-Zombies (PVZ), Construction Company, Trust Revolution, MiniGrid, Tower of Hanoi, Circle the Cat, Jigsaw|[KORGym](https://github.com/multimodal-art-projection/KORGym)|LLM bench + RL|1P mostly|text/multimodal|Python HTTP servers|62★, 2025-05-21 [obs-gh]|none listed [obs-gh]||
|Chess, Go, Reversi, Nine Men's Morris, Ultimate TTT, Word Art, Bargaining, HUNL poker, Werewolf (+ others on leaderboard)|[Kaggle Game Arena](https://www.kaggle.com/game-arena) / [paper](https://arxiv.org/html/2609.31473)|hosted LLM arena|2P/N|text|hosted|leaderboard updated 2026-11-24 [obs]|harness unverified|Chess Aug 2025; poker+Werewolf Feb 2026; unified leaderboard Apr 2026 [obs]|
|StarCraft II, Civilization (CivRealm), Street Fighter III, Diplomacy, Stratego, Werewolf [prior list]|[DSGBench](https://arxiv.org/html/2503.06047v2)|LLM bench|mixed|text|wrappers|ICASSP 2026 [obs]|unverified||
|OpenSpiel board games|[Board Game Arena](https://arxiv.org/html/2508.03368v1)|LLM framework|2P/N|text|OpenSpiel|2025 [obs]|unverified||
|Wargame|[WGSR-Bench](https://arxiv.org/html/2506.10264)|LLM bench|2P|text|unverified|2025 [obs]|unverified||
|GVGAI VGDL games|[GVGAI-LLM](https://arxiv.org/pdf/2508.08501)|LLM bench|1P|ASCII text|Java GVGAI|2025 [obs]|unverified|Infinite procedural games|
|Ten-game suite (board, imperfect-info, social)|["Schedule, Rank, Profile"](https://searcharxiv.org/abs/2611.28368)|LLM continuous eval|mixed|text|unverified|Nov 2026 [obs snippet]|unverified||
|Pokémon VGC battles|[VGC-Bench](https://arxiv.org/pdf/2506.10326)|RL/LLM bench|2P imperfect|structured|Showdown sim|2025 [obs]|unverified|Pokémon battles are covered several times (PokeAgent, PokéChamp) [prior]|
|StarCraft II|[SC2Arena](https://arxiv.org/pdf/2508.10428); [RTSGameBench](https://arxiv.org/pdf/2606.18950)|LLM/VLM bench|2P RTS|text/pixels|SC2 (free)|2025–26 [obs]|unverified||
|Tower defense, auto-battler, turn-based combat|[AdvGameBench (arXiv 2506.12012)](https://arxiv.org/html/2506.12012)|LLM bench|1P|text|custom|2025 [obs snippet]|unverified|Generic clones, not named games|
|League of Legends|[LOLPlay arXiv 2611.03685](https://arxiv.org/pdf/2611.03685)|VLM real-time bench|N|pixels|real game|2026 [obs snippet]|unverified||
|Multiplayer shooters|[ROAR arXiv 2610.24282](https://arxiv.org/pdf/2610.24282)|LMM real-time bench|N|pixels|unverified|2026 [obs snippet]|unverified||

### B. Strategy, 4X, deckbuilder, card-game LLM benches (the user's focus)
|Game|Env / project|Type|Players & info|Obs / action|Speed / impl|Maturity|License|Notes|
|---|---|---|---|---|---|---|---|---|
|Civilization V|[CivBench (Civ V)](https://arxiv.org/html/2604.07733); [Vox Deorum](https://arxiv.org/abs/2512.18564)|LLM bench / mod hook|N, fog|LLM sets strategy, game AI does tactics|real game + Vox Populi mod|2025–26 [obs]|unverified|Paid copy, Windows|
|Civilization VI|[CivBench (Civ VI)](https://arxiv.org/abs/2609.02459), [HF dataset](https://huggingface.co/datasets/civbench/civbench-v1)|LLM MCP bench|N, fog|76 MCP tools; 300+ turns; thousands of tool calls [obs]|real game|Sep 2026 [obs]|"open-source" [obs]; repo not located|Paid copy|
|Freeciv|[CivRealm](https://arxiv.org/html/2401.10568v1); [CivWorldBench](https://arxiv.org/html/2610.16450) (475 worlds, 1,900 decision points [obs]); [SAGA](https://arxiv.org/html/2606.29932); [Replay-grounded Freeciv rewards (2610.41264)](https://arxiv.org/pdf/2610.41264)|RL + LLM env/bench|N, fog|structured/text|Freeciv server (GPL); slow|CivRealm repo `bsc-dom/CivRealm` returned 404 (moved?) [obs-gh]|GPL|The only open-engine 4X line of work|
|The Battle of Polytopia|[polytopia-bench](https://github.com/chaber15/polytopia-bench)|LLM bench (real game)|3P FFA vs CPU, fog|MCP: get_actions/act/write_plan/end_turn|real Steam build 2.17.3 via BepInEx|0★, 2026-11-06 [obs-gh]|MIT [obs-gh]|30-turn games, 3 games per model [obs README]|
|Polytopia|[polytopia-agent-bridge](https://github.com/xsmfder/polytopia-agent-bridge)|bot API (mod)|—|JSON CLI/SDK|real game, C# mod|0★, 2026-10-27 [obs-gh]|MIT|Visible window, file queues [obs]|
|Polytopia|[superhuman-polytopia-bot](https://github.com/kevinz917/superhuman-polytopia-bot)|RL engine + bot|1v1 & 4P FFA, fog|tensor|**Rust engine, 120k+ samples/s**; JAX PPO|40★, 2026-11-12 [obs-gh]|Apache-2.0 [obs-gh]|Bardur only; checked against 27,785 real transitions; beats Crazy AI 48–0 [obs README]|
|Polytopia|[tribes-rl](https://github.com/pham-tuan-binh/tribes-rl)|RL env (PufferLib)|2–4P, fog|tensor|C11 engine, WASM build|18★, 2026-07-08 [obs-gh]|NOASSERTION|Might mode only, 11×11 maps, 200-turn cap [obs README]|
|Polytopia|[GAIGResearch/Tribes](https://github.com/GAIGResearch/Tribes)|research framework|2–4P|Java API|Java|111★, 2022-08-25 (stale) [obs-gh]|none listed|Academic clone|
|Polytopia|[Polyfish](https://github.com/HenBOMB/Polyfish)|engine + extractor|—|C++|C++|19★, 2026-11-30 [obs-gh]|NOASSERTION||
|Balatro|[coder/balatrobench](https://github.com/coder/balatrobench) + [balatrollm](https://github.com/coder/balatrollm) + BalatroBot mod|LLM bench via mod|1P stochastic|JSON→text|real game (Lua mod)|23★ / 115★; pushes 2026-05-19 / 2026-08-09 [obs-gh]|MIT [obs-gh]|Needs a paid copy|
|Balatro|[jackdaw-balatro](https://github.com/TylerFlar/jackdaw-balatro)|**headless sim + Gymnasium**|1P stochastic|entity-based observations, factored action space|**Rust, bit-exact to Balatro 1.0.1o; ~180k steps/s per env, >1M/s vectorized on 8 threads** [obs README]|23★, 2026-11-30 [obs-gh]|MIT [obs-gh]|Lockstep bridge to the live game; validated on 200 games [obs]. Not an LLM text bench itself [inferred]|
|Balatro|[balatro-bench (Andrzejewski)](https://github.com/Michael-Andrzejewski/balatro-bench); [balatro-headless](https://github.com/bapbapbapbap/balatro-headless)|LLM bench / headless runner|1P|JSON-RPC|real game|2026 [obs]|unverified||
|Slay the Spire 2|[spire-mentor](https://github.com/tfriedel/spire-mentor)|**Rust sim + MCTS/PPO AI**|1P|tensor|Rust port of all combat and run rules; ~60k combats/s/core [obs README]|26★, 2026-11-27 [obs-gh]|MIT [obs-gh]|Owners only: art extracted from your install; repo is a snapshot of a private repo [obs]|
|Slay the Spire 1 & 2|[SpireClimb (Epoch)](https://epoch.ai/benchmarks/spireclimb); [sts-bench](https://github.com/alavico/sts-bench) (4★, 2026-08-08 [obs-gh]); [SpireBench](https://arxiv.org/html/2610.12596v1); Orak StS|LLM benches|1P|computer-use / text|real game|2026 [obs]|MIT (sts-bench)|Saturating fast [obs Epoch report]|
|Hearthstone Battlegrounds|[AutoTavern / TavernGym + TavernBench](https://github.com/MCG-NJU/AutoTavern) ([arXiv 2610.33845](https://arxiv.org/pdf/2610.33845))|faithful sim + RL interface + 960-task LLM bench|8P, hidden info|structured / decision tasks|Python sim|push 2026-11-30 [obs-gh]; stars not fetched|unverified|Best LLM scores 63% vs a specialized RL agent at 91% [obs]. Forks already exist (taverngym-37.2)|
|Hearthstone|["LLMs as Hearthstone Agents" (ACM 2026)](https://dl.acm.org/doi/10.1145/3815598.3815599)|study|2P|text|unverified|2026 [obs snippet]|—|Hybrid LLM-RL agent wins 96% [obs]|
|Magic: The Gathering|[MTG causal-RL benchmark arXiv 2605.06066](https://www.researchgate.net/publication/404626669); [UrzaGPT 2508.08382](https://arxiv.org/pdf/2508.08382); [open-gathering](https://github.com/nymann/open-gathering) (0★, 2026-05-10 [obs-gh])|drafting benchmark / toy gym|2P|text|—|—|—|**Drafting only.** No full-game LLM bench found|
|Teamfight Tactics|[TFT_GOAT](https://github.com/ppx123-web/TFT_GOAT)|RL env (PettingZoo, 8P)|8P|tensor|neural combat surrogate + tick engine|0★, 2026-11-23 [obs-gh]|NOASSERTION|Surrogate, not faithful|
|Super Auto Pets|[sapai](https://github.com/manny405/sapai) (75★, 2023-04 [obs-gh]); [sapai-gym](https://github.com/alexdriedger/sapai-gym) (16★, 2022 [obs-gh]); [super-ml-pets](https://github.com/andreped/super-ml-pets) (42★, 2024-01 [obs-gh])|RL gym|N async|tensor|Python|stale|MIT|No LLM bench found|
|Auto-battler/MARL|[MARL-BattleGrounds (JAX)](https://arxiv.org/pdf/2610.14883)|MARL bench|N|tensor|JAX|Oct 2026 [obs snippet]|unverified||
|Catan|TextArena SettlersOfCatan [obs-gh]; [Agents of Change](https://arxiv.org/abs/2506.04651) (Catanatron)|LLM env / study|4P stochastic|text|Python|—|MIT (TextArena)||
|Diplomacy|[AI_Diplomacy](https://github.com/GoodStartLabs/AI_Diplomacy) (moved from EveryInc)|LLM arena|7P negotiation|text|Python `diplomacy` engine|716★, 2026-06-01 [obs-gh]|NOASSERTION|Also in TextArena, SPIN-Bench, Atropos, DSGBench|
|Factorio|[Factorio Learning Environment](https://github.com/JackHopkins/factorio-learning-environment)|LLM code-as-action bench|1P (+multi)|Python API|real headless server|1224★, 2026-09-18 [obs-gh]|NOASSERTION|Requires a Factorio license [prior]|
|Business/economy sims|[CoffeeBench](https://arxiv.org/abs/2606.16613) (6 LLM firms, 90 days); [E-Commerce Bench](https://arxiv.org/pdf/2608.30730); [Market-Bench](https://arxiv.org/pdf/2604.05523); [EconGym](https://arxiv.org/pdf/2506.12110); [EconEvals](https://arxiv.org/pdf/2503.18825); [FromPitch2Board (football management)](https://arxiv.org/pdf/2609.34710)|LLM benches|N|text|custom sims|2025–26 [obs snippets]|unverified|Bespoke sims, **not** popular games|
|Survival sandbox|[ASIWorld](https://arxiv.org/abs/2610.14807)|LLM-native world|N|text/tools|custom|Oct 2026 [obs]|unverified|Original game|
|Minecraft|[Mindcraft](https://github.com/mindcraft-bots/mindcraft) (6063★, 2026-10-27 [obs-gh], MIT); [Voyager](https://github.com/MineDojo/Voyager) (7350★, 2024-04-03 stale [obs-gh], MIT); MineDojo/MineRL/MCU [prior]|LLM agent / RL|1P/N|Mineflayer text API / pixels|real Java Minecraft|see stars|MIT|Needs a Minecraft account|
|Pokémon Red/Emerald|Claude/Gemini Plays Pokémon; PokeAgent Challenge [prior]|harness / competition|1P|pixels + RAM|emulator|[prior]|varies|ROM IP|

### C. RL-for-LLM environment hubs / frameworks (game coverage verified from repo dirs)
|Hub|Link|Maturity [obs-gh]|License|Game environments actually present|
|---|---|---|---|---|
|verifiers (Prime Intellect)|[repo](https://github.com/PrimeIntellect-ai/verifiers)|4817★, 2026-11-30|MIT|`environments/`: wordle, openenv_wordle, kuhn_poker (others are tasks, not games)|
|Prime community environments (Hub source)|[repo](https://github.com/PrimeIntellect-ai/community-environments) (`prime-environments` redirects here)|270★, 2026-09-07|Apache-2.0|Games: balrog_bench, hanabi, mastermind, text_quests, wiki_race, nyt_connections, fruit_box, enigmata, arc_agi. Mostly evals; **no strategy/4X/deckbuilder**. The hosted Hub website was not browsed (read in part)|
|OpenEnv (Meta/HF)|[repo](https://github.com/openenv/OpenEnv)|2914★, 2026-11-30|BSD-3|envs: atari, chess, connect4, openspiel, textarena, snake, maze, grid_world, unity, dm_control, reasoning_gym, harvest_rush, carla, sumo_rl, finrl (+ tool/coding envs)|
|GEM|[repo](https://github.com/axon-rl/gem)|519★, 2026-01-21|Apache-2.0|game_env: crosswords, fifteen_puzzle, 2048, guess_the_number, hangman, mastermind, minesweeper, sokoban, sudoku, tower_of_hanoi, wikigame, word_search, wordle; multiagent base|
|Reasoning Gym|[repo](https://github.com/open-thought/reasoning-gym)|1557★, 2026-11-30|Apache-2.0|games/: boxnet, countdown, emoji_mystery, futoshiki, kakurasu, knight_swap, **mahjong**, maze, mini_sudoku, n_queens, puzzle24, rush_hour, sokoban, sudoku, survo, tower_of_hanoi, tsumego (single-step puzzles)|
|Enigmata|[repo](https://github.com/BytedTsinghua-SIA/Enigmata)|85★, 2025-08-13|Apache-2.0|36 puzzles incl. checkmate_in_one, sudoku, minesweeper, maze, 8/15-puzzle, countdown, game24, star_battle, tic_tac_toe, binario, hitori|
|RAGEN|[repo](https://github.com/mll-lab-nu/RAGEN) (moved from RAGEN-AI)|2853★, 2026-10-28|MIT|env/: bandit, countdown, frozen_lake, 2048, rubikscube, sokoban, sudoku, alfworld, webshop, spatial|
|Atropos (Nous)|[repo](https://github.com/NousResearch/atropos)|1361★, 2026-07-04, **archived** [obs README]|MIT|game_environments: diplomacy, gymnasium (Blackjack etc.), textworld; plus a reasoning_gym wrapper|
|AgentGym / AgentGym-RL|[repo](https://github.com/WooooDyy/AgentGym)|862★, 2026-05-30|MIT|BabyAI, TextCraft, Maze/Wordle (lmrlgym), SciWorld, ALFWorld, WebShop, WebArena [prior for list]|
|ART (OpenPipe)|[repo](https://github.com/OpenPipe/ART)|10880★, 2026-11-30|Apache-2.0|examples: 2048, codenames, tic_tac_toe (+ self-play), prisoners-dilemma, rock-paper-tool-use, temporal_clue|
|rLLM, SkyRL, verl agent loops|[prior]|unverified|Apache|frameworks; games mostly via TextArena/RAGEN envs [prior]|

### D. Classic RL platforms
|Platform|Link|Maturity [obs-gh]|License|Notes|
|---|---|---|---|---|
|ALE (Atari)|[repo](https://github.com/Farama-Foundation/Arcade-Learning-Environment)|2462★, 2026-11-30|GPL-2.0|C++; 18 actions|
|MiniGrid|[repo](https://github.com/Farama-Foundation/Minigrid)|2547★, 2026-11-30|NOASSERTION||
|Craftax|[repo](https://github.com/MichaelTMatthews/Craftax)|482★, 2026-10-27|MIT|JAX (Crafter + NetHack-like)|
|Jumanji|[repo](https://github.com/instadeepai/jumanji)|877★, 2026-10-16|Apache-2.0|JAX puzzles and routing|
|Melting Pot|[repo](https://github.com/google-deepmind/meltingpot)|915★, 2026-10-13|Apache-2.0|MARL social dilemmas|
|Procgen, GVGAI, Griddly, Overcooked-AI, NLE/MiniHack, Unity ML-Agents, ViZDoom, DeepMind Lab, MineRL/MineDojo, Jericho/TALES/TextWorld, ScienceWorld, ALFWorld|[prior]|unverified|various|Canonical; Procgen and DM Lab effectively unmaintained [prior]|

## Notable details

**Game-coverage matrix.** Rebuilt from the verified game lists in sections A–C. A game counts once per distinct benchmark or hub that ships it. TextArena ports re-exported by OpenEnv and other hubs are not double-counted.

- **Saturated (≥3 distinct benches):**
  - Sokoban: lmgame, KORGym, GEM, RAGEN, Reasoning Gym
  - 2048: lmgame, KORGym, GEM, RAGEN, Orak, ART, TextArena
  - Sudoku: TextArena, KORGym, GEM, RAGEN, RG, Enigmata
  - Wordle: TextArena, KORGym, GEM, verifiers
  - Minesweeper: TextArena, KORGym, GEM, Enigmata
  - Tower of Hanoi: SmartPlay, KORGym, GEM, RG, TextArena
  - Tic-Tac-Toe: GameBench, SPIN, GTBench, lmgame, ART, TextArena, Enigmata
  - Connect-4: SPIN, GTBench, TextArena, OpenEnv
  - Chess: TextArena, SPIN, Kaggle, OpenEnv, Enigmata (mate-in-one)
  - Kuhn/Texas poker: GTBench, TextArena, SPIRAL, verifiers, lmgame, Kaggle
  - Liar's Dice: GTBench, TextArena
  - Negotiation/bargaining: GTBench, TextArena, SPIRAL, Kaggle
  - Codenames: GameBench, TextArena, ART
  - Hanabi: SPIN, TextArena, Prime community
  - Diplomacy: SPIN, TextArena, AI_Diplomacy, Atropos, DSGBench
  - Werewolf/hidden-role games: TextArena SecretMafia, GameBench Two Rooms, Kaggle Werewolf
  - Pokémon Red: lmgame, Orak, VideoGameBench, Claude/Gemini harnesses
  - Minecraft: SmartPlay, Orak, Mindcraft, Voyager
  - Crafter: BALROG, SmartPlay
  - Countdown: RAGEN, RG, Enigmata, TextArena
  - Slay the Spire: Orak, SpireClimb, sts-bench, SpireBench
  - Civilization: CivRealm, CivBench V, CivBench VI, CivWorldBench, DSGBench, VideoGameBench (Civ I)
  - StarCraft II: Orak, SC2Arena, DSGBench, RTSGameBench
- **Covered 2× or emerging:** Balatro (BalatroBench, balatro-bench, plus the jackdaw sim). Polytopia (polytopia-bench LLM; tribes-rl and the superhuman-bot RL engines). Catan (TextArena, Agents of Change). Santorini (GameBench, TextArena). Hearthstone (Battlegrounds TavernBench, plus the ACM Hearthstone study). Super Mario (lmgame, Orak). Street Fighter (Orak, DSGBench).
- **Once:** Stardew Valley, Darkest Dungeon, Her Story, Baba Is You (Orak/BALROG), NetHack (BALROG), Plants-vs-Zombies (KORGym), Spider Solitaire (KORGym), Mahjong (RG, as a single-step puzzle), Bohnanza, High Society, Stratego (TextArena), Hive, Arctic Scavengers (GameBench), Factorio (FLE), TFT (RL-only surrogate), MTG (drafting only), football management (FromPitch2Board).
- **Never found (searched):**
  - Eurogames: Terraforming Mars (only the classical-AI [TAG](https://tabletopgames.ai/assets/pdf/gaina2021terraforming.pdf) framework), Dominion, Ticket to Ride, Agricola, Wingspan, Splendor
  - Full-game MTG for LLMs
  - Paradox-style grand strategy (EU/HoI/CK)
  - Colony sims: RimWorld, Dwarf Fortress, Oxygen Not Included
  - City builders
  - Into the Breach and other tactics roguelikes
  - Auto-battler LLM benches other than HS Battlegrounds
  - Mahjong as a full 4-player game, in LLM benches
- **Structural observation [inferred]:** LLM benchmarks for real strategy games mostly drive the commercial game: Civ V/VI, Polytopia, Balatro, StS, Factorio and Orak all need a paid copy. Fast faithful simulators now exist for Balatro (jackdaw), StS2 (spire-mentor), Polytopia (Rust/C engines) and HS Battlegrounds (TavernGym). However, apart from TavernBench, none of them also ship an LLM text/tool interface plus an RL training hub integration (verifiers/OpenEnv/GEM). **No game from the user's focus set is present in any RL-for-LLM hub** [obs-gh dir listings].
- Hub reality check [obs-gh]: across verifiers, Prime community, OpenEnv, GEM, RAGEN, Reasoning Gym, Enigmata, ART and Atropos, the game envs are puzzles plus TextArena/OpenSpiel classics. The longest-horizon ones are Diplomacy, TextWorld and BALROG.

## Gaps (ranked; revised)

1. **Open, fast 4X with an LLM text/tool interface and a hub-ready RL API (Polytopia-like / Civ-lite).**
   - Why it matters: 30–300 turns, fog of war, a huge combinatorial per-turn action set, 2–4 players.
   - Now exists:
     - polytopia-bench, the LLM bench: it needs the real Steam game, uses short 30-turn games, and has 0★ [obs-gh].
     - RL engines superhuman-polytopia-bot (Rust, Apache-2.0, Bardur only) and tribes-rl (C/PufferLib, Might mode only, license unclear) [obs-gh]. Neither has a language interface.
     - CivBench V/VI (paid real game) and Freeciv benches (GPL, slow) [obs].
   - **Revised:** this is no longer "no environment". The gap is a *combined* package: faithful-enough fast engine, text/MCP interface, OpenEnv/verifiers adapter, and multi-tribe/full-rules coverage.
   - IP: Polytopia is a Midjiwan trademark and its assets are copyrighted. Rules-level clones exist publicly (Tribes, tribes-rl). An original-themed 4X is the safest path [inferred].
2. **Eurogame / economic board games** (Terraforming Mars, Dominion, Ticket to Ride, Agricola, Splendor, Wingspan).
   - Why it matters: engine-building, long-horizon compounding economics, N-player, mostly perfect information plus card randomness.
   - Exists: TAG (Java, classical AI) and Catan in TextArena. No LLM bench and no hub env were found.
   - Searches: "LLM benchmark Catan OR Ticket to Ride OR Terraforming Mars OR Dominion"; `gh search repos 'terraforming mars llm'`; `'dominion llm'`. These returned zero relevant repos [obs].
   - IP: game rules are not copyrightable, but names, card text and art are. Generic clones are feasible [inferred].
3. **Colony / city-builder / grand-strategy sims** (RimWorld, Dwarf Fortress, Paradox, Anno).
   - Why it matters: very long horizon, many-resource economy, events, multi-objective.
   - Exists: Factorio FLE (paid copy), ASIWorld (an original game), and business sims (CoffeeBench, E-Commerce Bench). None of these is a popular game clone.
   - Searches: `gh search repos 'rimworld llm agent'` returned nothing, and the arXiv query "colony management RimWorld/city builder/Dwarf Fortress" surfaced only econ/survival sims [obs].
4. **Full-game CCG/TCG for LLMs (MTG, Hearthstone constructed).**
   - Why it matters: hidden hands, stack/priority interactions, enormous card pools for generalization from rules text.
   - Exists: MTG has drafting benches only, plus a 0★ toy gym (open-gathering). Hearthstone has a study, not a released bench. Forge/XMage engines exist [prior] but have no LLM/RL hub wrapper.
   - Searches: 3 queries (MTG/Hearthstone LLM benchmark; auto-battler LLM; `gh search` MTG RL / `forge mtg reinforcement learning`) [obs].
   - IP: MTG card text is copyrighted, so an original CCG is safer [inferred].
5. **Deckbuilders, revised downward: faithful sims exist, but no LLM/hub packaging.**
   - **Correction confirmed** [obs-gh/README]:
     - jackdaw-balatro: Rust, bit-exact, ~180k steps/s, MIT, Gymnasium API.
     - spire-mentor: StS2 Rust sim, ~60k combats/s, MIT. It needs the owner's copy only for art, and is a snapshot of a private repo.
   - Remaining gap: neither ships a text/LLM interface, multi-turn RL hub adapter or leaderboard. Auto-battlers (TFT surrogate, stale Super Auto Pets gyms) lack faithful open sims, apart from Hearthstone Battlegrounds TavernGym.
   - IP risk is high for faithful clones of Balatro and StS (commercial games); jackdaw/spire-mentor rely on the user owning the game for assets [obs/inferred].

**Empty or near-empty searches (pass 1 + 2):**
- "Polytopia LLM agent environment" (pass 1; pass 2 found polytopia-bench)
- `gh search repos 'terraforming mars llm'`, `'dominion llm'`, `'rimworld llm agent'`, `'forge mtg reinforcement learning'`: no relevant hits [obs]
- "LLM Teamfight Tactics OR Super Auto Pets OR Hearthstone Battlegrounds": only TavernBench plus RL-only repos

## Sources

**GitHub (via `gh api`):**
- LLM game benches: TextArena/TextArena, spiral-rl/spiral, balrog-ai/BALROG, lmgame-org/GamingAgent, Joshuaclymer/GameBench, spinbench/spinbench, alexzhang13/videogamebench, krafton-ai/Orak, microsoft/SmartPlay, jinhaoduan/GTBench, vivek3141/gg-bench, multimodal-art-projection/KORGym
- RL-for-LLM hubs/frameworks: axon-rl/gem, open-thought/reasoning-gym, BytedTsinghua-SIA/Enigmata, mll-lab-nu/RAGEN, openenv/OpenEnv, PrimeIntellect-ai/verifiers, PrimeIntellect-ai/community-environments, NousResearch/atropos, WooooDyy/AgentGym, OpenPipe/ART
- Balatro / Slay the Spire: TylerFlar/jackdaw-balatro, coder/balatrobench, coder/balatrollm, alavico/sts-bench, tfriedel/spire-mentor
- Polytopia: chaber15/polytopia-bench, xsmfder/polytopia-agent-bridge, kevinz917/superhuman-polytopia-bot, pham-tuan-binh/tribes-rl, GAIGResearch/Tribes, HenBOMB/Polyfish
- CCG / auto-battlers: MCG-NJU/AutoTavern, ppx123-web/TFT_GOAT, manny405/sapai, alexdriedger/sapai-gym, andreped/super-ml-pets, augustomklee/super-auto-pets-ai, nymann/open-gathering
- Other game agents: JackHopkins/factorio-learning-environment, GoodStartLabs/AI_Diplomacy, mindcraft-bots/mindcraft, MineDojo/Voyager
- Classic RL platforms: Farama-Foundation/Arcade-Learning-Environment, Farama-Foundation/Minigrid, MichaelTMatthews/Craftax, instadeepai/jumanji, google-deepmind/meltingpot

**Web:**
- Kaggle Game Arena: https://www.kaggle.com/game-arena ; https://blog.google/innovation-and-ai/models-and-research/google-deepmind/kaggle-game-arena-updates ; https://www.kaggle.com/benchmarks/kaggle/game-arena ; https://arxiv.org/html/2609.31473
- Civilization / Freeciv: https://arxiv.org/html/2604.07733 ; https://arxiv.org/abs/2609.02459 ; https://arxiv.org/abs/2512.18564 ; https://arxiv.org/html/2401.10568v1 ; https://arxiv.org/html/2610.16450 ; https://arxiv.org/html/2606.29932 ; https://arxiv.org/pdf/2610.41264
- Other strategy benches: https://arxiv.org/html/2503.06047v2 ; https://arxiv.org/html/2506.10264 ; https://arxiv.org/html/2508.03368v1 ; https://arxiv.org/abs/2506.04651
- Slay the Spire / Balatro: https://epoch.ai/benchmarks/spireclimb ; https://arxiv.org/html/2610.12596v1 ; https://balatrobench.com/about.html
- CCG / auto-battlers: https://arxiv.org/pdf/2610.33845 ; https://dl.acm.org/doi/10.1145/3815598.3815599 ; https://arxiv.org/pdf/2508.08382 ; https://arxiv.org/pdf/2610.14883 ; https://arxiv.org/html/2506.12012
- Economic / survival sims: https://arxiv.org/abs/2606.16613 ; https://arxiv.org/pdf/2608.30730 ; https://arxiv.org/abs/2610.14807
- Other: https://arxiv.org/html/2310.01557v4 ; https://arxiv.org/pdf/2508.08501 ; https://arxiv.org/pdf/2506.10326 ; https://thekevinz.com/blog/polytopia-bench? (not opened; README read instead)

## Not known
- Stars for AutoTavern, the CivBench repos and the CivRealm repo (the `bsc-dom/CivRealm` path 404s; the new location was not found).
- The full Kaggle Game Arena game list beyond the snippet.
- The hosted Prime Intellect Hub catalogue beyond the community-environments repo.
- AgentGym's env list, and the games in rLLM/SkyRL (both from prior knowledge).
- Several 2026 arXiv items (LOLPlay, ROAR, Schedule-Rank-Profile, MTG 2605.06066) are known only from search snippets.
