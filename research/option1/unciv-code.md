# Option 1 — Unciv static code feasibility

Source: shallow clone of yairm210/Unciv at HEAD (version 5.0.4, tagged 2026-11-30). All claims **obs** (read this session) unless marked *inferred*/*unverified*. Paths relative to repo root. Nothing built or run, so no throughput numbers.

## Findings

### 1. Existing headless / simulation entry points
| Item | Evidence (obs) |
|---|---|
| `Simulation.kt` (326 lines) | Batch AI-vs-AI via coroutines `Dispatchers.Default`, one `GameStarter.startNewGame` per game (`logic/simulation/Simulation.kt:~99-135`). Still reads singleton: `UncivGame.Current.gameInfo!!.ruleset.victories` (init block, ~l.58-65). Uses `gameInfo.simulateUntilWin/simulateMaxTurns` flags (`GameInfo.kt:190-192, 368, 452-455`). Output = printed win-rate/stat tables, not a step API. No agent in the loop. Sets `mapParameters.seed = 0` for every game, so the maps are identical. |
| `desktop/.../ConsoleLauncher.kt` | Hard-coded 2-civ AI-vs-AI sim (`Simulation(newGame, 500, 8)`), no CLI args, no step/reset interface. Sets `UncivGame.Current = UncivGame(true)` and loads rulesets (l.~25-40). Not a usable CLI. |
| `tests/src/com/unciv/dev/OjhBenchmark.kt` | Most useful harness. Boots headless with only `Gdx.files = HeadlessFiles()` (no HeadlessApplication), `UncivGame(true)`, `UncivGame.Current = game`, `game.settings = GameSettings()`, `game.files = UncivFiles(Gdx.files)`, `RulesetCache.loadRulesets(noMods=true)`, then `GameStarter.startNewGame(setup)` and loops `info.nextTurn()`. Has `--seed`, `--players`, `--size`, `--map`. Proves a no-window process works. Written for the third-party "Objective Judge Horizon" benchmark. Requires a Spectator "human" because `setTransients` does `civilizations.first { it.isHuman() }` (`GameInfo.kt:785`). |
| `tests/.../logic/NextTurnLatencyTest.kt` | Measures wall-clock of one `nextTurn()` from a save file (no numbers committed). |
| Serialization tests | `GameInfoCloneTests`, `GameSerializationTests`, `LoadGameTest` exist. `GameInfo.clone()` (`GameInfo.kt:200`) gives a deep copy, which is useful for snapshot/fork. |
| Gym/Python/MCP/gRPC | None in the repo (grep of tree structure; no such dirs). |

### 2. Turn loop (`logic/GameInfo.kt:385-499`)
`nextTurn()` ends the current *human* civ's turn (`TurnManager(player).endTurn`), advances `playerIndex`, then loops `while (isSimulation() || player.isAI() || …)` running `TurnManager.startTurn` → `automateTurn()` → `endTurn` for each AI/city-state/barbarian civ, until it reaches the next human, then `startTurn` for that human. So the natural RL shape is: external agent = the one Human civ; each `nextTurn()` = "end turn" + all AI turns. Single-threaded within one game. Turn-time cost is dominated by `automateUnits` (comment in `NextTurnAutomation.kt:94`: "this is the most expensive part"; l.79 `adoptPolicy` "todo can take a second - why?"). *Unverified*: absolute ms/turn.
AI entry: `TurnManager.automateTurn()` (`civilization/managers/TurnManager.kt:376`) → `NextTurnAutomation.automateCivMoves` (`automation/civilization/NextTurnAutomation.kt:48`) which does popup response, trade, diplomacy, religion, policy, tech, gold, units (`UnitAutomation`, `WorkerAutomation`, `CivilianUnitAutomation`, `AirUnitAutomation`, …), city production (`ConstructionAutomation`). AI already runs on a `GameView(...).civView`, i.e. the new View layer (see §4).

### 3. Coupling counts (obs, grep)
- `UncivGame.Current` in `core/src`: **348 occurrences / 145 files**. Of those: `logic/` **93 / 35 files** (multiplayer ≈45 of them, simulation 5, files, UI-ish); `ui/` **200**; `models/`+`json/` **40**.
- Gameplay-relevant `logic/` singleton reads (non-multiplayer): `GameInfo.kt:240,450,488`; `TurnManager.kt` (4); `Battle.kt:656,723,729`; `WorkerAutomation.kt:440,454,455`; `RoadBetweenCitiesAutomation.kt` (3); `UnitMovement.kt:75,157,952,985` (`settings.useAStarPathfinding`); `City.kt:116,118`; `CityConstructions.kt:898-899`; `GameStarter.kt:152`. All are `settings.*` reads or `worldScreen?.autoPlay` (null-safe) — i.e. fixable with an injected settings object; none is deep state.
- `RulesetCache.kt:56,102` use `UncivGame.Current.files.getModsFolder()` (mods only; built-ins via `Gdx.files.internal`, l.34).
- `import com.badlogic.gdx` in 343 of 682 `core` `.kt` files (mostly `ui/`); in `logic/`: 33 files, `models/`: 26. In `logic/` the real runtime deps are `FileHandle` (12), `Gdx` (7), `Json/JsonValue` (10), `Vector2/Rectangle` (10), `Pixmap` (3, map/tile image stuff). `Gdx.app/Gdx.files` calls in `logic/` outside `files/` & `multiplayer/`: **9**; `models/`: **19** (`Gdx.files`/`Gdx.app`). OjhBenchmark shows `HeadlessFiles` is sufficient (so libGDX can stay as a dependency, just no windowing).
- Core Kotlin size: 682 `.kt` files; `logic/` ≈55k lines.
- Global mutable state that blocks per-game config: `UncivGame.Current.settings` (static) and `RulesetCache` (static, shared—good for memory, bad for per-game mod variants), `DebugUtils` statics (`CIV_IDS_IN_EXPERIMENT_GROUP`, `SIMULATE_UNTIL_TURN`), `Timers.singleton`.

### 4. Action surface and the "View" refactor (key finding)
Upstream is building exactly an agent-shaped API: issue **yairm210/Unciv#15280 "RFC: Views"** (opened 2026-07-26, stale-labelled 2026-11-18, 6 comments). Its body states players get a per-civ "view" with permission-checked, ID-addressable actions, goal "enable http-server-like request-response" (`core/src/com/unciv/view/View.kt` docstring), "hundreds of actions possible", acknowledges "discrete actions is HARD", and says the owner expects a multi-year migration "like the migration to Uniques (~1.5 years)". `core/src/com/unciv/view/` has 19 files / 1,854 lines (`GameView, CivView, CityView, MapUnitView, TileView, TileMapView, DiplomacyManagerView, TradeView, SpyView, ForeignCivView, …`). AI automation already runs through `CivView`. Recent commits (11 of last 100 on master by message grep) are "View implementation … see #15280", including "MapUnitView returns View-ish, **serializable actions – type, id, and 'available'**" (`UnitAction.id` doc: "Stable between calls, so the view API can look the action up again by (type, id) to invoke it"). Views carry `spectatorMode` and a `viewer` civ for fog-limited reads. *Inferred*: this is the closest thing to a ready-made observation/action layer and it is in flux.

State today: **no unified player-action abstraction**; actions are mixed — some are `UnitAction` objects with `action: (() -> Unit)?` closures (`models/UnitAction.kt:24-60`, produced by `map/mapunit/actions/UnitActions.getUnitActions(unit)` at `UnitActions.kt:46`), others are direct method calls the UI performs. Views have partial "try*" boolean mutators (`CivView.kt:120-141`, `MapUnitView.tryUpgradeTo` l.72) — not complete.

| Decision | Where applied (obs) | Abstraction? |
|---|---|---|
| Unit move | `UnitMovement.moveToTile` (`map/mapunit/movement/UnitMovement.kt:500`), `headTowards` (:313), `canReach/canMoveTo` mask helpers (`MapUnitView.kt:120-126`) | direct call |
| Attack | `Battle.moveAndAttack` (`battle/Battle.kt:40`), `attack` (:106); target enumeration `AttackableTileView` | direct call |
| Found city / unit specials (fortify, pillage, upgrade, great-person, religious) | `UnitActions.getUnitActions` → `UnitAction.action`; `CityFounder.foundCity` (`city/managers/CityFounder.kt:19`) | **UnitAction list** (enumerable = natural action mask) |
| Build improvement / road | `UnitActionsFromUniques`, `MapUnitView.canBuildImprovement` (:100) | UnitAction + view check |
| City production | `CityConstructions.setCurrentConstruction` (:77), `addToQueue` (:970,1012), `purchaseConstruction` (:771,797) | direct call |
| Tech choice | `TechManager.techsToResearch`, `addTechnology` (`managers/TechManager.kt:307`), `canBeResearched` | direct state edit |
| Policy | `PolicyManager.canAdoptPolicy` (:233), `adopt` (:241) | direct call |
| Diplomacy | `DiplomacyManager.declareWar` (:535), `makePeace` (:635), `signDeclarationOfFriendship` (:720), `denounce` (:832) | direct call |
| Trade | `TradeLogic.acceptTrade` (`trade/TradeLogic.kt:115`), `TradeEvaluation.isTradeValid` (:27), `TradeView.kt` | direct call + popup alerts |
| Religion / espionage / city-state quests / promotions / specialists / city tile assignment | `ReligionManager`, `EspionageManager`, `UnitPromotions`, `UnitActionsReligion`… | mixed |
| Popups/notifications to be dismissed (turn can't end otherwise) | `civ.popupAlerts`, `respondToPopupAlerts` in `NextTurnAutomation.kt:56` | state machine to handle |

### 5. Fog of war
Per-civ visibility exists: `Civilization.viewableTiles` (`Civilization.kt:116`), `Tile.isVisible(civ)` / `isExplored(civ)` (`Tile.kt:309,317`), `MapVisualization(gameInfo, viewer)`, and the `View` classes filter by viewer (`TileView.isVisible(unit)`, `ForeignCivView`, `ForeignCityView`). Observation building for a civ is therefore feasible; but no existing tensor/text serialization of a view (the only serialization is libGDX Json of the whole GameInfo with no fog).

### 6. Serialization / RNG / reproducibility
- Save = libGDX `Json` of whole `GameInfo`, optionally gzip+base64 (`logic/files/UncivFiles.kt:436-498`, `gameInfoFromString/gameInfoToString`). *Unverified*: bytes per late-game save (no sample files in the clone other than ruleset dirs).
- Randomness: gameplay RNG is `GameContext.stateBasedRandom(caller)` = `Random(hash(caller, seed, this.hashCode()))` (`GameContext.kt:90-91`; `hashCode` at :121-136 uses `gameInfo.gameId.hashCode()` else `mapParameters.seed`). `GameStarter.kt:33,48` documents seeded-by-gameId. But `gameId = randomGameId()` (`GameInfo.kt:117`) and `MapParameters.seed` defaults to `System.currentTimeMillis()` (`MapParameters.kt:94`), so reproducibility needs setting both explicitly; 22 non-`stateBasedRandom` usages of `Random`/`.random()` in `logic/` (grep) could break determinism. `Simulation.kt` pinning `seed=0` for all games is a red flag that identical games repeated. *Inferred*: seeded reproducibility is plausible but unproven; needs a determinism test.
- Multi-threading: Simulation runs N games on N coroutines in one JVM, so engine is at least largely re-entrant per `GameInfo`; but the settings/Debug statics and `Timers.singleton` are shared. (`Simulation.kt` comment "these need to be thread-safe" at l.~131.)

### 7. Velocity / churn (via `gh api`)
Last 100 master commits span **2026-11-13 → 2026-11-30** (≈ 6 commits/day); authors: yairm210 44, Qualia-Li 20, SomeTroglodyte 11, ibrahim-iqbal 10. Releases: 5.0.1 (11-17), 5.0.2 (11-22), 5.0.3 (11-24), 5.0.4 (11-30). Very active; a major-version-5 View refactor is ongoing (11 of 100 commits message-match "View"). Core API is therefore **churning in exactly the area an external wrapper would bind to**, but the maintainer is also moving *toward* an agent-compatible API. Also 2026-era OjhBenchmark comment: calling `nextTurn()` from outside Java is fragile due to Kotlin default args (so a Kotlin-side driver module is preferred).

## Effort estimate (person-weeks; *inferred* estimates, not measured)
| Component | Estimate | Notes |
|---|---|---|
| Headless driver with no window, injected settings, multiple concurrent games in-process | 2-4 | OjhBenchmark already proves bootstrap; replace ~15 gameplay `UncivGame.Current.settings` reads with an injected object, or just set one static (fine if all envs share settings). Fix `Simulation` ruleset read. Maintain as a Kotlin module/fork, not upstreamed code. |
| Reset/seed/step/snapshot API (Kotlin) | 2-3 | `startNewGame`+`nextTurn`+`clone()`; determinism audit of the 22 raw-RNG sites; auto-dismiss popups; defined "turn" vs "unit action" step granularity. |
| Python bridge | gRPC/subprocess-stdio: 2-3; JPype: 1-2 but fragile | JPype gives in-process speed but ties Python and JVM lifecycles, GC, and threading; gRPC/stdio with a JVM server hosting N games is the safer vectorized design. Mind JVM startup (several s + ruleset load) → long-lived server, not per-episode launch. |
| Observation encoding (fog-correct tensor + text) | 3-5 | Hex grid layers, units, cities, techs, policies, diplomacy; per-civ visibility from `viewableTiles`/`explored`; var-sized entity lists. Mostly new code; View classes help but are unstable. |
| Action space + masking | 4-8 | The hardest part: ~hundreds of heterogeneous actions, no uniform action layer (see §4 table). Unit actions are enumerable via `getUnitActions`; city/tech/policy/diplomacy/trade need hand-written enumerators + validators. Trade/diplomacy/popups can be left to scripted/AI defaults to cut scope (cost: fidelity). |
| Text / MCP interface | 1-2 (after the above) | Largely a serialization of observation + action list. |
| Gymnasium/PettingZoo vector wrapper, OpenEnv/verifiers/GEM adapters, leaderboard | 2-4 | Standard once the server exists. |
| **Total** | **~14-26 person-weeks** for a solid v1 (one strong engineer comfortable in Kotlin+Python); a minimal "end-turn + a few action types + text obs" demo ≈ 6-8. | |

## Technical risks
1. **Throughput unknown (biggest):** AI turn cost (`automateUnits`, `adoptPolicy` "can take a second") on 8+ civ, late-game maps may give seconds per `nextTurn()`; no benchmark numbers in the repo. Must measure (`OjhBenchmark turns`) before committing. Per-game memory + GC with dozens of parallel games on a JVM heap is unverified.
2. **API churn:** View refactor (#15280) is mid-migration, with the stated multi-year horizon and an owner who warns against forks (merge hell). Bind to `GameInfo`/managers (stable-ish) or wait; either way a fork needs periodic rebase.
3. **Singleton/static leakage:** `settings`, `Debug`, `Timers`, `RulesetCache` are global; per-game mods/settings impossible in one JVM without refactor.
4. **No action abstraction:** action validity logic often lives in UI (`UiOnlyUnitActions`, screens); masks must be reconstructed → fidelity bugs, illegal-action handling.
5. **Determinism:** `gameId`/seed defaults are wall-clock/random; 22 raw RNG sites; unproven.
6. **Human-required constraint:** engine requires one Human civ; external agents map to that; multi-agent (PettingZoo AEC with several humans) goes through hotseat logic in `nextTurn()` (l.420-441) — feasible *inferred* but untested. Popups (trade requests, etc.) must be handled for turn to proceed.
7. **Licensing:** MPL-2.0 (file-level copyleft) – fork changes to Unciv files must stay MPL; wrapper in separate files/process is unrestricted (*inferred*, not legal advice).

## Verdict
Feasible but not trivial and not already done *in-tree*: the engine is genuinely headless-capable (OjhBenchmark boots with `HeadlessFiles` only; `Simulation` runs parallel games), the singleton coupling in gameplay `logic/` is shallow (≈ 20 settings/worldScreen reads, not state), and per-civ fog (`viewableTiles`, `View` classes) exists. Missing: step/reset API, determinism guarantee, any Python/gym/MCP layer, a uniform action layer, and performance numbers. Biggest strategic wrinkle: upstream's own "Views" refactor (#15280) is converging on an ID-addressable, permission-aware, serializable action/observation API with explicit "http-server-like" intent — this either makes Option 1 much cheaper later or makes a fork obsolete/divergent. Rough cost: ~14-26 person-weeks for a solid v1, ~6-8 for a minimal text-only demo; first gating step is a 1-2 day benchmark of `nextTurn()` ms on 4-8 civ standard maps.

## Queries run
- `git clone --depth 1 yairm210/Unciv`; reads/greps listed above (Simulation.kt, ConsoleLauncher.kt, OjhBenchmark.kt, NextTurnLatencyTest.kt, GameInfo.kt `nextTurn`, TurnManager, NextTurnAutomation, GameContext, UncivFiles, view/*, UnitAction.kt, UncivGame.Current/Gdx import counts).
- `gh api repos/yairm210/Unciv/commits?per_page=100` (dates, authors, "View" messages), `releases`, `issues/15280` + comments.

## Not known
- Measured ms per `nextTurn()` / games-per-second / memory per game (not run).
- Save size per game; whether seeded games are bit-reproducible.
- Whether `Simulation`'s 8-thread runs are free of cross-game interference beyond the statics noted.
- Exact count of `UiOnlyUnitActions`-style rules not reachable without the UI.
- Whether upstream would accept an "agent API" PR or how the View work will land (issue is stale-labelled but commits continue).
- Unread: ptezhub/Unciv, gaen3erich fork PR #3, issue #15448 (other slices).
