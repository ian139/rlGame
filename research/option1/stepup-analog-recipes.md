# Step-up analog recipes (game AI: "matches built-in" → "clearly superior") — pass 2

Labels:
- **obs** = primary source read this session (read in part unless stated).
- **news** = first-party university news or a press article, not the paper.
- **recall** = prior knowledge, not re-read.
- **inferred** = my own estimate or reasoning.

## Findings (per system)

**Polytopia — kevinz917/superhuman-polytopia-bot** (obs, README; blog not read)
- Model: 0.5M-param network trained from random init with pure self-play PPO, with no human or scripted data. Later models: Plato is a 3.2M-param transformer.
- Simulator: Rust engine, validated against 27,785 recorded transitions, feeding 120k+ samples/s to the learner. "Billions of moves" in ~20 h on Modal; GPU type not stated in the README.
- Results: 48/48 wins vs the game's Crazy AI. An earlier bot that imitated a scripted player and then trained with PPO (c3) was surpassed.
- Fog of war: an omniscient critic used only during training.
- Search: a one-turn lookahead over sampled futures adds ~50 Elo.
- https://github.com/kevinz917/superhuman-polytopia-bot

**Generals.io — arXiv 2606.23348** (obs, HTML full text, read in part)
- Method: transformer policy, plain policy-gradient self-play on the sparse win/loss reward. No league, no shaping, no human data.
- Key ablations:
  - An EMA of the parameters is the better deployment policy than the last iterate.
  - Top-advantage filtering halves the cost of an iteration.
  - The prior state of the art (zero v3) needed potential-based shaping; this agent did not.
- Compute: the final agent used 4×H200 NVL for 7 days (672 GPU-h). Three schedule runs used 2,016 GPU-h. Parameter count not extracted.
- Simulator: JAX, 42.8M frames/s on one H200; 684k frames/s on a 64-thread CPU, vs 8.8k for the prior NumPy simulator.
- Results: #1 in 10/10 weekly ladders and 82.5% win rate over 1,147 games. Beat the top two humans 189–67 and 32–18.
- https://arxiv.org/html/2606.23348

**AlphaDefect — Slay the Spire 2, arXiv 2611.31076** (obs, HTML read in part; GitHub README fetch returned empty)
- Model: one PPO network per character makes every decision, in combat and outside it. Input is entity records (ID embedding + attributes) into a transformer. The Defect network has 19.4M params, 10.5M of them in embedding tables.
- Simulator: the real headless game engine — a few hundred engines on the CPUs of 1–2 machines (32–68 threads) and one RTX 3090/4090 learner. This collects ~5,000–10,000 decisions/s.
- Training: 1.3–6.7B decisions per character, 2.2–10.9 days each; 25 days and 14.2B decisions across six networks.
- Tricks:
  - Practice episodes replayed from saved states with fresh randomness.
  - EMA or distillation of checkpoints.
- Results: 62–77% wins at Ascension 10 with greedy play, 68–80% with test-time search (rollout and information-set tree search in boss/elite fights). Human-uploaded runs win 11–20%.
- **Most relevant analog for Unciv: an unmodified game engine at 5–10k decisions/s on consumer hardware was enough.**
- https://arxiv.org/html/2611.31076

**TavernAgent — Hearthstone Battlegrounds, arXiv 2610.33845** (obs, HTML read in part)
- Development: LLM research agents built the TavernGym simulator in 20 days.
- Model: 18M-param transformer (d=384, 8 layers) with a pointer head over 245 masked actions. Trained with PPO on a terminal placement utility, ~1.05M decisions per iteration, against "reality-calibrated" opponent libraries.
- Compute: 8×H200 with 128 CPU cores. ~1,900 GPU-h for the 23 shipped stages, plus ~16,700 GPU-h for exploration.
- Results: 91% of TavernBench play tasks vs ≤63% for frontier LLMs. The title claims it "rivals top players"; the paper reports beating the server's top-10 average on stats.
- https://arxiv.org/abs/2610.33845

**Ataraxos — Stratego, Nature 2026, CMU/MIT/NYU/Stanford** (obs abstract; news)
- Method: new techniques for self-play RL plus test-time search under hidden information.
- Results: beat Pim Niemeijer 15–1 with 4 draws, "first superhuman" result in Stratego.
- Cost: training reportedly cost <$8,000 (the-decoder; AI Weekly says "1/500th" of DeepNash's compute). Compute details are paywalled and were not verified.
- https://www.nature.com/articles/s41586-026-11036-y, https://news.mit.edu/2026/game-playing-ai-stratego-new-champ-0930

**DeepNash — Stratego, arXiv 2206.15378** (obs, ar5iv in part)
- Method: R-NaD; model-free, explicitly "without search", self-play from scratch. Network: U-Net torso with value and three policy heads.
- Result: all-time top-3 on Gravon. Compute not extracted.

**OpenAI Five — Dota 2, arXiv 1912.06680** (obs, ar5iv in part)
- Model: ~159M params, single 4096-unit LSTM (84% of params).
- Self-play: 80% of games vs the latest policy, 20% vs older ones.
- Compute: 770±50 PFlop/s·days over 10 months on thousands of GPUs. Uses "surgery" to continue training across changes.
- Results: beat world champion OG and 99.4% of humans. No search.

**AlphaStar — SC2, Nature 2019** (obs abstract-level: league + human data; numbers are recall)
- Model: ~139M params (corroborated by arXiv 2111.07631 table).
- Data and training: BC on ~971k human replays, then a league with main/exploiter agents. Compute ~16 TPUs per agent (recall; gamedeveloper.com).
- Result: Grandmaster, above 99.8% of ranked humans. No search.

**Cicero / Diplodocus — Diplomacy, arXiv 2210.05492** (obs, in part)
- DiL-piKL: planning regularized toward a human-imitation policy; RL-DiL-piKL extends it to self-play.
- Cicero itself is a 2.7B LM plus this planning (recall). Human data was essential because play is cooperative with humans.

**Lux AI S3 1st place — tonykozlovsky/lux-ai3-pub** (obs README)
- Method: PPO self-play plus a frozen-opponent pool and teacher-KL against forgetting, with BC from external replays as an option.
- Compute: final model ~3–4 days for ~1.5B env steps; >20B steps across the competition (GPU count not extracted).

**HoMM3 MMAI — vcmi-gym** (obs README)
- RL combat-only AI, shipped as experimental in VCMI 1.7.0. The README states no strength numbers; the strength vs built-in AIs is unknown.

## Comparison table
| Game | Method | Params | Compute | Search? | Self-play | Result | Label |
|---|---|---|---|---|---|---|---|
| Polytopia | PPO from scratch, omniscient critic, Rust sim 120k/s | 0.5M (→3.2M) | ~20 h cloud | 1-turn sampled (+50 Elo) | latest | 48/48 vs Crazy AI | obs |
| Generals.io | PG self-play, EMA, top-adv filter, JAX sim | n/e | 672 H200-h | no | latest only | #1 ladder 10/10 wks | obs |
| Slay the Spire 2 | PPO, entity transformer, real engine 5–10k dec/s | 19.4M | 1 RTX 4090 + ~32–68 CPU thr, 2–11 d/char | optional (+~6pp) | single-player | 62–80% A10 vs humans 11–20% | obs |
| HS Battlegrounds | PPO, pointer transformer | 18M | ~1.9k H200-h (18.6k total) | no | opponent libraries | ≈ top players | obs |
| Stratego (Ataraxos) | self-play RL + hidden-info search | n/e | <$8k | yes | self-play | 15–1–4 vs best human | obs abstract/news |
| Stratego (DeepNash) | R-NaD | n/e | large | no | Nash self-play | top-3 Gravon | obs |
| Dota 2 | PPO LSTM, shaped reward | 159M | 770 PF-days | no | 80/20 latest/past | beat world champs | obs |
| SC2 | BC humans → league RL | ~139M | ~16 TPU/agent, weeks | no | league + exploiters | GM, >99.8% | obs/recall |
| Diplomacy | LM + DiL-piKL | 2.7B LM | large | yes | human-regularized | top humans | obs/recall |
| Lux S3 | PPO + frozen pool + teacher KL | n/e | 3–4 d, 1.5B steps | no | latest + pool | 1st Kaggle | obs |
| Unciv (WhoIsJohannes) | BC built-in + PPO/CRR | ~250k | 250k+ games | no | vs built-in/self | matched built-in only | brief |

Abbreviation: n/e = not extracted.

## Unciv throughput, recomputed (inferred)
**Single 1v1 game.** A 1v1 AI duel takes 12–16 s. Assuming ~150–250 turns × 2 civs gives ~25 civ-turns/s per game.

**Cross-check against the large game.** 310 turns/min × 35 civs ≈ 180 civ-turns/s in one game. That figure is per game; the turn loop is mostly single-thread.

**Decisions per civ-turn.** Assume ~10–20 (units, cities, tech/policy picks).
- On a big map: ~2–3k decisions/s per JVM.
- 1v1 small map with the built-in AI: ~250–500 decisions/s per JVM.

**Across 30 cores.** ~25 game workers (M5 cores ≈1.3–1.5× M1 Pro) give **~10–20k decisions/s with the built-in AI**.

**With a neural policy.** Batched, in-process inference (no per-step IPC) plausibly loses 2–3×, giving **~3–10k decisions/s**. Naïve per-step Python↔JVM calls could drop this to <1k/s.

**Gap to Polytopia.** 120k/s is ~10–40× faster. The gap is much smaller than pass 1 implied; "5 games/s ≈ 2–3 days per 10⁶ games" was correct for games but undercounted decisions.

**Volume.** At 5k decisions/s: 1B decisions ≈ 2.3 days, 5B ≈ 12 days. That is the same regime as AlphaDefect (1.3–6.7B decisions at 5–10k/s on one RTX 4090). Polytopia took ~8B in 20 h.

## Answer
A step-up is achievable, and pass 2 changes the conclusion on infrastructure. **A Rust/JAX rewrite is not strictly required.** AlphaDefect reached expert-beyond-human play on an unmodified headless game engine at 5–10k decisions/s with one consumer GPU; Unciv on 30 cores is plausibly in that range (inferred).

What is required:
1. Batched in-process inference.
2. Self-play from win/loss that is not anchored to the built-in AI. The successes all train from scratch or drop the BC anchor; Polytopia's BC+PPO bot was beaten by from-scratch.
3. ~1–5B decisions of training.

**Can search + imitation + fewer samples substitute?** Search helps: +50 Elo in Polytopia, +~6pp in AlphaDefect, and it is central in Ataraxos and Cicero. But in every case search was added on top of a policy and value that had already been trained on billions of samples. No analog reached clearly superior play with imitation plus search on <10⁸ samples (inferred, from absence).

A rewrite remains the best way to cut wall-clock time 10–40× and enable fast iteration. On the evidence, it is an optimization, not a prerequisite.

## Recipe for Civ (ranked)
1. **Scale the real engine.** Run headless Unciv workers in-process with batched NN inference, targeting ≥5k decisions/s. Train 1v1 on small maps first. Rewrite in Rust/JAX only if this stalls.
2. **Self-play policy gradient on win/loss** with an EMA deployment policy, top-advantage filtering, and a 20% past-checkpoint pool or teacher-KL. Do not KL-anchor to the built-in AI.
3. **Entity transformer with pointer/autoregressive heads** (unit/city → action → target tile) and ID embeddings for game content (AlphaDefect, TavernAgent).
4. **Omniscient critic** for fog of war (Polytopia).
5. **Test-time search** via GameInfo.clone(): sampled one-turn lookahead scored by the value head, or Ataraxos-style hidden-information search.

**Compute** (inferred):
- **M5 Ultra.** 1–20M-param nets train fine with MLX, and AlphaDefect shows one consumer GPU suffices at 5–10k decisions/s. Expect **~3–14 days per 1–5B-decision run** locally, CPU/engine-bound.
- **Rented, matching Generals.io.** 672 H200-h ≈ $2–3k.
- **Rented, AlphaDefect-scale.** 1 RTX 4090 × ~10 days ≈ $100–300, plus CPUs.
- **Total program, with ablations.** $2k–10k rented is consistent with Ataraxos (<$8k) and the analogs above.

## Queries run
- gh README: polytopia-bot
- arXiv HTML: 2606.23348, 2611.31076, 2610.33845
- ar5iv: 1912.06680, 2206.15378, 2210.05492
- Nature: AlphaStar page, s41586-026-11036-y abstract
- MIT News and the-decoder (Ataraxos)
- READMEs: vcmi-gym, lux-ai3-pub
- web_search ×3
- Failed fetches: PDF parsing timed out; AlphaDefect GitHub README returned empty; the Ars Technica page did not load.

## Not known
- Ataraxos method, compute and parameters (paywalled). Generals.io parameter count. Polytopia GPU type.
- AlphaStar exact compute was not re-read. Botbowl, microRTS and GT Sophy were not covered.
- vcmi-gym strength numbers.
- Unciv decisions per civ-turn, and NN-inference overhead in the JVM, are assumptions. **A 10-minute benchmark of headless 1v1 with a batched dummy policy would settle the throughput question.**
- Whether from-scratch self-play handles Civ's longer games (300+ turns), multi-civ diplomacy and tech-tree credit assignment at ~1–5B decisions is unproven. No analog has that horizon × breadth.
