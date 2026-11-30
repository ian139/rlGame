# LLM-based step-up for a Civ-class agent (Unciv), 2026-11-30 (second pass)

Labels: **obs** = read this session; **inferred** = my reasoning or arithmetic; **unverified** = seen only in a search snippet or a prior note.

## Findings

### Compiled Agency (arXiv 2609.18996v2)

Source: https://arxiv.org/html/2609.18996v2 (Huang, Princeton; Xiao, NYU), main text read (obs). Appendices A–N live in an "extended version" and were not read.

- **Models.**
  - Opus 4.8 and Fable 5, run through Claude Code.
  - GPT-5.5, GPT-5.6-sol and Astra, run through codex.
  - Each runs at a fixed effort per cell, the highest available unless stated otherwise.
- **What they write.**
  - Each session starts from a game description, a raw interface, an empty policy file and general-purpose tools. There is no baseline, no starter code, no budget and no clock.
  - The agent ships a standalone controller that makes zero model calls at play time.
  - StarCraft II controllers are Python against the raw low-level API.
  - Civilization means Freeciv through CivRealm: full conquest games against built-in AIs, with a 16-game held-out exam per condition. One trial takes "minutes to hours".
- **Civilization results.**
  - Fable wins at every condition it attempted, but at "lottery-like" rates: the normal-1v1 mean is 4.7%.
  - GPT-5.6-sol at novice scored 9, 15 and 2 out of 16 across its three sessions.
  - Astra at **normal 1v1, the hardest Civ condition attempted**, scored **16, 16 and 16 out of 16**.
  - Moved to 7 other conditions, Astra's controllers won **74% of decided games (221/300; 36 of 336 unresolved)**. They lose ground mainly when a second opponent is added.
  - Inferred: Freeciv's harder AI levels ('hard', 'cheating') were not attempted.
- **StarCraft II results.**
  - Fable 5 clears Harder perfectly and wins 64% at Very Hard.
  - At Elite, Opus 4.8 scored 0, Fable averaged 59%, and Astra scored 12, 16 and 16 out of 16.
  - At Cheater:Insane, every Fable session won nothing; Astra scored 16, 5 and 12 out of 16.
- **Cost (roguelike, list price).**
  - Astra: $14.85 per session and $0.19 per held-out clear, finishing in 0.5–1.1 h.
  - Fable 5: $72.80 per session and $1.07 per clear, finishing in 1.5–7.5 h.
  - Civ and SC2 dollar costs are only in figures and appendices; not read.
- **Failure modes.**
  - Gains plateau early.
  - The "session lottery": large variance between sessions wherever headroom remains.
  - Rigorous local tests sit beside sparse validation of what actually ships.
  - Sessions stop on an implicit, model-specific transcript budget.
  - Civ losses are mostly deadline expiries while alive and often ahead on score.
- **Environment and evidence matter.**
  - Environment access adds 10–78 points over construction-only controls.
  - One-shot generation reaches at most 27%.
  - Refreshing the validation panel mid-session raised shipped success by 12.4 points (9 of 9 completed pairs).
- **Code.** The paper says "We release the benchmark, the corpus, and the replay tooling". No URL appears in the HTML main text; release location unknown.

### Has any trained LLM beaten a built-in AI in a long-horizon strategy game?

- **CivMarshmallow / CivTelescope** (arXiv 2610.41264, https://arxiv.org/html/2610.41264v1), obs, read in part:
  - Setup: the gameplay agent is **Qwen3-8B** with thinking off and full-parameter updates. The judge is Qwen2.5-7B-Instruct. Games have 4 players on a 1,000-tile map: the agent plus 3 Freeciv built-in AIs at a fixed difficulty, over 120 turns.
  - Metrics are **score gain per training phase and paired win rate between reward methods**. In mid-game, the judge reward gives +8.94 points, 77% above an end-of-game reward. A hybrid reward scores best.
  - **No win rate vs the built-in AI is reported in the parts read.** It is not a "beats the built-in AI" result.
  - Code is at github.com/jamesnulliu/CivMarshmallow; checkpoints are in the HF collection CivMarshmallow/civmarshmallow.
- **JEV-Star** (arXiv 2609.27331, StarCraft II), obs at abstract level:
  - Beats the strongest non-cheating built-in AI (Lv7) by combining fast "JEV" action selection with GPT-6 persistent planning.
  - Only 4 full-game wins at Lv5–7, 2 of them at Lv7.
  - **No fine-tuning** ("Neither method fine-tunes JEV or GPT-6").
- **Diplomacy** (Glickenhaus blog, Jan 2026), obs, third party:
  - Qwen3-14B with LoRA, GRPO and league play.
  - 80% win rate vs DumbBot, up from 72% for the base model.
  - DumbBot is a weak scripted bot.
- **Catan "Caratan"** (https://web-phi-one-47.vercel.app/), obs, third party:
  - A small LLM trained with GRPO beats its *untrained base* 88% of the time over 100 games.
  - No built-in-AI comparison.
- **Chess** (ChessArena, arXiv 2509.24239), obs: Qwen3-8B-Chess (SFT then RL) is on par with thinking LLMs, but **all LLMs are below Maia-1100**.
- **MARSHAL** (arXiv 2510.15414, ICLR 2026) and **SPIRAL** (arXiv 2506.24119): self-play RL on short games aimed at general reasoning, not at beating game AIs. Snippet level only.
- **Slay the Spire:** Epoch SpireClimb and SpireBench (arXiv 2610.12596) are frontier evaluations with no trained small model (snippet).
- **Polytopia (non-LLM, but it shows how to break a plateau):**
  - kevinz917/superhuman-polytopia-bot (40★), obs: a 0.5M-parameter self-play network beat the built-in **Crazy AI 48–0 with search and 24–0 without**. Games ended by capture around turn 21.
  - bengreff/polytopia, obs:
    - Behaviour cloning of the built-in AI reaches **9% vs Crazy**; the teacher itself gets 10%.
    - Fine-tuning on 7,732 human championship games reaches **94%**.
    - This is the same "cloning the built-in AI caps you at the built-in AI" plateau WhoIsJohannes hit. It was broken by better data or by self-play from scratch, not by RL on top of the clone.
- **Verdict.** No RL-trained or fine-tuned **LLM** found that beats a built-in AI's hard or strongest tier in a ≥100-turn strategy game.
  - LLM-related wins over built-in AIs come from **program synthesis** (Compiled Agency) or **frontier planning plus a non-LLM executor** (JEV-Star).
  - Small-network wins come from **self-play RL in a fast engine** or from **human data** (Polytopia).

### Vox Deorum (arXiv 2512.18564v2), obs, read in part

- 2,327 games on a tiny map with 4 players, about 375 turns each.
- The LLM strategist (GPT-OSS-120B or GLM-4.6) sits on top of Vox Populi's tactical AI and is **statistically tied** with that AI.
- OSS-120B used 20.35M input tokens per game, about **54k per turn** (inferred: 20.35M / 378 turns). GLM-4.6 used 11.68M.
- A Markdown state format cuts input tokens by "up to two-thirds".
- About $0.86 per game at OpenRouter prices.

### Unciv duel throughput (inferred arithmetic)

- **Inputs** (from main's context, not re-measured):
  - A 1v1 AI duel takes 12–16 s (gaen3erich fork PR #3).
  - 35-civ games run about 310 turns/min on an M1 Pro.
- **Assumptions:**
  - Each duel runs essentially single-threaded.
  - 30 concurrent games, one per core, scale near-linearly. Unciv's AI may use worker threads, and memory-bandwidth contention is unmeasured.
- **Duels per hour** = 30 × 3600 / t:
  - t = 16 s gives 6,750 per hour.
  - t = 14 s gives about 7,700 per hour.
  - t = 12 s gives 9,000 per hour.
- **Realistic range:** 6.7k–9k per hour at ideal scaling. At 70% parallel efficiency (an assumption), **about 4.7k–6.3k per hour**. The earlier "about 7k/h" holds only at near-ideal scaling.
- **M5 per-core speed** vs the M1 Pro where the 12–16 s was measured is unknown. If faster, these numbers rise.
- **Statistical power:** with paired seeds and win-rate p ≈ 0.5, the SE of a difference over 1,000 games is at most √(0.25/1000) ≈ 1.6pp, so the 95% CI is about ±3.1pp. Pairing lowers it further. Detecting +3pp needs roughly 1,000–2,000 games, about 15–25 minutes of compute.

### MLX feasibility

- **mlx-lm-lora** (https://github.com/Goekdeniz-Guelmez/mlx-lm-lora), obs:
  - 474★, 63 forks, 1 open issue, version 5.9.0 on PyPI about a month ago.
  - Training modes: SFT, DPO, CPO, ORPO, GRPO, GSPO, Dr. GRPO, DAPO, Online DPO, XPO, PPO and KLPO.
  - Single maintainer (inferred from the repo owner); no throughput numbers.
- **Upstream mlx-lm GRPO PR #1421**: closed. The PR text says mlx-lm had "no on-policy RL capability". Inferred: upstream still lacks RL.
- **LoRA training speed for an 8B model** (InsiderLLM guide, updated Nov 2026, third party): roughly 475 tok/s on an M2 Ultra, 380 on an M4 Max, 320 on an M3 Max.
  - For the M5 Ultra I extrapolate about 600–900 training tok/s (inferred, unverified).
  - H100 LoRA training on an 8B model is commonly several thousand tok/s (unverified).
- **Inference tok/s for 7–8B on an M-Ultra:** no primary number found this session. My earlier estimate (about 60–100 tok/s single-stream decode at 4-bit) stays unverified.
- **RL cost implication** (inferred):
  - One GRPO step with a group of 8 strategist calls of about 3k prompt + 300 output tokens needs about 2.4k decode tokens plus a backward pass over about 26k tokens. On M5 that is about 30–60 s per step.
  - 2,000 steps is therefore about 17–33 h locally. This is feasible for the strategist design but not for per-unit control.

## Answer

LLMs can step up a Civ-class agent, but the evidence-backed route is **LLM as programmer or planner over fast non-LLM execution**, not an RL-trained small LLM playing turns.

- Every verified win over a built-in AI involving LLMs is program synthesis (Compiled Agency, Freeciv normal 1v1: 48/48 for Astra) or frontier planning plus an executor (JEV-Star).
- Trained small LLMs so far only improve over their own baseline (CivMarshmallow, Catan) or beat weak bots (Diplomacy).
- Polytopia shows the non-LLM path past the imitation plateau: self-play RL from scratch in a fast engine, or human data.

Ranked designs (estimates inferred):

**1. Coding-agent loop patching Unciv's AI, gated by paired-seed duels**
- **Novelty vs prior art.** Medium. Compiled Agency wrote controllers from scratch on Freeciv; patching a strong existing heuristic AI with statistical gating, plus refreshing validation seeds (worth +12.4 points in the paper), is new.
- **Expected strength.** The best odds of beating the built-in AI.
- **Compute and cost.**
  - Agent cost is about $15–75 per session at roguelike scale; Civ is likely higher (unknown).
  - Gating runs locally at about 5–9k duels per hour.
- **Local feasibility (M5 Ultra).** Yes.
- **Main risks.** The session lottery, overfitting to seeds and opponents, and weakness against multiple opponents (74% vs 100% at home).

**2. LLM macro-plan proposals plus clone-and-rollout search with the built-in AI**
- **Novelty vs prior art.** Medium-high. CivHarness branches only to label positions.
- **Expected strength.** Likely to beat the built-in AI, but search alone may account for it, so it needs an ablation.
- **Compute and cost.** About 1 wall-minute of rollouts per game on 30 cores.
- **Local feasibility (M5 Ultra).** Yes.
- **Main risk.** Clone determinism (22 raw RNG sites).

**3. Strategist distilled into a 3–8B model, then GRPO/GiGPO with a CivTelescope-style reward**
- **Novelty vs prior art.** High on Unciv. On Freeciv, CivMarshmallow already does the RL part.
- **Expected strength.** Parity likely, beating the built-in AI uncertain.
- **Compute and cost.** About 17–33 h for 2,000 steps on M5, or about $50–150 on rented H100s.
- **Local feasibility (M5 Ultra).** Yes but slow.
- **Main risk.** The strategist only moves a few knobs, the same plateau that capped WhoIsJohannes.

**4. Design 3 evaluated on mutated rulesets**
- **Novelty vs prior art.** High.
- **Expected strength.** Its edge appears where the heuristic weights misjudge new rules.
- **Compute and cost.** As for design 3.
- **Local feasibility (M5 Ultra).** Yes.
- **Main risk.** The built-in AI may adapt generically.

**5. End-to-end LLM per-unit control**
- Not recommended: tens of thousands of tokens per turn, and no survival track record.

## Queries run

- **Pass 1 searches:** Vox Deorum; MLX GRPO; RAGEN/GiGPO; Compiled Agency; small RL model beats frontier; SPIRAL.
- **Pass 2 searches:** LLM RL beats built-in AI in SC2; fine-tuned LLM vs Freeciv hard AI; LLM GRPO Catan vs rule-based bot; Polytopia LLM fine-tuned vs built-in AI; Slay the Spire LLM RL; CivMarshmallow win rate; LLM self-play RL beats scripted AI (HF); mlx-lm LoRA tok/s on M3 Ultra.
- **Read:**
  - arXiv HTML: 2609.18996v2 (main text), 2610.41264v1 (in part), 2609.27331v1 (abstract and method excerpt), 2512.18564v2 (in part), 2509.24239v4 (in part).
  - GitHub: kevinz917/superhuman-polytopia-bot, bengreff/polytopia, mlx-lm-lora, mlx-lm PR #1421, grpo-mlx.
  - Web: Caratan site, Glickenhaus blog, InsiderLLM guide.

## Not known

- Compiled Agency: Civ and SC2 dollar costs, the release URL, and the identities of Astra and Fable (appendices and extended version not read).
- CivMarshmallow: whether the trained agent's win rate vs Freeciv's built-in AIs is reported anywhere (the paper was read in part).
- Measured Unciv duel time on M5 and its multi-core scaling; whether the 12–16 s figure used the default map or turn limit.
- Measured MLX inference and GRPO tok/s on M5 Ultra.
- Whether any unpublished or very recent work trains an LLM that beats a built-in AI's hard tier in a 4X game.
