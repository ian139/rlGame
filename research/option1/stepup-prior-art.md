# Prior art: trained Civ-class agents larger or stronger than tiny NN + small RL (as of 2026-11-30)

Labels: **obs** = I read the source this session; **inferred** = my reasoning; **unverified** = lead not checked. "(read in part)" means I read only parts of the source.

## Findings

### Table: trained agents (eval-only LLM work excluded)

| # | Game | Method | Model size | Compute | Opponent | Beat built-in AI? | Link |
|---|---|---|---|---|---|---|---|
| 1 | Civ II, run through the Freeciv engine [inferred; paper says "Civilization II"] | Non-linear Monte-Carlo search. A neural-network value function is fit online from rollouts, and text from the game manual is grounded into it | Small multi-layer NN (exact size not read) | 2011 CPU; budget not read | Civ II built-in AI | **Yes, with caveats.** >78% wins (IJCAI 2011). 65% wins in the ACL 2011 version (JAIR Table: 53.7% win / 5.9% loss). Games are truncated and use a single victory condition (Terra Nova §3) | [IJCAI 2011](https://ijcai.org/proceedings/2011/401), [arXiv 1401.5390](https://arxiv.org/abs/1401.5390) (obs, abstracts) |
| 2 | Civ IV | Amato & Shani: RL that selects among 4 scripted high-level strategies | Tabular / tiny | small | fixed scripted policy | Improves against a fixed policy; not a general win (unverified detail) | [AAMAS 2010](https://www.ifaamas.org/Proceedings/aamas2010/pdf/01%20Full%20Papers/01_03_FP_0248.pdf) (search snippet only) |
| 3 | Civ IV | Wender (MSc 2009): Q-learning / Sarsa for city placement | Tabular | small | n/a | n/a | [thesis](https://cs.auckland.ac.nz/research/gameai/dissertations/Wender_MSc_09.pdf) (snippet only) |
| 4 | Freeciv (CivRealm) | Tensor PPO baselines | Small NN | not stated | mini-games / built-in AI | Myopic; no (per prior notes) | [CivRealm](https://arxiv.org/abs/2401.10568) (prior notes) |
| 5 | **Freeciv (CivHarness)** | **CivMarshmallow.** Full-parameter on-policy RL (clipped policy objective, no KL or entropy term, GRPO-style group advantage over 8 rollouts per start) of a **Qwen3-8B policy LLM** (thinking disabled). Reward is dense, from **CivTelescope**: a Qwen2.5-7B-Instruct pairwise judge fine-tuned with LoRA r16 on 10,800 branch-and-replay position pairs. Reverse curriculum rem20→40→80→120; 12 iterations × 8 starts × 8 rollouts per phase; lr 1e-6 | **8B (policy) + 7B (judge)** | GPU budget not found in the parts I read | Agent is 1 of 4 players on a 1,000-tile map; the other 3 are **Freeciv built-in AI** at a fixed difficulty; 120-turn games | **Unknown / not claimed.** Results are in terminal-score *gains* (+8.94 at rem80; +5.21 for the full game with hybrid reward), not win rate vs the AI. Agent actions include city production, research and unit orders | [arXiv 2610.41264](https://arxiv.org/html/2610.41264) (obs, read in part: §5–6, App. B–C) |
| 6 | Unciv | WhoIsJohannes: hex-GNN behaviour cloning of the built-in AI, then PPO/CRR; 250k+ games | ~250k params | 6 weeks of games | Unciv built-in AI | **No.** Parity: "broad plateau direct RL could not climb off". Learners became ~10× more war-averse | [unciv-lab-findings](https://github.com/WhoIsJohannes/unciv-lab-findings) (obs) |
| 7 | Unciv | LucaVecchietti/RL-per-Unciv: SB3 PPO over the JSON state, economy phases only; combat and diplomacy phases unchecked | small MLP (inferred) | hobby | n/a | No results | [repo](https://github.com/LucaVecchietti/RL-per-Unciv) (obs, README) |
| 8 | Civ VI rules (CIVVIS Rust sim) and the real Civ VI via a hot-seat bridge | **Evolved scripted "genome"** of hand-written heuristic genes, screened in large self-play tournaments (~12k seats per batch). Its ARCHITECTURE doc says it "embeds an evolved scripted genome but **no value net**". Optional NeuralAi (25-feature value net) and PolicyAi existed; "their controlled evaluations were negative" | No NN in the live agent | Self-play at ~1–2.6 games/min per batch | **Firaxis AI in the real Civ VI**, 1 CIVVIS seat vs 5 AIs | **Yes below Deity, not at Deity.** Prince 41/41, King 76%, Emperor 59%, Immortal 30%, Deity 17% (59/340; an even seat would be 16.7%) | [CIVVIS](https://github.com/MartinHalvorson/CIVVIS), [ARCHITECTURE.md](https://github.com/MartinHalvorson/CIVVIS/blob/main/docs/ARCHITECTURE.md) (obs) |
| 9 | Freeciv (CivRealm) | Compiled Agency: frontier coding agents *write* programmatic controllers by interacting with the env. Not NN training, but optimization against the game | Code, not weights | minutes to hours per trial; >5,000 versions | Freeciv built-in AIs | **Yes in some cases.** "Civilization controllers that win complete games by conquest" (16-game held-out exams) | [arXiv 2609.18996](https://arxiv.org/html/2609.18996) (obs, read in part) |
| 10 | Polytopia (Tribes framework) | PolySolver: MCTS with heuristic rollouts and a value function, plus a DQL agent trained on its experience | small | small | Tribes baseline agents (Random, OSLA, MCTS) | Beat the Tribes baselines 100% (n=20); not the real game's AI | [Stanford report](https://www.felipebarbosa.co/polysolver.pdf) (obs, read in part) |
| 11 | **Polytopia (real 2.17.3 rules)** | **kevinz917**: pure self-play PPO from random init. Rust engine checked against 27,785 real transitions; >120k samples/s. **Omniscient critic** (asymmetric actor-critic; the largest single gain in ablations). Per-turn γ/λ "turn clock". Autoregressive masked action head. Opponent pool of past snapshots. Optional **one-turn determinized search** (16 candidate turns, +~50 Elo) | Champion **519k** CNN; hero-1v1 **1.97M**; **Plato 3.2M** conv+transformer | Champion: 20 h, 7.7B samples, <$500 (8×32 CPU procs + 1 H100). Plato: 25.6B samples, **~337 H100-h, ~$1,498** | Real built-in **Crazy AI** | **Yes.** Champion 48–0 with search, 24–0 without. Plato 48–0 vs a *replica* of Crazy | [repo README](https://github.com/kevinz917/superhuman-polytopia-bot) (obs) |
| 12 | Polytopia | Earlier c3 bot from the same author: imitation of a scripted player, then PPO | small | — | — | Champion beats c3 92% | same README (obs) |

### Supporting facts (not trained agents)
- **Terra Nova's paper reports no learned baselines.** A search for "PPO" matched only "opponent", and "baseline" had no hits. It is a pure environment paper. This corrects the prior note claiming a "Terra Nova JAX baseline". [arXiv html 2511.15378](https://arxiv.org/html/2511.15378) (obs, read in part).
- **Vox Deorum is eval-only.** GPT-OSS-120B and GLM-4.6 act as strategists over the Vox Populi algorithmic AI; across 2,327 games they were statistically tied with VPAI. RL tactics are mentioned only as future work. [arXiv 2512.18564](https://arxiv.org/html/2512.18564) (obs).
- **SAGA** (2606.29932): a prompted LLM multi-agent setup on CivRealm with "cross-game evolution". It appears to be no weight training [inferred from abstract snippets; unverified].
- **civ5-headless** (ruskyandrei): headless Civ V BNW autoplay "many games at once". Infrastructure only; no trained agent found in its README (obs).
- **Industry:** search found no public evidence of ML or NN game AI at Firaxis (Civ VII), Amplitude (EL2 "Update #49 AI improvements"), or Mohawk (Old World AI updates, 2021 AI-programmer podcast). I did not open these pages. **unknown**.
- **Big labs:** no DeepMind, OpenAI, or Microsoft trained Civ agent turned up. David Silver co-authored Branavan 2011 (obs).
- **Replay datasets:** no public Civ, Freeciv, or Unciv human-replay dataset for offline RL was found (**unknown**; not searched exhaustively).

## Answer

**"Only tiny NN + small RL exist" is PARTLY TRUE, and false in the ways that matter.**

1. **Bigger models have been trained, but only on Freeciv, and they don't show they beat the AI.** CivMarshmallow full-parameter RL-trains a **Qwen3-8B policy** with a fine-tuned **7B judge** as reward, playing 120-turn games against 3 Freeciv built-in AIs. It reports only score gains over its baselines; it makes no claim to beat the built-in AI. No SFT or distillation from frontier-model trajectories was found, and no larger LLM was trained on any Civ-class game.
2. **Smarter-than-built-in agents exist, but they come from search, code, or hand-tuning, not big networks.**
   - Branavan 2011 used MC search with an NN value function and won >78% vs Civ II's AI, on a truncated game.
   - CIVVIS is an evolved heuristic genome with no NN. It beats real Civ VI Firaxis AI up to Emperor and sits at roughly parity at Deity (17%).
   - Coding agents in Compiled Agency won Freeciv conquest games.
3. **Pure-RL wins over a 4X built-in AI exist only in Polytopia.** Self-play PPO with an omniscient critic and a fast Rust sim beat Crazy AI 48–0. Even so, the networks are small (0.5–3.2M params) and compute is modest (~$500–1.5k of H100 time).
4. **In Civ-class games proper (Civ / Freeciv / Unciv), no NN policy has been shown to beat the built-in AI on full games.** WhoIsJohannes on Unciv plateaued at parity.

**What the evidence says about scaling up [inferred]:** the Polytopia result came from a cheap, verified, very fast simulator plus self-play, the asymmetric critic, and turn-level credit assignment, not from model size. The levers that are actually open for Unciv are a native fast simulator, self-play instead of cloning the AI, an omniscient critic, and turn-level search. The other open lever is Freeciv-style LLM RL with outcome-grounded rewards.

## Queries run
- arXiv html 2610.41264 (§5–6, App. B–C), 1401.5390 abstract, IJCAI 2011/401 abstract, 2511.15378 html, 2512.18564 html, 2609.18996 html (all read in part)
- GitHub READMEs: kevinz917/superhuman-polytopia-bot, MartinHalvorson/CIVVIS (+ docs list, ARCHITECTURE.md, GENE_HEURISTIC_RANKING.md), ruskyandrei/civ5-headless, LucaVecchietti/RL-per-Unciv, WhoIsJohannes/unciv-lab-findings
- web_search: Polytopia bot; Freeciv/Civ fine-tuned LLM GRPO; Branavan 2011; Civ VII Firaxis ML; older Civ IV RL; fine-tuned LLM CivRealm; AlphaZero/MCTS 4X; Old World/Humankind/EL ML; CivRealm follow-ups; big labs Civ
- gh search/repositories: freeciv RL, unciv RL, civilization alphazero, freeciv llm fine-tune, civilization grpo, civ5 headless, polytopia RL (all others timed out or returned nothing)
- Polytopia blog: the fetch returned only metadata ("520k-parameter network ... beats the game's hardest AI 48–0")

## Not known
- CivMarshmallow GPU-hours, and whether the trained Qwen3-8B wins vs Freeciv AI (not in the parts I read).
- Whether the Polytopia bot is superhuman against *humans*: no human-ladder evidence read; the README backs only the result vs built-in AI.
- Branavan's exact NN size, game length and map, and whether the engine was Freeciv.
- Amato & Shani and Wender results (snippets only).
- SAGA, CivAgent, and Kimpton AI's Civ V study: assumed eval or prompting, not verified.
- Industry ML AI at Firaxis, Amplitude, or Mohawk: no evidence found; absence not proven.
- Public human-replay datasets for any Civ-class game.
- Forks like dgaddes/polytopia-bot and NeoLorenzo/PolyVision were not inspected.
