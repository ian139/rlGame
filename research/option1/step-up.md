# Can a Civ-class AI be taken a step up? (2026-11-30)

Detail reports:
- [stepup-prior-art.md](stepup-prior-art.md): every trained Civ-class agent found
- [stepup-why-plateau.md](stepup-why-plateau.md): a close reading of the 250k-game Unciv RL effort
- [stepup-analog-recipes.md](stepup-analog-recipes.md): what worked in Polytopia, Slay the Spire 2, Generals.io, Stratego, AlphaStar and similar
- [stepup-llm.md](stepup-llm.md): approaches that use language models

## Is it true that only tiny networks and small RL exist?

**Partly.** Corrected picture:

| Agent | Game | What it is | Beats the built-in AI? |
|---|---|---|---|
| WhoIsJohannes | Unciv | 250k-param GNN, imitation of the built-in AI then PPO | **No**, parity |
| CivRealm baselines | Freeciv | small PPO networks | No, myopic |
| **CivMarshmallow** ([2610.41264](https://arxiv.org/abs/2610.41264)) | Freeciv | **Qwen3-8B policy, full-parameter GRPO-style RL**, with a reward from a Qwen2.5-7B judge trained on branch-and-replay outcomes, 120-turn games | **Not reported.** It reports score gains vs other reward types; every trained policy beats prompting agents |
| Branavan et al. 2011 | Civ II | Monte-Carlo search plus a small NN value function, guided by the game manual | **Yes**, >78%, but on truncated games |
| [CIVVIS](https://github.com/MartinHalvorson/CIVVIS) | real Civ VI | evolved hand-written heuristics, **no NN** (its NN variants tested negative) | Yes up to Emperor (59%); parity at Deity (17% vs 16.7% expected) |
| Compiled Agency ([2609.18996](https://arxiv.org/abs/2609.18996)) | Freeciv | frontier coding agents write controllers | Yes: 16/16 ×3 at "normal" 1v1; 74% across other setups; harder AI levels not tried |
| Terra Nova | Civ-V-like JAX | environment paper | **No trained agents at all.** This corrects an earlier note in these files |

**Conclusion:** on full Civ, Freeciv or Unciv games, **no neural policy, small or large, has been shown to beat the built-in AI.** The wins that exist come from search, evolved heuristics or LLM-written code. The one larger model (an 8B LLM) doesn't report a win rate against the AI.

## The 250k-game plateau was not a real ceiling

Read closely, the Unciv effort was data- and design-limited, not proof that the game's AI can't be beaten:
- **Most of the 250k games were not RL.** They were rule tests and a 157,755-game balance census. The final RL runs used about **768 training games per seed**, evaluated on 80-game batches with about ±5–8pp noise while chasing 2–3pp effects.
- **It only re-weighted the built-in AI's own choices**, through 7 macro heads, starting from a clone of that AI and held near it by KL penalties. **Tactical unit movement was never learned**, though the authors say that is where losses happen.
- **The network was the smallest size defined.** Two larger sizes exist in the code but were never run.
- **It played one fixed opponent** (the stock AI), and its gains reversed on fresh maps (−6.4pp).
- **The win metric was weak:** a 4-player free-for-all with a 25% base rate, kingmaking, and 87% science victories.
- **Never tried:** decision-time search, self-play leagues, expert iteration, learned tactics, and 1v1 duels as the metric.

## What broke similar plateaus elsewhere

- **Polytopia, the closest 4X.** Cloning the built-in AI caps you at that AI: bengreff got 9% vs the hardest AI by cloning, and 94% with human data. kevinz917 trained **self-play from random weights** with a small 0.5M-parameter network, a **critic that sees the whole board** (the biggest gain in ablations), a fast verified sim, and a one-turn search (+50 Elo). It won **48–0** vs the hardest AI for under $500 of compute.
- **Slay the Spire 2 (AlphaDefect).** The real headless engine at about 5–10k decisions/s, one RTX 4090, 2–11 days per character. It reached 62–80% wins at the top difficulty, against 11–20% for humans. This is the regime Unciv would be in: an estimated 3–10k decisions/s across 30 cores (inferred, unmeasured), so a Rust/JAX rewrite helps but isn't required.
- **Generals.io:** a transformer with plain self-play, 672 H200-hours. **Stratego (Ataraxos 2026):** beat the top human for under $8k.
- **Pattern:** fast sim, self-play rather than cloning, an asymmetric critic, entity/transformer networks, a little search. Model size mattered least.

## The step-up ladder, cheapest test first

| Step | What | Cost | What it proves | Novel? |
|---|---|---|---|---|
| 0 | Benchmark headless Unciv 1v1 duels with a dummy batched policy (decisions/s, determinism from a seed) | about a day; needs a JDK installed | Whether the plan below is affordable | — |
| 1 | **Search on top of the built-in AI.** Branch with `GameInfo.clone()` and run rollouts for about 20–50 key decisions per game (city site, tech, war/peace, policy). Score with **1v1 duel Elo on fresh seeds** | days; about 5–9k duels/hour at ideal scaling across 30 cores | Separates "the AI is at the optimum" from "the RL was starved". The cheapest lever nobody tried | Yes for Unciv/Civ V rules |
| 2 | **Expert iteration.** Distil the search into the medium/large network, then add a league of past versions | weeks on the M5 Ultra (PyTorch MPS or MLX; small nets are fine without CUDA) | The first neural policy to beat a Civ-class built-in AI | **Yes, the headline result** |
| 3 | **Self-play from scratch, Polytopia recipe:** full-board critic, entity transformer, macro **and** tactical actions | AlphaDefect-scale: one GPU-class machine, days to weeks; rent H100s if MPS is too slow | Whether learning beats the heuristic outright, including tactics | Yes |
| 4a | **Coding agent patches the built-in AI**, each patch accepted only if it wins paired-seed duels | $15–75 per session plus local duels | The fastest likely way to beat the AI; patches could go upstream | Medium (Compiled Agency did Freeciv from scratch) |
| 4b | **Small LLM strategist** (3–8B): imitate good play, then GRPO with a branch-replay judge as reward (CivMarshmallow ported to Unciv) and the step-2 network as tactician. **Evaluate on rule-shifted rulesets** | 17–33 h for 2k steps on the M5 (inferred), or $50–150 on H100 | Whether a language model's ability to read rules beats a fixed net when the rules change | **Yes**, highest research novelty |

Not recommended: an LLM controlling every unit (about 54k tokens per turn in Vox Deorum, and no track record).

## Bottom line

A step up is open and well-motivated: **nobody has shown a learned Civ-class agent beating the built-in AI**, and the one serious attempt left the standard levers unused. The best-evidenced route is the Polytopia and AlphaDefect recipe: search, then expert iteration or self-play, measured with duel Elo, not a bigger network. The rule-shift LLM (4b) is the most novel follow-on once a strong tactician exists.

## Risks

- **Throughput is unmeasured** on this machine, and determinism from a seed is unproven (same-seed games were nondeterministic in the Unciv lab; there are 22 raw RNG sites).
- **No CUDA on the M5 Ultra.** Small policy networks train fine on MPS or MLX. LLM RL is slow locally; mlx-lm-lora (474★, one maintainer) has GRPO and PPO, but upstream mlx-lm does not.
- **The built-in AI may genuinely be near-optimal for macro play** in the base ruleset (war is negative-sum and science dominates). Step 1 tests this directly; duels, where war matters, are the right place to look.
