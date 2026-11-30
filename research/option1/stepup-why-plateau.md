# Why the WhoIsJohannes Unciv RL effort plateaued, and what it did not try

Labels: **obs** = I read the primary source in this session; **inferred** = my reasoning from what I read; **unverified** = not checked.

## Findings

### What they built (obs)
- Sources: [unciv-lab-findings README](https://github.com/WhoIsJohannes/unciv-lab-findings), [HOLISTIC-CAMPAIGN.md](https://github.com/WhoIsJohannes/unciv-lab-findings/blob/main/findings/HOLISTIC-CAMPAIGN.md), [AI-FINDINGS.md](https://github.com/WhoIsJohannes/unciv-lab-findings/blob/main/findings/AI-FINDINGS.md), [METHODOLOGY.md](https://github.com/WhoIsJohannes/unciv-lab-findings/blob/main/findings/METHODOLOGY.md), [NEURAL.md](https://github.com/WhoIsJohannes/unciv-lab-findings/blob/main/NEURAL.md), and [HARNESS.md](https://github.com/WhoIsJohannes/unciv-lab-findings/blob/main/HARNESS.md), all read in full. In the `unciv-ai-training` repo, branch `seamfix-perpetual`, I read these: `python/unciv_train/model.py` (RUNGS section only), `run_loop.py` (grep only), `winprob.py` (docstring only), `CONTRACT.md`, `training-runs/holistic/phase2.sh`, `FairOpponentModel.kt` (start only), and `DataPlaneHooks.kt` (start only). On branch `lab-upstream-sync` I read `specs/.../HOLISTIC-2026-08.md` and `HOLISTIC-WRAPUP-2026-08.md` in full. Its `PROGRESS.md` (232 kB) I only read in part, by keyword. I also read [Unciv #15448](https://github.com/yairm210/Unciv/issues/15448) and its comments.

**Model (obs):** the "small" rung has embed 8, one hex-GNN layer with 32 channels, no attention, and trunk width 128. The authors give ~250k parameters and a 1 MB ONNX file. Heads score each candidate (construction, wield, attack) or are masked (tech, policy, intent, war, peace). `model.py` also defines **medium** rung (2 GNN layers × 64 channels, 2 attention layers) and **large** rung (3 × 96, 3 attention layers). I found no record that either was used: the holistic scripts use `--rung small`, and the ledger keyword search found no medium/large runs (inferred from that absence).

**Observations (obs):** the inputs are a spatial hex graph, entity tokens for units and cities, and a "fair" opponent model. The fair model hides information from unmet civs, gives tech as a count only, and gives demographics as rank and bucket only. `omniscientOpponents` exists only as an ablation switch.

**Learned vs heuristic (obs):** seven heads are learned:
1. construction
2. unit intent
3. wield (which city to march on)
4. attack target
5. war/peace
6. tech
7. policy

The ledger says tactical movement was never learned. Only movement's "STRATEGIC layer" was touched, "never the MICRO layer" (PROGRESS.md 2026-08-12). Workers, citizen assignment, trade/diplomacy deals, religion and city-site choice stay with the heuristic (inferred from the head list).

**Reward (obs):**
- The terminal reward is win or loss.
- On top of that is a PBRS shaping term, `--reward-shaping-coef 0.1`. Its potential is a calibrated gradient-boosted win-probability model with 33 features: own GameStats plus rank and ratio against the best alive opponent.
- The authors report AUC 0.74 at turns 51–100 and 0.80 at turns 150–175.
- In the holistic run this model is refit every round (`--winprob-adaptive`).

**Algorithm (obs):**
- BC warm start for 120 epochs on a corpus of 96 champion+GREEDY games, totalling 1.79M decisions.
- Then joint PPO/CRR with per-head PPO ratios plus dual-clip, KL leashes to the clone that decay to 0, and a replay window of 8.
- Hyperparameters: lr 3e-4, γ 0.99, λ 0.95, entropy 0.002, clip 0.2.

**Training volume per seed (obs, from `phase2.sh`):** 48 rounds × `--gen-games 16` gives **768 training games per seed**, plus 80 eval games per round. A 96-round continuation doubles that. Each run used 6 threads and 56 GB under systemd on a Linux CPU box; no GPU is mentioned (inferred). The "250k games" headline is mostly the rule A/B tests and the 157,755-game balance census, **not RL experience** (obs: METHODOLOGY says "the balance census alone is 157,755").

**Opponents and worlds (obs):**
- Opponents are always the stock heuristic (`UNCIV_EVAL_OPPONENT=heuristic`): 1 learner vs 3 stock AIs.
- Searching `run_loop` and the ledger for league, opponent pool, self-play population, MCTS or rollout found **nothing**.
- The v10 world mix rotates real nations, natural maps and barbarians, with 2, 4 or 6 civs and a 350-turn cap.
- The main cell is 4 civs on a Medium map, so the baseline win rate is about 25%.

**Evaluation (obs):**
- Bars are pre-registered.
- Seeds are paired, with 8+ seeds of 100–150 games each.
- Results must replicate on fresh seeds.
- Same-seed games are nondeterministic. The native anchor win rate ranges from 11% to 37% depending on the nations seed.

**Results (obs):**
- The full-surface clone reached parity (−2.75pp).
- The screen passed at +2.3pp but the extension failed 0/4 (−2.9pp).
- Terminal evals: 3 seeds up, 3 down, mean −1.8pp.
- On fresh cells the learner scored **−6.4pp** (−10.3 and −17.3 in strong-champion cells). The authors read this as in-distribution adaptation, not real strength.
- The learner drifted from the champion on 12–99% of decisions per head yet landed at the same level.
- Learners became 10× more war-averse.
- The one net win was **+3.1pp from the construction head alone**, in its home cell.

**Stated hypotheses (obs):**
- The heuristic sits on a "broad plateau" or local optimum.
- The plateau "may be an artifact of the science-monoculture incentive landscape" (87% of wins are Scientific). Their parked revival plan is to retrain on the rebalanced ruleset.
- Remaining losses are "tactical (movement — where fixes die) or correct-opponent-play (leaders get dogpiled)".

### Rule-side context (obs)
- About 60 rule variants were tested. Two economic constraint-removals shipped (EXPAND and SLACK_SETTLE). The military family went 0/7.
- The GREEDY change (argmax instead of a weighted coin flip) gives +6.1pp, but the effect is **null in duels**.
- EXPAND's edge disappeared in crowded 4-civ games.
- So the champion being beaten is "stock + fixes + GREEDY". The teacher is +9.9pp stronger than stock (HOLISTIC-2026-08.md).

## Diagnosis: likely causes, ranked

| # | Cause | Evidence | Confidence |
|---|---|---|---|
| 1 | **Too little RL experience for the problem.** Credit assignment over 350 turns with 4-player noise, on about 768–1,536 training games per seed. | phase2.sh rounds × gen-games (obs). 80-game evals carry ~5pp binomial SD (inferred; the ledger itself says "~6–8pp at 40–80 games"). An expected gain of 2–3pp sits under the noise of every round's signal. | high (inferred) |
| 2 | **Measurement ceiling of 4-civ FFA win rate.** Base rate is 25%, the anchor spread across nations-seeds is 11–37%, dogpiling hits leaders, and outcomes are a science-race monoculture. Small policy edges get washed out. | Anchor spread and dogpile notes (obs). GREEDY is null in duels but grows with player count (obs), so the metric's sensitivity depends on the cell. | high |
| 3 | **The decisive layer was never learned.** Tactical unit movement, workers, citizens and diplomacy deals all stay heuristic, and learned heads only re-weight inside heuristic candidate sets (`CANDIDATE_KEEP_CURRENT`, champion-weight terms). That caps the reachable strategy space near the champion's. | "never the MICRO layer" (obs). Candidate-based heads (obs). | medium-high |
| 4 | **Anchoring to the clone plus a small network.** KL leashes, a BC init, and a 250k-parameter, one-layer GNN produce "drift without improvement". The medium/large rungs exist but no runs are recorded. | NEURAL.md and RUNGS (obs). No larger-rung results found (inferred from absence). | medium |
| 5 | **A single fixed opponent leads to overfitting.** Training only against the stock AI in rotating cells gave own-cell gains that failed on fresh cells (−6.4pp). This is classic exploitation of one opponent. | Fresh-cell result (obs). No league (obs, grep). | medium-high |
| 6 | **The heuristic really is near-optimal for macro play in this ruleset.** War is negative-sum, and science victory dominates. | 0/7 military rules, 6/6 learners war-averse, census (obs). This explains the plateau as a *macro* ceiling. It does not rule out gains from tactics or search. | medium |
| 7 | **The shaping reward targets the heuristic's own notion of progress.** The win-prob potential is fit on champion-played games, so its gradient favours "be like a winning champion". | winprob.py docstring (obs). The effect is inferred. | low-medium |

## Untried levers

EV and cost estimates are inferred. "Not tried" means I found no trace in the files read.

| Lever | Tried? | Expected value | Cost (M5 Ultra, 30 CPU cores) | Note |
|---|---|---|---|---|
| **Decision-time search:** branch with `GameInfo.clone()` and run K heuristic rollouts per macro decision (tech, policy, war/peace, city site), scored by Φ or by outcome at a horizon of +20–50 turns | no (0 hits for rollout, MCTS or clone in run_loop and the ledger) | **highest**. Search over a strong default policy is the standard way past a heuristic plateau (inferred). It needs no learning signal at 768-game scale. | Medium. A decision is K × ~50 turns, so a few seconds per decision on 30 cores. Restrict to ~20–50 key decisions per game. | Makes rollout-policy improvement (expert iteration) possible next |
| **Expert iteration:** distil the search decisions into the net, then repeat | no | high | Medium-high | AlphaZero-style. Turns lever 1 into a learned policy |
| League or population self-play, plus exploiters against the champion | no | medium. Targets the overfitting in cause 5. | Medium | Better generalization; win-rate gains against the stock AI are uncertain |
| Learning tactical movement and combat (per-unit or per-army policy) | no (MASS_ATTACK rule was null) | medium-high in duels/war, low in peaceful FFA | High. Needs a new action seam. | Where the authors locate the remaining losses ("where fixes die") |
| Bigger model (medium/large rungs) | defined, no runs found | low-medium alone. The data is the binding constraint. | Low | Cheap to add alongside search distillation |
| 10–100× more RL games (at ~12–16 s/duel, thousands of games per hour; inferred) | no (768 games per seed) | medium | Medium (CPU-bound JVM) | Lowers noise. Duels make this cheaper |
| Branch-replay dense reward (CivTelescope-style judge) | no. Φ is a stats GBT, not counterfactual. | medium. Better credit assignment. | Medium-high | Branching via `clone()` gives counterfactual labels directly |
| LLM strategic prior (Vox Deorum pattern) | no | low-medium for win rate, high for demo value | API cost per game | Unproven to beat strong heuristics |
| Imitating human games instead of the AI | no (no corpus found) | unknown. Humans open with Scout but the champion doesn't. The scout book scored +1.2pp, not significant. | High (no data) | Unciv multiplayer saves are not a known public corpus (unknown) |
| Curriculum / scenario tasks (war, opening) | partly (rule books only) | low-medium | Low-medium | Their `ScenarioGenerator.kt` exists (obs, not read) |
| Rebalanced ruleset (their revival hypothesis) | parked | unknown. It changes the game, not the agent's strength. | Low | Doesn't answer "beat the AI on stock rules" |

## Is "beat the built-in AI in 4-civ FFA" the right bar?

It is a poor instrument for measuring a step up (inferred, from the evidence above):
1. The 25% base rate plus kingmaking and dogpiling compresses effects. GREEDY's effect even changes with player count.
2. With science-victory monoculture and war being negative-sum, the best macro play in FFA converges on "peaceful tech race", which the heuristic already does well.
3. A ~5pp SD per eval point needs hundreds of games to resolve 2pp.

Better metrics:
- **1v1 duel win rate or Elo vs the champion** on fixed seeded maps. Duels are decisive, fast (12–16 s), and war matters in them.
- **Margin metrics**: turn-to-victory, the score/science ratio at t175, and Φ-advantage. These are continuous and lower-variance.
- **Exploitability-style tests**: whether the learner holds up against a league, or against champion variants (GREEDY, EXPAND, scout book).
- **Fresh-cell generalization** as the gate, which they already use.

A step up would show most clearly as a duel Elo gain that holds on fresh maps and nations.

## Recommended next experiment

**Search over the champion, in duels.**
- Decision-time rollouts with `GameInfo.clone()` on top of champion + GREEDY.
- Choices: K = 8 candidate options per decision for city site, tech, war/peace and policy, with 4 rollouts of 30 turns each, scored by Φ.
- Cell: 1v1 Medium, natural maps, real nations, 8 fresh seeds × 100 games, with their pre-registered bar (≥ +2pp, ≥ 6/8 seeds positive).
- If it passes, distil into the medium rung (expert iteration) and add a league of past searchers.

This tests the cheapest lever not yet tried, and the one most likely to work. It also separates "the heuristic is at the optimum" from "direct RL was data- and noise-starved". If search over the heuristic can't beat the heuristic, the plateau is real (inferred design).

## Queries run
- `gh api` git trees for both repos; the branches list (seamfix-perpetual, lab-upstream-sync, ai-greedy-tech-rebased and others).
- Raw contents of the files listed in Findings.
- `gh issue view 15448 --comments`.
- Python regex over run_loop.py and PROGRESS.md for: rollout, clone(, MCTS, league, opponent, rung, movement, GPU.

## Not known
- I did not read the full 232 kB ledger, so a search or league experiment could be buried in it. Keyword greps found none.
- Total RL games and compute across every run (v5–v15 plus holistic), and the exact hardware (CPU-only is inferred).
- Whether the medium/large rungs were ever trained.
- Whether `GameInfo.clone()` branches are deterministic enough for rollouts (same-seed games are nondeterministic, obs). Rollout variance cost is unmeasured.
- Rollout wall-clock cost on an M5 Ultra (unmeasured).
- Whether any human-play corpus exists.
- The model's actual performance against humans: all evidence is AI vs AI.
