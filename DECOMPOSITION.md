# DECOMPOSITION — the task in named parts, before any code

**The task as I read it:** get an ordering policy for the shop in three different ways, score all three with the same rule, change one condition of the shop (the delivery fee) and see what moves, then recommend one route in writing.

I wrote this from the README, before any code. The names below are mine and descriptive, except where the README already names something (`score_policy`, `epsilon_greedy`, `q_update`, `check_bellman_backup`, `check_q_learning`, `results.json`). Where the notebook uses other names, I will connect them in the notebook.

## 1. The subproblems

I split the task into eight subproblems. The first two are shared by everything. The next three are the three routes. The last three put the results together.

| # | Subproblem | What it does |
|---|---|---|
| S1 | **Shop model** | Describes one day of the shop for a given delivery fee K. In two forms: a *simulator* (given stock and order, draw one day: profit and tomorrow's stock) and a *table* (P and R for every stock and order). Also says which orders are legal in each state. |
| S2 | **Scoring rule** | Takes any policy and returns one number: its exact expected discounted return from 5 units on the shelf, γ = 0.95, endless shop (`score_policy`). Also computes regret = optimum − score. |
| S3 | **Route A: order-up-to sweep** | For each level S in a range, builds the rule "top the shelf up to S", tries it in the simulator, keeps the best S, returns that rule as a policy. |
| S4 | **Route B: value iteration** | From P and R, repeats the Bellman optimality backup until V stops changing, then reads off the greedy policy. |
| S5 | **Route C: Q-learning** | Without P or R, runs days in the simulator. Each day it chooses an order ε-greedily and updates one entry of Q. At the end it returns the greedy policy from Q. |
| S6 | **Comparison harness** | Runs the three routes on the same shop, same γ, same seeds. Scores each result with S2, counts the cost (env steps, backups, seconds), summarises the randomness over seeds (mean, sd, min, max of regret), and says for each pair of routes whether their difference is bigger than the spread. |
| S7 | **Sensitivity runs** | Chooses the inputs to vary and runs S1–S6 with them: K = 0 (the lecture shop), a range of fees, one chosen fee K > 0, and day budgets from 1,000 to 100,000 for the two sample-based routes. |
| S8 | **Decision and report** | Collects the numbers (`results.json`) and turns them into a written recommendation with its limits. |

**Completeness.** I took the task (the task sentence plus the notebook parts the README describes) apart and mapped each piece to a subproblem:

- "given the shop" → S1
- "obtain a policy by each of three routes" → S3, S4, S5
- "score all three by one rule" → S2 (the rule) + S6 (applying it the same way to all)
- "see what changes when one condition changes" (Part 4a, 4b) → S7
- "how the answer depends on the budget of days" (Part 4c) → S7
- "recommend one route in writing" → S8

A reader can check completeness the same way: every piece of the task has at least one S number, and every S number appears in the list. Nothing is left without an S, and no S is left without a piece of the task.

**Overlap.** Two places look like overlap, so I state the boundaries explicitly:

- **S2 and S6** both appear under "one scoring rule". S2 is the rule itself; S6 is where the rule is applied to compare the routes. The rule is written once (S2) and used once per route (inside S6). S6 never computes a score of its own.
- **S3 and S2.** S3 uses the simulator to *pick* S, but that is its internal selection step. The score reported in the tables still comes from S2. **S3 selects, S2 scores.**

**Could the set be smaller?**

- S7 reuses S6, so they could be merged. I keep them apart because S6 is *how* I compare (one procedure, fixed), and S7 is *what* I compare: it changes the inputs of the task (the fee, the day budget). Mixing "how" and "what" in one block makes it harder to see that the comparison itself stays the same when the shop changes.
- S4 and S5 could be merged as "the two learning routes". I keep them apart because they need different things: one needs the model, the other must not use it. Mixing them would hide exactly the difference the lab is about.
- S1's two forms (simulator and table) stay in one subproblem because they must describe the *same* shop. If they were separate, nothing would force them to agree.

## 2. Inputs, outputs and data flow

Notation: the stock can be 0…N, so there are nS = N+1 states. Orders are 0…M, so there are nA = M+1 actions. γ = 0.95, s₀ = 5.

| # | Input | Output |
|---|---|---|
| S1 | fee `K: float` (tenge, ≥ 0); shop parameters (prices, demand distribution, capacity) | `step(s: int, a: int, rng) -> (r: float, s_next: int)`; `P: array (nS, nA, nS)`, each row sums to 1; `R: array (nS, nA)`, expected profit; `legal: bool array (nS, nA)` |
| S2 | `policy: int array (nS,)`; P, R. γ = 0.95 and s₀ = 5 are fixed by the lab and the same for every route, not free inputs | `score: float` (tenge); `regret = optimum − score: float` |
| S3 | `step`, candidate levels `S_values: list[int]`, days per candidate, `rng` | `policy: int array (nS,)`; chosen `S: int`; `env_steps: int` |
| S4 | P, R, legal, γ, tolerance `tol: float`, `max_iter: int` | `V: float (nS,)`; `policy: int (nS,)`; `backups: int`; `converged: bool`; final change `delta: float` |
| S5 | `step`, legal, γ, `n_days: int`, α₀ = 0.5, half-life 50, ε = 0.2, `rng` | `Q: float (nS, nA)`; `policy: int (nS,)`; `env_steps = backups = n_days` |
| S6 | one shop from S1, the three routes, `seeds: list[int]` (10), budgets | table per route: regret mean / sd / min / max, env steps, backups, sec/run; for each pair of routes: is the difference bigger than the spread (yes / no); number of bad runs per route |
| S7 | K = 0; list of fees; chosen K; list of day budgets | the S6 tables for each setting |
| S8 | all tables | `results.json`; the written recommendation |

**Notes that pin down the interfaces.** These are the three functions I write myself. The notebook tests them with `check_bellman_backup` and `check_q_learning`. The name of the backup function in the code may be different.

- **backup:** `V (nS,) -> Q (nS, nA)`, with `Q[s,a] = R[s,a] + γ · Σ_s' P[s,a,s'] · V[s']`. Illegal (s, a) are masked so they can never be chosen.
- **`epsilon_greedy`:** `(Q, s, legal, ε, rng) -> a`. With probability ε it picks a random *legal* order; otherwise the best legal order, with ties broken at random.
- **`q_update`:** `(Q, s, a, r, s_next, α, γ) -> Q` (in place), with target `r + γ · max over legal a' of Q[s_next, a']`. There is no end state, so this always looks ahead, including on the last day of a run (truncation, not termination).

**Data flow, in order:**

1. S1 builds the shop for fee K → gives `step`, P, R, legal.
2. S4 takes P, R, legal → returns the optimal policy → S2 scores it → this is the **optimum**, the reference for all regrets on this shop.
3. For each seed: S3 takes `step` → policy → S2 → regret.
4. For each seed and budget: S5 takes `step` → policy → S2 → regret.
5. S6 collects steps 2–4 into one table and compares each difference between routes with the spread.
6. S7 repeats steps 1–5 for K = 0, for a range of fees, for my chosen K, and for each day budget.
7. S8 reads all tables and writes `results.json` and the justification.


**What each subproblem does when something is wrong:**

- **S1:** if a row of P does not sum to 1, or an action is legal in the table but not in the simulator, nothing after it can be trusted. I will check both before running any route.
- **S2:** this is supplied code. I expect it to reject a policy with the wrong shape, an out-of-range action or an illegal action, and I will check this. A route that produces such a policy has a bug, and I want to see it, not average it away.
- **S4:** if V has not settled after `max_iter`, it returns `converged = False` and the last `delta`. That row is marked "not converged" instead of being called optimal. With γ = 0.95 the backup is a contraction, so I expect it to converge, but I will check.
- **S5:** some (s, a) may never be visited. Their Q stays at its initial value and the greedy policy may pick them by tie-break. That is still a legal policy, so S2 scores it and the poor result shows up as regret. ε = 0.2 should make most pairs visited at large budgets, but not at 1,000 days; I expect the small budgets to show this. If Q becomes NaN or infinite, the run is marked bad.
- **S6:** a bad run (NaN in Q, or a policy S2 did not accept) is not used in mean, sd, min and max. S6 reports how many runs were bad for each route, and I say so in the text instead of hiding it.
- **S3:** if two levels score the same, I take the smaller S (fewer units on the shelf). If the best S is at the edge of the range, I note that the range may be too narrow.

**Can one subproblem be implemented alone?** Yes. For example, S4 can be written from its row in the table and the backup formula only, without S3, S5 or S6. For every subproblem the shared agreements are only three: a policy is an int array of shape (nS,) with one order per stock, the meaning of `legal`, and the fixed γ = 0.95 and s₀ = 5.

## 3. Constraints, assumptions and the reason for the split

**Constraints:**

| Constraint | Bears on |
|---|---|
| Value iteration may use P and R; it uses no simulated days | S4 |
| Q-learning may **not** use P or R, only days from `step`. Knowing which orders are allowed (`legal`) is not the model: it says what the manager can do, not what will happen | S5 |
| The sweep may only simulate; it is limited to "order-up-to S" rules | S3 |
| Every route is scored by the same S2: same γ = 0.95, same s₀ = 5, endless shop | S2, S6 |
| The two random routes use the same ten seeds | S6 |
| Equal day budgets for Q-learning and the sweep when comparing them (the sweep needs at least 2,200 days) | S7 |
| Q-learning's α starts at 0.5 and decays as α / (1 + n / 50), where n is the number of updates of that (state, order) pair; ε = 0.2. I may change α, the half-life and ε, and say so if I do | S5 |
| Orders must be legal in every state | S3, S4, S5, checked in S2 |
| Every number in the write-up must come from my own notebook run | S8 |

**Assumptions:**

1. **The morning stock is the whole state.** Demand on a day does not depend on earlier days. Without this, neither the backup (S4) nor the Q-update (S5) is justified, because both assume the Markov property.
2. **Demand is stationary.** The same distribution every day. This matters for S1 and S4 (one P for all days) and for S5 (old experience is still relevant later).
3. **The simulator and the table describe the same shop.** This matters for S2 and S6: regret only means "distance from the optimum" if S4's optimum is optimal for the shop that S3 and S5 experience.
4. **Stock is bounded**, so the table is finite and value iteration is exact. This matters for S1 and S4.
5. **Ten seeds are enough** to separate a real difference from noise. This matters for S6 and S8. I cannot know this before the run. If it is wrong, the spread will be large compared to the differences, and S6's yes/no flag will say "no". I treat "no" as "not a finding": I will not call one route better, and I will say so in the text.
6. **The delivery fee is the only condition I change**, and it changes only R (not P). This matters for S7.

**Why this split.** I split by *what each part needs and what it produces*, not by the order of the notebook. That gives the three routes clean, comparable boundaries: each one takes something from S1 and returns only a policy. The one thing they must hold in common, the scoring, is in a single place (S2) that none of them can change.

**An alternative I considered and rejected:** split per route, with each route as a full block (build its own shop access → find a policy → score itself → report). It looks natural, because each route becomes self-contained. I rejected it for two reasons:

- Scoring would appear three times, so the routes could end up measured in slightly different ways (different start stock, a finite horizon in one of them, simulated instead of exact scores). Then the comparison is not fair.
- The sensitivity part would have to change three blocks instead of one input to S1.

I also considered following the notebook's Parts 1–5. I rejected this too, because Part 3 and Part 4 both run all three routes. The same work would appear twice under different names.

**The assumption that would hurt most if wrong:** assumption 3, that the simulator and P are the same shop. Everything in my comparison is expressed as regret against value iteration's optimum. If the table that S4 solves differs from the simulator that S3 and S5 learn from, then:

- the "optimum" is not optimal for the shop that actually runs;
- regrets can become negative;
- the ranking of the routes could be an artefact.

How I will check it, before trusting any table:

- the `check_bellman_backup` case computed from the shop's own daily rules must pass;
- value iteration's policy must score at least as high as every other policy;
- **if any route has regret below 0, that is a red flag**: either P and the simulator differ, or the scoring is broken. I stop and find the cause before reading any comparison.
