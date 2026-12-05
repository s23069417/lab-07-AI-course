# JUSTIFICATION — which route, and why

All numbers below come from my own run of `lab07_three_routes.ipynb` and are also in `results.json`. Unless I say otherwise: γ = 0.95, start stock 5, scoring by `score_policy` (endless shop), seeds 0–9 (10 seeds), Q-learning with α = 0.5, half-life 50, ε = 0.2 (the defaults, not changed). "Lecture shop" means fee K = 0; "fee shop" means K = 200 tenge.

## 1. What was held identical

**What I wrote and what was supplied.** I wrote three functions:

- `bellman_backup`: Q[s, a] = R[s, a] + γ · Σ P[a, s, s'] · V[s']. I compute `p_next @ v` (shape actions × states) and transpose it to states × actions.
- `epsilon_greedy`: with probability ε a random order among the ones that fit; otherwise the best order that fits. When several orders have the same best Q, I pick one of them at random. I did this so that at the start, when all Q values are 0, the agent does not always choose order 0.
- `q_update`: target = r + γ · max over fitting orders of Q[s', a'], then Q[s, a] moves by α towards it. There is no check for the last day of an episode: the 100-day cut is truncation, not termination, so the update always looks ahead.

Everything else was supplied: the shop (`ShopParams`), the drivers (`run_value_iteration`, `run_q_learning`, the order-up-to sweep), the scoring rule (`score_policy`) and the comparison (`compare_strategies`).

**Checks.** `check_bellman_backup` passed all three tests, and `check_q_learning` passed all tests. The last cell of the notebook ran both again and reported "nothing missing in the notebook itself". These checks test that each function gives the right result on small cases (one backup case is built from the shop's own day rules). They do not test whether a long run converges, or how good the final policy is. That is what Parts 3 and 4 measure.

**What was the same for all three routes.** In Part 3 and Part 4b, one call to `compare_strategies` ran all three routes on one shop object (`SHOP` or `SHOP_K`), with one `GAMMA`, the same `SEEDS` and the same scoring rule. A reader can see this in those two cells: every route gets the same arguments.

**What was not the same:**

- **Days.** In Part 3 and 4b the sweep used 33,000 days (11 levels × 30 episodes × 100 days), value iteration 0, and Q-learning 100,000. So those tables compare the routes as they are, not at equal cost. Only Part 4c gives both sample-based routes the same budget.
- **Days in Part 4c.** The sweep needs at least 2 episodes per level (2,200 days). At a budget of 1,000 it used 2,200 days, more than Q-learning got. At 3,000 it used 2,200, less than Q-learning. At 10,000, 30,000 and 100,000 it used 9,900, 29,700 and 99,000.
- **Runs.** Value iteration has no randomness, so it was run once. The other two routes were run 10 times.
- **The scoring rule is not the lecture's.** The lecture scored 100-day shops; here every route is scored in an endless shop. For order-up-to-4 the notebook printed 8,415.9 over 100 days and 8,460.2 in the endless shop (difference 44.3). I use the endless rule because value iteration solves the endless problem, so under this rule its policy is exactly optimal and every regret is measured from a true optimum.

## 2. Why each route behaves as it does

**Order-up-to sweep: search inside a restricted family of policies.**
The sweep only looks at rules with one number S ("top the shelf up to S"). It can find the best rule in that family, but never anything outside it.

- *What I expected:* when the optimal policy is itself an order-up-to rule, the sweep should find the optimum. When it is not, the sweep should stop at a fixed gap that more days cannot close.
- *What happened:* on the lecture shop, value iteration's policy was "order up to 4 when stock ≤ 3", which is order-up-to-4. The sweep picked level 4 on all 10 seeds, with regret 0.0. With the fee, the optimal policy became "order up to 6 when stock ≤ 2": order less often but more each time. An order-up-to rule cannot do that, because it orders on every day the stock is below S and pays the fee each time. In Part 4a the best level stayed 4 for every fee from 0 to 400, and its regret grew with the fee: 0.0, 54.3, 352.1, 983.3, 1,896.2, 2,864.5. In Part 4c, at K = 200, the sweep's mean regret stayed at about 983–1,004 from 2,200 to 99,000 days. More days only stopped it from picking a wrong level on some seeds (max regret 1,192.5 with 2,200 and 9,900 days, 983.3 from 29,700 days).
- *Where it stops applying:* whenever the best policy is not in the family. Here that means any fee clearly above 0. Very small budgets also break it, because selecting the level becomes noisy.

**Value iteration: the Bellman optimality backup is a contraction.**
With γ = 0.95 < 1, repeating the backup moves V closer to the unique optimal V* every sweep. The greedy policy of V* is optimal.

- *What I expected:* the exact optimum, no spread (there is no sampling), no days used, and a cost of (number of sweeps) × (number of legal state-order pairs).
- *What happened:* the lecture shop took 386 sweeps and 25,476 backups, which is exactly 386 × 66. There are 66 legal pairs, because an order must fit: 11 + 10 + … + 1 = 66. The fee shop took 24,882 backups (= 377 × 66). Both runs used 0 days and about 0.02 s. No route scored above value iteration in any table, and no regret was below 0.
- *Where it stops applying:* it needs the table P and the rewards R. If the manager does not know the demand distribution, value iteration cannot be used at all. If P is wrong, the "optimum" is optimal for the wrong shop. If the state space were much larger (many products, many stock levels), the table would be too big.

**Q-learning: a sampled version of the same backup.**
Q-learning does the Bellman optimality update with one observed day instead of the expectation over P. It converges to the optimal Q if every pair is tried again and again (ε = 0.2 makes sure it explores) and the step size shrinks the right way. α / (1 + n / 50) shrinks slowly enough that the steps add up to infinity, but their squares do not.

- *What I expected:* the policy gets better with more days, but it is noisy across seeds, and states that are visited rarely are learned last.
- *What happened:* on seed 0 of the lecture shop, after 100,000 days, the policy was [4, 4, 2, 2, 0, …] instead of the optimal [4, 3, 2, 1, 0, …]. It was wrong only at stock 1 and 3 (regret 71.8). At K = 200 the mean regret fell from 1,327.5 (1,000 days) to 392.3 (3,000), 187.2 (10,000) and 73.7 (30,000). The sd across seeds also fell, from 326.0 to 60.0 at 30,000 days, but rose again to 128.9 at 100,000 days (mean 97.6), so more days did not keep helping.
- *Where it stops applying:* in a real shop every one of those days is a real day. 30,000 days is about 82 years (30,000 / 365). It also assumes that demand stays the same while it learns. If demand changed over the years, old experience would mislead it.

## 3. What was measured

**Conditions.** γ = 0.95; start stock 5; scoring by `score_policy`, the exact expected discounted return in an endless shop; seeds 0–9; Q-learning α = 0.5, half-life 50, ε = 0.2; the sweep with 30 episodes per level in Part 3 and 4b; fees K = 0 (Part 3) and K = 200 (Part 4b, 4c). Anyone can reproduce the numbers by running the notebook from top to bottom: the seeds are fixed, and `results.json` stores the settings. One caveat: Q-learning's numbers depend on how ties are broken in `epsilon_greedy`. A version that takes the first best order instead of a random one draws random numbers differently and gets different per-seed results.

**Lecture shop (K = 0), 10 seeds.** The optimum (value iteration) is 8,460.2 tenge.

| Route | Regret mean | Score sd | Score min / max | Days | Backups | sec/run |
|---|---|---|---|---|---|---|
| Order-up-to sweep | 0.0 | 0.0 | 8,460.2 / 8,460.2 | 33,000 | 0 | 0.74 |
| Value iteration | 0.0 | — | — | 0 | 25,476 | 0.02 |
| Q-learning | 71.8 | 128.0 | 8,029.1 / 8,460.2 | 100,000 | 100,000 | 6.18 |

**Fee shop (K = 200), 10 seeds.** The optimum is 6,065.5 tenge.

| Route | Regret mean | Score sd | Score min / max | Days | Backups | sec/run |
|---|---|---|---|---|---|---|
| Order-up-to sweep | 983.3 | 0.0 | 5,082.2 / 5,082.2 | 33,000 | 0 | 0.56 |
| Value iteration | 0.0 | — | — | 0 | 24,882 | 0.02 |
| Q-learning | 97.6 | 128.9 | 5,649.8 / 6,054.2 | 100,000 | 100,000 | 6.31 |

**Equal days (Part 4c, K = 200, 10 seeds), regret:**

| Budget (days) | Q-learning mean | Q-learning sd | Q-learning max | Sweep days used | Sweep mean | Sweep max |
|---|---|---|---|---|---|---|
| 1,000 | 1,327.5 | 326.0 | 1,770.9 | 2,200 | 1,004.2 | 1,192.5 |
| 3,000 | 392.3 | 254.6 | 755.0 | 2,200 | 1,004.2 | 1,192.5 |
| 10,000 | 187.2 | 211.7 | 714.4 | 9,900 | 1,004.2 | 1,192.5 |
| 30,000 | 73.7 | 60.0 | 193.2 | 29,700 | 983.3 | 983.3 |
| 100,000 | 97.6 | 128.9 | 415.7 | 99,000 | 983.3 | 983.3 |

The notebook reports that Q-learning's mean regret is below the sweep's at 3,000, 10,000, 30,000 and 100,000 days.

**Which differences are bigger than the spread.** In my DECOMPOSITION I planned that a difference smaller than the spread between seeds is not a finding. The comparison table does not print such a flag, so I check it here by hand:

- *K = 200, Part 4b, Q-learning vs sweep:* 983.3 − 97.6 = 885.7, almost 7 times Q-learning's sd of 128.9. A clear finding.
- *K = 200, 3,000 days:* 1,004.2 − 392.3 = 611.9, more than Q-learning's sd of 254.6. Even Q-learning's worst seed (755.0) beats the sweep's mean. A finding.
- *K = 0, Part 3:* 71.8 against an sd of 128.0. Read literally, not a finding. But the sweep was exactly optimal on every seed, and nothing can score above the optimum. So Q-learning was never better than the sweep on any seed; it was only sometimes equal.
- *K = 200, 30,000 vs 100,000 days for Q-learning:* 97.6 − 73.7 = 23.9, smaller than both sds (60.0 and 128.9). Not a finding. I can only say that I see no improvement after 30,000 days.

**Why K = 200.** Part 4a shows that at K = 200 the best order-up-to rule loses 983.3 tenge against an optimum of 6,065.5, about 16 %. That loss is clearly larger than the noise I saw in Q-learning (sd about 128). At K = 50 the loss is only 54.3, smaller than that noise, so the comparison would show nothing. At K = 300–400 the sweep is so far behind (1,896.2 and 2,864.5) that the comparison stops being interesting. 200 tenge is also the margin of one unit, so it is a realistic fee for this shop.

**Why regret and not the score.** With a fee the scores change a lot (the optimum is 8,460.2 at K = 0 but 6,065.5 at K = 200) and could even drop below zero. Regret measures every route against the best possible result in the same shop, so numbers from different fees can be compared. It is also never negative, which is a useful check (see §5).

**Why the same seeds.** With the same seeds, the routes see the same random days, so a difference between them comes from the route and not from luck. The spread across the 10 seeds shows how much one single run can be trusted.

## 4. The choice, and what would reverse it

**My recommendation: value iteration, for a manager who knows the shop's model.** That means a manager who knows the demand distribution (from sales records), the prices, the capacity and the fee, so the table P and the rewards R can be written down. For this manager, one day of real experience is expensive (it is a real day of profit), but a model costs nothing to solve.

**Against what it won, and by how much:**

- *Against the order-up-to sweep:* on the fee shop the sweep loses 983.3 tenge of discounted return (about 16 %), on every seed. Value iteration loses nothing, needs 0 days instead of 33,000 and runs in 0.02 s instead of 0.56 s. On the lecture shop both reach the optimum, so there the choice does not matter.
- *Against Q-learning:* Q-learning came close on the fee shop (mean regret 97.6, best seed 11.3 below the optimum: 6,065.5 − 6,054.2), but it needed 100,000 days, about 274 years of a real shop, and about 6.3 s instead of 0.02 s. With a realistic budget (1,000 days, almost 3 years) its mean regret was 1,327.5, worse than the sweep.

So value iteration is both the most accurate and the cheapest route, as long as the model is available.

**What would change my recommendation:**

- **No model, no fee (or a small fee).** If the manager cannot write down P, value iteration cannot be used. If the fee is 0, the order-up-to sweep is enough: it was exactly optimal at K = 0 and lost only 54.3 at K = 50. It is also easy to explain ("keep the shelf at 4").
- **No model, a clear fee, and a large budget of simulated days.** If someone has only a black-box simulator, with no table, and can afford at least about 3,000 simulated days, Q-learning beats the sweep at K = 200 (392.3 vs 1,004.2). With 30,000 days it gets close to the optimum (73.7).
- **Learning on the real shop.** Neither learning route is realistic here: Q-learning needs about 3,000 days (8 years) just to beat the sweep. A better plan would be to estimate the demand from sales data first, build the model, and then use value iteration. My runs did not measure how many days of sales data such an estimate needs (see §5).
- **The model is wrong.** If demand changes or P is estimated badly, value iteration's policy is optimal for the wrong shop, and a route that learns from the real shop could do better.

## 5. What this comparison cannot settle

**What the numbers do not show:**

- **One shop.** Capacity 10, one demand distribution, one γ. I compared all three routes only at K = 0 and K = 200. Part 4a covered more fees, but only for the sweep against value iteration.
- **10 seeds.** The sd values themselves are uncertain with only 10 runs. The worst seed can change a lot with more seeds.
- **Q-learning settings not varied.** I kept α = 0.5, half-life 50 and ε = 0.2. Other settings could make Q-learning faster. My tie-breaking rule also changes its per-seed results.
- **Only the order-up-to family for the sweep.** I did not try a two-number rule ("when stock ≤ s, order up to S"). Value iteration's policy at K = 200 has exactly this form, so such a sweep would probably close most of the 983.3 gap. I did not run it, so this is a guess.
- **The model is correct by construction.** Here P and the simulator are the same shop; the check passed, no route had regret below 0, and no route scored above value iteration. In a real shop the model would be estimated, and I did not test how much an error in P costs value iteration. My recommendation depends most on this, and it is exactly the assumption my DECOMPOSITION named as the most dangerous.

**Differences smaller than the spread:** Q-learning vs the sweep at K = 0 (71.8 against an sd of 128.0), and Q-learning at 30,000 vs 100,000 days (23.9 against sds of 60.0 and 128.9). I do not draw conclusions from either.

**How sure the ranking is.** "Value iteration ≥ every other route" is certain under this scoring rule, because it is the exact optimum. "Q-learning beats the sweep at K = 200" is solid from 3,000 days up. "Q-learning loses at 1,000 days" is unfair to Q-learning, because the sweep used 2,200 days there.

**What I would run next:**

- more seeds (for example 50) for the Part 4c budgets;
- a few values of ε and half-life for Q-learning;
- a two-number (s, S) sweep;
- value iteration on a slightly wrong P (for example demand estimated from 365 days of data), scored on the true shop.

The last one matters most. It would show whether "use value iteration" still holds when the model is only estimated, and until it is run, my recommendation is limited to a manager who really knows the model.


## 6. AI use

In this assignment, I used Claude (Anthropic) as an assistant.

**Understanding the task.** Claude explained how to use the README, template questions and what each
part of the notebook does, also explained the results after I checked each cell.

**The code.** Claude wrote the code for three of my functions (`bellman_backup`, `epsilon_greedy`,
`q_update`) and explained each line. I inserted them into my notebook and started each cell myself in
Colab; all checks passed.

**My own work.** I started the notebook, selected the fee K = 200, made commits and wrote down both documents referring to the my code outputs.
