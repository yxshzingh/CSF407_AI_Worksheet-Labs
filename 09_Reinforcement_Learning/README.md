# Lab 9 — Reinforcement Learning and Deep RL (CS F407)

**Yash Singh · 2024A7PS0617G** · Warehouse robots: tabular Q-learning → DQN → two-robot DQN with collision handling.

<!-- NOTE TO SELF: the code and this draft were produced with an LLM (Claude) from the lab handout.
     Read the code, run it, and edit Section 7 (reflection) so it reflects your own experience before submitting. -->

## Reproducibility

| Item | Value |
|---|---|
| Python / NumPy / Matplotlib / PyTorch | 3.12.3 / 2.5.4 / 3.11.2 / 2.15.0 (run on CPU) |
| Seed | 7 for every headline run (NumPy `default_rng`, `random`, `torch.manual_seed`) |
| Q-learning | 1,500 episodes, α = 0.2, γ = 0.95, ε: 1 → 0.05 linearly over the first 1,200 episodes, Q = 0 initially |
| DQN (1 robot) | 12,000 env steps, replay 20,000, batch 64, learn start 500, 1 update / 4 steps, target sync every 250 updates, Adam lr 1e-3, ε: 1 → 0.05 over first 80 % of steps |
| DQN (2 robots) | same settings, 60,000 env steps, 50 → 64 → 64 → 25 network |

```bash
pip install numpy matplotlib torch
python test_env_and_update.py     # Task 4  (environment + TD update)
python q_learning.py              # Task 5  (train + evaluate Q-table)
python q_experiments.py           # Task 5/8 plots, ε = 0 experiment, extra start
python test_dqn_loss.py           # Task 6  (loss on a hand-computed batch)
python dqn.py                     # Task 6  (single-robot DQN)
python test_two_robot_env.py      # Task 7  (predictions vs environment)
python dqn_two_robots.py                       # Task 7 (seed 7, 60k)
python dqn_two_robots.py --seed 8              # extra seeds (kept even where they fail)
python dqn_two_robots.py --seed 9
python dqn_two_robots.py --seed 9 --steps 120000 --tag s9_120000
python make_plots.py              # all DQN / two-robot plots
```

| File | Purpose |
|---|---|
| `warehouse_env.py` | single-robot environment (map, moves, rewards, termination vs truncation) |
| `q_learning.py` | ε-greedy, TD target, Q update, training, greedy and random evaluation |
| `dqn.py` | `QNet`, `ReplayBuffer`, `dqn_loss`, `train_dqn` (generic), single-robot evaluation |
| `two_robot_env.py`, `dqn_two_robots.py` | joint-state environment with collision rules; two-robot DQN (reuses `dqn.py`) |
| `test_*.py` | environment, TD-update, DQN-loss and two-robot tests (outputs in `results/`) |

---

## 1. Single-robot MDP and agent design

### Task 1 — MDP

| Component | Specification |
|---|---|
| State | Robot position `(r, c)`, 25 cells (21 free). Table / one-hot index `5r + c`. |
| Actions | 0 Up, 1 Down, 2 Left, 3 Right, 4 Wait |
| Transition | Deterministic. Target cell = position + move. Obstacle `{(0,2),(1,2),(3,2),(4,2)}` or off-grid ⇒ stay. Wait stays. |
| Reward | +10 reach goal · −1 attempted obstacle/boundary move · −0.1 any other valid action (mutually exclusive) |
| Initial state | `S = (2, 0)` |
| Terminal outcome | Reaching `G = (2, 4)` (true termination). 40-step cutoff = truncation only. γ = 0.95 |

**(a)** Only the robot's position, since map, goal and reward rules are fixed. **(b)** The next state and reward depend only on the current cell and action, so the position is a sufficient (Markov) state. The step counter is not part of the state because the 40-step cutoff is a data-collection limit, not part of the task. **(c)** Yes, deterministic. **(d)** Right ×4: `(2,0)→(2,1)→(2,2)→(2,3)→(2,4)`, 4 steps; `(2,2)` is the only door. **(e)** No. Search plans with a known model of the transitions; Q-learning estimates action values from sampled experience and never reads the map. Both can end on the same route.

### Task 2 — Agent plan

1. Grid: `OBSTACLES` set; position is a tuple. 2. `reset(start)` returns the start, `step(a)` returns `(next_pos, reward, terminated, truncated, info)` and never resets itself, so the true next state is available at truncation. 3. Q-table `25×5`, row `5r+c`. 4. With prob. ε uniform over the 5 actions, else argmax with random tie-breaking. 5. Target `y = r` if `terminated` else `r + γ max Q(s',·)`; truncation bootstraps. 6. An episode stops on termination or truncation (40 steps). 7. Evaluation: ε = 0, no updates, ties broken by lowest action index.

### Where each concept lives in the code

| Concept | Location |
|---|---|
| State and action representation | `warehouse_env.py`: `state_index`, `MOVES`, `ACTION_NAMES` |
| Reward and termination | `WarehouseEnv.step` |
| ε-greedy action choice | `q_learning.py`: `epsilon_greedy`, `epsilon_at` |
| TD target and Q-table update | `q_learning.py`: `td_target`, `q_update` |
| Training and greedy evaluation | `q_learning.py`: `train`, `evaluate_greedy`, `evaluate_random` |
| Replay buffer, batch sampling | `dqn.py`: `ReplayBuffer.add / .sample` |
| DQN TD target and loss | `dqn.py`: `dqn_loss` (`gather` picks the recorded action; `no_grad` target) |
| Optimizer step, target sync | `dqn.py`: `train_dqn` (`opt.step()`, `target.load_state_dict` every 250 updates) |

## 2. LLM prompts and corrections

The prompts followed the handout's templates. The exact map, coordinates, rewards, hyper-parameters and the termination/truncation split were stated in every prompt.

- **Prompt 1 (Q-learning):** the handout's example prompt, unchanged: 5×5 grid, obstacles, start/goal, mutually exclusive rewards, α = 0.2, γ = 0.95, seed 7, 1,500 episodes, linear ε over 1,200 episodes, 40-step cutoff, separate termination/truncation flags, bootstrap at truncation, a test mode that sets a position and takes one action, no path search.
- **Prompt 2 (DQN):** the handout's example prompt: one-hot 25 → 64 → 64 → 5, replay 20,000, batch 64, 500 warm-up steps, update every 4 steps, target sync every 250 updates, Adam 1e-3, MSE, detached targets, reward-only target for termination, 12,000 steps, ε over 80 %.
- **Prompt 3 (two robots):** joint state (two one-hots → 50), `j = 5aA + aB`, 25 outputs, simultaneous movement, same-cell and swap collisions, team reward `−0.1 − b + 5k + 5I` / `−10`, terminate on collision or both arrived, 40-step truncation, 60,000 steps, **no planner and no action filter**.

**Corrections / observations.** The generated code matched the specification on the first test run, so no rule had to be changed. What was adjusted afterwards: (i) test labels were reworded (one heading wrongly said "robot parked at its goal"); (ii) plot legends and repeated time labels were tidied; (iii) one deliberate design choice, documented here: during DQN *training* the non-exploratory action is a plain `argmax` (lowest index on ties) instead of random tie-breaking, which the handout only requires for the tabular agent.

## 3. Test results

**Environment (single robot)** — all pass (`results/test_env_and_update.txt`):

| Position | Action | Expected | Program |
|---|---|---|---|
| (0,0) | up | stay, −1, no termination | ✔ |
| (1,1) | right | stay, −1, no termination | ✔ |
| (2,1) | right | (2,2), −0.1 | ✔ |
| (2,1) | wait | (2,1), −0.1 | ✔ |
| (2,3) | right | (2,4), +10, terminate | ✔ |

Forty waits report **truncation** at step 40 (not termination); reaching the goal on exactly step 40 reports **termination**.

**Q-learning update** (`Q = 0.4, r = 1, max Q' = 2, α = 0.2, γ = 0.95`), computed by hand, then compared with the program:

| Case | Hand calculation | Program |
|---|---|---|
| Non-terminal | y = 1 + 0.95·2 = 2.9; Q = 0.4 + 0.2(2.9 − 0.4) = **0.9** | 0.9000 ✔ |
| Terminal, r = 5 | y = 5; Q = 0.4 + 0.2(5 − 0.4) = **1.32** | 1.3200 ✔ |
| Truncated, r = 1 | bootstraps ⇒ same as non-terminal = **0.9** | 0.9000 ✔ |

Only the **terminal** case ignores the next-state value. Truncation is a collection cutoff, not the end of the task, so it still bootstraps.

**DQN loss** (`test_dqn_loss.py`): target net outputs max 2 for every input; online net gives Q(s,a) = 0.4 / 1.0 / −0.5 for the recorded actions 0 / 1 / 2. Targets `[2.9, 5, 2.9]` (non-terminal, terminal, truncated); hand loss `(6.25 + 16 + 11.56)/3 = 11.27`, program **11.27000** ✔. No gradient reached the target network ✔; online gradients are non-zero only on the recorded actions' outputs ✔; truncated loss 6.25 vs terminal loss 0.36 for the same transition ✔.

## 4. Training plots and greedy trajectories

| | |
|---|---|
| ![Q training](plots/q_training.png) | ![Q greedy](plots/q_greedy_paths.png) |
| ![DQN training](plots/dqn_single_training.png) | ![DQN greedy](plots/dqn_single_greedy_paths.png) |

Moving-average window: **50 episodes**. Greedy Q-policy from `(2,0)`: `(2,0) → (2,1) → (2,2) → (2,3) → (2,4)`, **4 steps, 0 invalid moves**, which equals the shortest route from Task 1. DQN found the same route. The DQN success rate dips around env-step 8,000 (≈ 0.46) while ε is still falling and the network is being fitted, then reaches 1.00.

| Measure (single robot, from `(2,0)`) | Random policy (100 episodes) | Greedy Q-policy |
|---|---|---|
| Goal reached | 18 % | yes |
| Steps to goal, if successful | mean 26.9 | 4 |
| Timeouts | 82 % | 0 |
| Invalid moves | mean 9.86 per episode | 0 |

**(a)** After a good route is learned, ε stays at 0.05, so 5 % of training actions are random detours or bumps; this is the main source of the remaining noise. The best possible training return is 9.7 (three −0.1 steps then +10); the last 100 episodes average 9.65. **(b)** No. Training return comes from the ε-greedy behaviour policy on the training start, so it can hide or distort what the greedy policy does; the greedy policy has to be evaluated separately (and from other starts). **(c)** α is how far one update moves Q toward its target (learning speed); ε is the probability of taking a random action (data collection). α changes the estimate, ε changes which experience is gathered.

**Optional — no exploration (ε = 0).** With everything else fixed, a fresh table also learned the 4-step route (seeds 7 and 8; training success 99.8 % overall vs 88.9 % / 90.1 % for ε-greedy, since ε-greedy deliberately takes random actions). It did not fail because Q starts at 0 while almost every reward is negative: a tried action drops below 0, untried actions still look better, and random tie-breaking spreads the first moves. This is an effect of initial values on a tiny deterministic grid, not a general argument against exploration.

## 5. Two-robot specification

**Design questions.** (a) Whether a move is safe depends on where B is, so A's position alone is not a sufficient state. (b) Two concatenated length-25 one-hots → 50 inputs. (c) 5² = **25** joint actions, `j = 5aA + aB`, decoded with `divmod(j, 5)`. (d) A collision-free route (7 joint steps): A moves Right ×4 to `(2,4)`; B goes `Up (1,4) → Left (1,3) → Wait → Down (2,3) → Left ×3` to `(2,0)`. The environment accepts it with return 14.3 (hand: five plain steps −0.5, +4.9 when A arrives, +9.9 when B arrives). (e) There is one door `(2,2)`, so one robot must step aside into a side cell of a room while the other passes.

**Rules.** Both proposals are computed from the same old state; an obstacle/boundary move becomes a stay; a robot already at its goal stays whatever it requests. *Same-cell* collision: equal proposed cells (including entering a waiting robot's cell). *Swap* collision: robots exchange cells. Following into a cell being vacated is allowed. On collision the old positions are kept and the episode terminates.
Reward: `−10` on collision, otherwise `−0.1 − b + 5k + 5I` (b = invalid moves by robots not already at goal, k = newly arrived, I = both at goal). Terminate on collision or both arrived; truncate after 40 joint steps.

**Predictions made before running the environment** (`test_two_robot_env.py`, all matched):

| Old A, B | A | B | Prediction → result |
|---|---|---|---|
| (2,1), (2,3) | right | left | same-cell collision at (2,2), −10, terminate ✔ |
| (2,1), (2,2) | right | left | swap collision, −10, positions kept ✔ |
| (2,1), (2,2) | right | right | no collision (A follows into the vacated cell), −0.1 ✔ |
| (2,1), (2,2) | up | wait | no collision, −0.1 ✔ |

A robot at its goal stays and gets no repeated bonus: after arrival, the next step is −0.1 with `k = 0`; invalid requests by a robot at its goal are not counted; both arriving together gives 14.9, the last robot arriving gives 9.9.

**Main run (seed 7, 60,000 steps), greedy joint steps:**

| t | A action | B action | A pos | B pos | reward |
|---|---|---|---|---|---|
| 0 | – | – | (2,0) | (2,4) | |
| 1 | Right | Up | (2,1) | (1,4) | −0.1 |
| 2 | Right | Up | (2,2) | (0,4) | −0.1 |
| 3 | Right | Left | (2,3) | (0,3) | −0.1 |
| 4 | Right | Up | (2,4) | (0,3) | 3.9 |
| 5 | Left | Down | (2,4) | (1,3) | −0.1 |
| 6 | Left | Down | (2,4) | (2,3) | −0.1 |
| 7 | Down | Left | (2,4) | (2,2) | −0.1 |
| 8 | Up | Left | (2,4) | (2,1) | −0.1 |
| 9 | Up | Left | (2,4) | (2,0) | 9.9 |

(A's actions after step 4 are ignored because A is at its goal. At t = 4, B's "Up" from `(0,3)` is an off-grid move: it acts as a wait but costs −1, which is the single invalid move.)

![Two-robot training](plots/two_robot_training.png)
![Seed 7 trajectories](plots/two_robot_greedy_s7_60000.png)

**(a)** A entered the passage first (at `(2,2)` at t = 2). **(b)** B yielded in the upper part of the right room, at `(0,4)`/`(0,3)`, and came back down after A reached its goal. **(c)** No. Avoiding collisions is not enough: two runs below avoid collisions by waiting until the 40-step timeout and deliver nothing. **(d)** 5³ = 125 joint actions (5ⁿ for n robots), so the output layer grows exponentially.

## 6. Comparison and additional starts

| Measure | Q-table, 1 robot | DQN, 1 robot | DQN, 2 robots |
|---|---|---|---|
| Budget and seed | 1,500 episodes, seed 7 | 12,000 steps, seed 7 | 60,000 steps, seed 7 |
| Success / collision / timeout | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 |
| Steps, if successful | 4 | 4 | 9 (hand route: 7) |
| Invalid moves | 0 | 0 | 1 |

Raw returns are not compared across the one-robot and two-robot tasks because their reward definitions differ. Budgets are also different, so this does not show which method is more sample-efficient.

**Other seeds and budgets (kept, including failures):**

| Run | Default start | Steps | Invalid | A(0,0), B(4,4) |
|---|---|---|---|---|
| seed 7, 60k | success | 9 | 1 | success, 12 steps |
| seed 8, 60k | success | 9 | 0 | **timeout**: both waited at their starts for 40 steps (no collision, no delivery) |
| seed 9, 60k | **timeout** | 40 | 0 | **timeout** |
| seed 9, 120k | success | 8 | 0 | success, 10 steps |

The seed 9, 60k run is a failed run: A stopped in the doorway `(2,2)` and B waited at `(1,4)`, a deadlock with zero collisions. It was not replaced by a planned path. At 60k its training success was still about 40 %. With 120k steps the same seed succeeds; this is a fresh run, not a continuation, because ε decays over 80 % of the budget. Success also varies across seeds, so one seed is weak evidence.

**Additional starts without retraining.** One robot from `(0,0)`: both the Q-table and the DQN succeed in 6 steps with 0 invalid moves (the shortest route, e.g. down, down, then right through the door). This is not guaranteed by training from a single start; it works here because exploration covered the left room. For two robots, only some policies generalize (table above), so a policy trained from one start need not work from another. A repeated deterministic greedy rollout from one start is a single outcome, not independent trials.

## 7. Reflection

1. **Specified before code.** The MDP, reward rules, termination vs truncation, hyper-parameters, the test tables and the two-robot collision and reward rules all come from the handout and were stated in the prompts before any code was generated; Sections 1 and 5 restate them as the design.
2. **Rule changes by the LLM.** None found: the reward, termination/truncation split and target/replay settings matched the specification.
3. **Errors revealed by tests.** None in the environments or updates; the tests (5 + 2 environment cases, 3 TD cases, the DQN loss batch, the two-robot predictions) all passed. The most useful findings were behavioural: the failed seeds, and the deadlock where robots avoid collisions without delivering.
4. **Replay buffer and target network.** Yes: `ReplayBuffer` samples uniform random batches; the target network is a frozen copy, copied from the online net every 250 updates, and used under `torch.no_grad()` in `dqn_loss`.
5. **Functions that can be explained without the LLM.** `step`, `epsilon_greedy`, `td_target`/`q_update`, `dqn_loss`, `ReplayBuffer`, the collision logic in `TwoRobotEnv.step`.
6. **Changes and evidence.** Only cosmetic: test wording, plot labels and legends. Evidence: all tests were re-run after the edits and still pass (outputs in `results/`).

### Optional — connection to RLHF

People would compare pairs of recorded trajectories and mark the preferred one (e.g. fewer close encounters or less waiting). A reward model would be a network `r_φ(trajectory)` trained on those comparisons so that preferred trajectories score higher. The RL agent then optimizes `r_φ` instead of a hand-written reward. Editing the collision penalty by hand is not training a reward model: it is designing the reward directly, with no human comparisons and no learned function.
