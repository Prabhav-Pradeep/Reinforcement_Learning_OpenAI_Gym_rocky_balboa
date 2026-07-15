# Reinforcement Learning Sandbox: Q-Learning, Value Iteration, DQN, Monte Carlo & MCTS

This repository documents a series of reinforcement learning experiments spanning tabular
methods, deep function approximation, and search-based planning. It covers four classic
environments/games — **FrozenLake**, **CartPole**, **Blackjack**, and **Tic-Tac-Toe** — and
implements five distinct algorithmic families:

1. Model-Free Tabular Q-Learning (TD control)
2. Model-Based Value Iteration (Dynamic Programming)
3. Deep Q-Networks (DQN) with a target network and experience replay
4. Monte Carlo Control (first-visit / every-visit returns)
5. Monte Carlo Tree Search (MCTS) with UCB1 selection

---

## Table of Contents

- [1. FrozenLake — Tabular Q-Learning](#1-frozenlake--tabular-q-learning)
- [2. FrozenLake — Value Iteration (Model-Based)](#2-frozenlake--value-iteration-model-based)
- [3. Q-Learning vs. Value Iteration — Results Summary](#3-q-learning-vs-value-iteration--results-summary)
- [4. CartPole — Deep Q-Network (DQN)](#4-cartpole--deep-q-network-dqn)
- [5. Blackjack — Monte Carlo Control](#5-blackjack--monte-carlo-control)
- [6. Tic-Tac-Toe — Monte Carlo Tree Search (MCTS)](#6-tic-tac-toe--monte-carlo-tree-search-mcts)
- [7. Engineering Lessons Learned](#7-engineering-lessons-learned)
- [8. Repository Structure](#8-repository-structure)

---

## 1. FrozenLake — Tabular Q-Learning

**Environment:** `FrozenLake-v1` (4x4 grid, 16 states, 4 actions: Left / Down / Right / Up).
Tested under two physics modes:
- **Deterministic** (`is_slippery=False`) — the action taken always executes exactly.
- **Stochastic** (`is_slippery=True`) — the action taken only succeeds a fraction of the
  time; the agent can slide in unintended directions.

### Algorithm: Q-Learning (off-policy Temporal-Difference control)

Q-Learning learns the action-value function `Q(s, a)` directly from experience, without ever
building an explicit model of the environment's transition dynamics. The core update rule
(the Bellman equation applied incrementally) is:

```
Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') - Q(s, a) ]
```

Where:
- `alpha` — learning rate, controls how much each new experience overwrites the old estimate
- `gamma` — discount factor, controls how much future reward is valued vs. immediate reward
- `r` — reward received after taking action `a` in state `s`
- `s'` — the resulting next state
- `max_a' Q(s', a')` — the greedy estimate of the best possible future value from `s'`
- The bracketed term `[ r + gamma * max_a' Q(s', a') - Q(s, a) ]` is the **TD error** —
  the difference between what we predicted and what we now believe to be true

### Exploration Strategy: Epsilon-Greedy with Exponential Decay

```
epsilon = min_epsilon + (max_epsilon - min_epsilon) * exp(-decay_rate * episode)
```

Early in training, `epsilon` is high (close to 1.0) so the agent explores randomly. As
episodes progress, `epsilon` decays toward `min_epsilon`, shifting behavior toward
exploitation of the learned Q-table.

### Hyperparameters Used

| Environment | Episodes | Alpha | Gamma | Decay Rate |
|---|---|---|---|---|
| Deterministic | 10,000 | 0.5 | 0.95 | 0.0005 |
| Stochastic (slippery) | 15,000 | 0.1 | 0.95 | 0.0005 |

> Note: a lower `alpha` (0.1) was used for the slippery environment because stochastic
> transitions are noisier — a high learning rate would cause the Q-table to overreact to
> single unlucky/lucky slides rather than converging on the true expected value.

### Results

| Metric | Deterministic | Stochastic |
|---|---|---|
| Win Rate (100 eval episodes) | 100% | 61-65% |

![FrozenLake Deterministic Policy Placeholder](placeholder-frozenlake-deterministic-policy.png)
![FrozenLake Stochastic Policy Placeholder](placeholder-frozenlake-stochastic-policy.png)

---

## 2. FrozenLake — Value Iteration (Model-Based)

Unlike Q-Learning, Value Iteration assumes **full access to the environment's transition
model** `P(s'|s,a)` — i.e., it knows the exact probabilities of ending up in each next state
for every action, without needing to sample the environment through trial and error.

### Algorithm: Value Iteration

Value Iteration repeatedly applies the **Bellman Optimality Equation** to every state until
the value function converges:

```
V(s) <- max_a  sum_{s', r} p(s', r | s, a) * [ r + gamma * V(s') ]
```

The loop terminates when the largest change in any state's value (`delta`) drops below a
small threshold `theta`:

```
delta = max(delta, |v_old - V(s)|)
until delta < theta
```

Once `V(s)` has converged, the optimal deterministic policy is extracted directly:

```
pi(s) = argmax_a  sum_{s', r} p(s', r | s, a) * [ r + gamma * V(s') ]
```

### Hyperparameters Used

| Parameter | Value |
|---|---|
| Gamma | 0.99 |
| Theta (convergence threshold) | 1e-8 |

### Results

| Metric | Stochastic | Deterministic |
|---|---|---|
| Win Rate | 78-86% | 100% |

![Value Iteration Policy Grid Placeholder](images/grid.png)

---

## 3. Q-Learning vs. Value Iteration — Results Summary

| Algorithm | Environment Physics | Expected Win Rate | Observed Win Rate |
|---|---|---|---|
| Q-Learning (Model-Free) | Deterministic (No Slip) | 100% | 100% |
| Q-Learning (Model-Free) | Stochastic (Slippery) | 74% – 78% | 61% – 73% |
| Value Iteration (Model-Based) | Stochastic (Slippery) | 80% – 82% | 78% – 86% |
| Value Iteration (Model-Based) | Deterministic (No Slip) | 100% | 100% |

**Takeaway:** Value Iteration consistently outperforms Q-Learning on the slippery
(stochastic) environment. This makes sense — Value Iteration computes the *exact* optimal
policy using the true transition probabilities, while Q-Learning has to *estimate* those
dynamics purely from sampled experience, and is therefore more sensitive to the amount of
training and the specific trajectories it happened to sample.

---

## 4. CartPole — Deep Q-Network (DQN)

**Environment:** `CartPole-v1` — a continuous 4-dimensional state space (cart position, cart
velocity, pole angle, pole angular velocity), 2 discrete actions (push left / push right).
Because the state space is continuous, a tabular Q-table is infeasible — this is where a
neural network function approximator (DQN) is required.

### Network Architecture

A simple fully-connected network mapping the 4-dimensional state to 2 Q-values:

```
Input (4) -> Linear(64) -> ReLU -> Linear(64) -> ReLU -> Linear(2) -> Q-values [Q_left, Q_right]
```

No activation function on the output layer, since Q-values are unbounded real numbers (not
probabilities).

### Core DQN Components

**1. Experience Replay Buffer** — stores past transitions `(s, a, r, s', done)` in a
fixed-capacity deque and samples random mini-batches for training. This breaks the
correlation between consecutive experiences that would otherwise destabilize training.

**2. Target Network** — a second, slowly-updated copy of the Q-network used *only* to
compute the Bellman target. This prevents the "moving target" problem where the network
would otherwise be chasing a target that shifts every single gradient step.

**3. Bellman Target with Target Network:**

```
y = r + gamma * max_a' Q_target(s', a') * (1 - done)
```

**4. Loss Function (Mean Squared Error / TD error squared):**

```
L = MSE( Q_policy(s, a), y )
```

**5. Epsilon-Greedy exploration**, decaying multiplicatively each episode:

```
epsilon = max(epsilon_min, epsilon * epsilon_decay)
```

### Hyperparameters Used

| Parameter | Value |
|---|---|
| Learning rate | 0.0001 |
| Gamma | 0.99 |
| Replay buffer capacity | 10,000 |
| Batch size | 64 |
| Target network update frequency | every 10 episodes |
| Epsilon decay | 0.995 (multiplicative, per episode) |
| Episodes (initial run) | 500 |
| Episodes (extended run) | 1,000 |

### Best-Checkpoint Tracking

Because DQN training is known to be unstable — a policy can reach a strong local optimum and
then degrade due to overestimation bias and replay-buffer distribution shift — the training
loop tracks the **best 20-episode moving average** achieved at any point during training, and
restores those weights at the end rather than keeping whatever the final episode happened to
produce.

### Training Curves

**Run 1 — 500 episodes:**
Peaked around a ~350 moving average (episodes 260–410) before declining to ~190 by
episode 500 — evidence of the network drifting off its own optimum in later episodes.

![CartPole Training Curve — 500 Episodes Placeholder](images/500.png)

**Run 2 — 1,000 episodes, faster epsilon decay:**
Best 20-episode moving average reached **429.10**, with the curve still trending upward at
the end of training (raw scores spiking toward 450–500 in the final ~50 episodes) — indicating
convergence was in progress but not yet complete within the episode budget.

### Internal Q-Value Traces

To sanity-check *what the network believes*, not just what it scores, Q-values for both
actions were logged frame-by-frame during a single greedy evaluation episode.

- A **converged / confident** policy shows Q-values in the 70s–90s range (consistent with
  expecting to survive close to the max 500 steps under `gamma=0.99`), with clear, sharp
  separation between the two actions whenever the pole tips off-center.
- A **collapsed / degenerate** policy shows both actions' Q-values nearly identical and
  smoothly decaying — the network has stopped discriminating between actions and is just
  predicting "expected steps remaining" regardless of what it does.
- A **converging-but-imperfect** policy (seen in the intermediate runs here) shows clean
  separation between actions but a lower absolute Q-value magnitude — consistent with the
  network expecting a shorter survival horizon than an optimal policy would.

![Q-Value Trace — Converged Policy Placeholder](images/150.png)
### Final Evaluation (5 greedy episodes, best checkpoint)

| Episode | Score |
|---|---|
| 1 | 347 |
| 2 | 254 |
| 3 | 246 |
| 4 | 262 |
| 5 | 500 |

### Recorded Gameplay

![CartPole Champion GIF Placeholder](cartpole-champion.gif)

---

## 5. Blackjack — Monte Carlo Control

**Environment:** `Blackjack-v1` (`sab=True`, following exact Sutton & Barto rules). State
space: `(player_hand_sum, dealer_visible_card, usable_ace)`. Actions: `0 = Stand`, `1 = Hit`.

### Algorithm: First-Visit Monte Carlo Control

Unlike TD methods (Q-Learning, DQN) which bootstrap off the *next* state's estimated value,
Monte Carlo methods wait until an **entire episode finishes**, then update every state-action
pair visited using the **actual observed return** from that point onward:

```
G_t = R_{t+1} + R_{t+2} + ... + R_T        (cumulative return from time t to episode end)

Q(s, a) <- Q(s, a) + alpha * ( G - Q(s, a) )
```

The update is applied by walking backward through the episode history, accumulating `G`
step by step:

```
for (state, action, reward) in reversed(episode_history):
    G = reward + G
    Q[state][action] += alpha * (G - Q[state][action])
```

Because Blackjack has no discounting within a hand (`gamma` is implicitly 1 — a hand either
ends in a win, loss, or draw with no intermediate delayed reward), `G` is a simple
accumulated sum rather than a discounted one.

### Hyperparameters Used

| Parameter | Value |
|---|---|
| Episodes (hands) | 500,000 |
| Alpha | 0.015 |
| Epsilon (initial) | 1.0 |
| Epsilon decay | 0.99999 (multiplicative, per hand) |
| Epsilon minimum | 0.05 |

### Results (10,000 evaluation hands)

| Metric | Value |
|---|---|
| Win Rate | 42.89% – 43.47% |
| Loss Rate | 47.27% – 48.24% |
| Draw Rate | 8.87% – 9.26% |
| Net Return per Hand | −0.038 to −0.053 |

**Context:** a small negative expected value per hand is consistent with the known
mathematical reality of Blackjack — even under optimal "basic strategy" play, the house edge
means a slightly negative long-run return is expected, not a sign of a broken agent.

---

## 6. Tic-Tac-Toe — Monte Carlo Tree Search (MCTS)

**Environment:** custom `TicTacToeState` implementation (9-cell board, 2 players).

### Algorithm: MCTS with UCB1 Selection

MCTS builds a search tree incrementally through repeated simulations, balancing exploration
of untried moves against exploitation of moves already known to perform well. Each iteration
consists of four phases:

**1. Selection** — descend the tree using the UCB1 formula until reaching a node that is not
fully expanded or is terminal:

```
UCB1(child) = (wins / visits) + c * sqrt( ln(parent_visits) / visits )
```

Where the first term is the exploitation value (win rate) and the second term is the
exploration bonus (`c = 1.414 ≈ sqrt(2)`, the standard theoretical constant for balancing
regret in bandit problems). Unvisited children are always selected first (infinite UCB
value in the limit).

**2. Expansion** — add one new child node representing an untried legal move.

**3. Simulation (Rollout)** — play out the rest of the game using uniformly random moves from
the newly expanded node until a terminal state is reached.

**4. Backpropagation** — propagate the simulation's result back up the tree, incrementing
`visits` for every node on the path, and `wins` for nodes where the result favored that
node's parent to move.

### Hyperparameters Used

| Parameter | Value |
|---|---|
| Iterations per move | 2,000 |
| Exploration constant (c) | 1.414 |

### Final Move Selection

Once search budget is exhausted, the engine selects the child with the highest *pure*
exploitation value (`c_param = 0.0`, disabling the exploration bonus) — since by this point,
the goal is to act optimally rather than continue gathering information.

---

## 7. Engineering Lessons Learned

A significant debugging exercise during this project involved diagnosing why **identical
training code produced wildly different results between runs** on the CartPole DQN. Root
cause and fixes, documented here since it's broadly applicable to any notebook-based RL
workflow:

### The Bug: Stale State Across Notebook Reruns

The network (`policy_net`), target network (`target_net`), optimizer, and replay buffer
(`memory`) were originally instantiated in earlier cells, separate from the training loop
cell. Re-running the training cell alone (without restarting the kernel) reset `epsilon`
back to 1.0 but reused the *already-trained* network and *already-full* replay buffer. This
meant:

1. A converged (or near-converged) policy would be flooded with fresh, mostly-random
   transitions (epsilon = 1.0).
2. Gradient descent would then run on top of the existing weights using these noisy targets.
3. This actively degrades a good policy rather than training a fresh one — a form of
   catastrophic forgetting induced entirely by execution order, not by the algorithm itself.

**Fix:** instantiate `policy_net`, `target_net`, `optimizer`, and `memory` *inside* the
training cell itself, so every run starts from a guaranteed-clean slate.

### Additional Robustness Fixes Applied

- **Seeding** (`random`, `numpy`, `torch`, and the environment's `reset`/`action_space`) —
  ensures reproducible runs for fair before/after comparison of hyperparameter changes.
- **Best-checkpoint tracking** — the training loop now tracks the best 20-episode moving
  average seen at any point and restores those weights at the end, protecting the final
  deliverable from DQN's known tendency to wander off a good policy late in training.

---

## 8. Repository Structure

```
.
├── RL.ipynb                     # Main notebook — all experiments
├── cartpole_dqn_weights.pth     # Saved DQN weights (best checkpoint)
├── cartpole_champion.gif        # Recorded evaluation episode
├── README.md                    # This file
└── /images                      # Placeholder folder — add exported plots here
```

---

## Environments & Libraries Used

- [Gymnasium](https://gymnasium.farama.org/) — `FrozenLake-v1`, `CartPole-v1`, `Blackjack-v1`
- PyTorch — DQN network, training loop, optimizer
- NumPy — tabular Q-tables, Value Iteration
- Matplotlib — training curves, Q-value traces, policy grid visualization
- Pandas / tabulate — results summary tables