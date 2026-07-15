# Reinforcement Learning & Algorithmic Decision Models

This repository contains a portfolio of custom Reinforcement Learning (RL) agents built from scratch to model and solve sequential decision-making problems. The architectures span tabular, neural, and tree-search methodologies, mapped across stochastic and deterministic environments (OpenAI Gym / Gymnasium).

## Core Architectures Implemented
* **Tabular Q-Learning** (Temporal Difference)
* **Deep Q-Networks** (PyTorch Neural Architectures)
* **Monte Carlo Methods** (Episodic Evaluation)
* **Monte Carlo Tree Search** (UCB / MCTS)

---

## 1. Frozen Lake (Tabular Q-Learning)
**Environment:** `FrozenLake-v1` (Stochastic Gridworld)  
**Algorithm:** Q-Learning with $\epsilon$-greedy exploration decay.  

The agent navigates a slippery grid to reach a goal while avoiding holes. Because the ice is slippery, action transitions are highly stochastic, requiring the agent to calculate long-term expected returns using the Bellman Equation:

$$Q(s,a) \leftarrow Q(s,a) + \alpha \left[ R + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]$$

### Visuals & Metrics
<!-- INSERT FROZEN LAKE GIF HERE -->
> *Agent successfully navigating the 4x4 grid after 10,000 training episodes.*
> `![Trained Agent Gameplay](assets/frozen_lake.gif)`

**Logged Data & Graphs:**
* **Exploration vs Exploitation:** $\epsilon$ decayed from $1.0$ to $0.01$ over 10,000 episodes.
* **Win Rate Progression:** Reached optimal stochastic win rate (~75% due to environment randomness).

<!-- INSERT WIN RATE / EPSILON DECAY GRAPH HERE -->
> `![Training Metrics](assets/frozen_lake_metrics.png)`

---

## 2. CartPole (Deep Q-Networks)
**Environment:** `CartPole-v1` (Continuous State Space)  
**Algorithm:** Deep Q-Network (PyTorch) with Experience Replay.  

Because the state space is composed of continuous floating-point values (cart velocity, pole angle), a tabular dictionary cannot be used. A PyTorch-based neural network was developed to approximate Q-values, utilizing an Experience Replay buffer to break the correlation between consecutive state-action pairs.

### Visuals & Metrics
<!-- INSERT CARTPOLE GIF HERE -->
> *The DQN balancing the pole at a perfect 500 reward limit.*
> `![CartPole Balancing](assets/cartpole.gif)`

**Logged Data & Graphs:**
* **Network Architecture:** 3-layer MLP (Input: 4 -> 128 -> 128 -> Output: 2).
* **Moving Average Score:** Reached the maximum score of 500.0 consistently after ~300-400 episodes.
* **Loss Curve:** Huber Loss minimized via Adam Optimizer.

<!-- INSERT REWARD PROGRESSION GRAPH HERE -->
> `![DQN Reward Graph](assets/cartpole_reward.png)`

---

## 3. Blackjack (Monte Carlo Methods)
**Environment:** `Blackjack-v1` (Hidden Information / Episodic)  
**Algorithm:** Monte Carlo Control (First-Visit).  

An episodic reinforcement learning model that derives optimal Blackjack basic strategy without prior knowledge of the rules. The agent plays out full hands stochastically and backpropagates the final reward (+1, -1, 0) to evaluate state-action combinations (Player Sum, Dealer Card, Usable Ace).

### Visuals & Metrics
<!-- INSERT STATE-VALUE HEATMAP OR GAMEPLAY SCREENSHOT HERE -->
> *The agent's learned policy compared against optimal casino basic strategy.*
> `![Blackjack Policy Matrix](assets/blackjack_policy.png)`

**Evaluation Over 10,000 Hands (Zero Exploration):**
* **Win Rate:** ~42.5%
* **Loss Rate:** ~48.5%
* **Draw Rate:** ~9.0%
* **Net Return per Hand:** -0.06 (Aligns with the statistical house edge in basic Blackjack).

---

## 4. Tic-Tac-Toe (Monte Carlo Tree Search)
**Environment:** Custom Deterministic Grid  
**Algorithm:** MCTS / UCT (Upper Confidence bounds applied to Trees).  

A custom-built Tree Search engine mapping the complete 5,478 legal state-space of Tic-Tac-Toe. The algorithm balances exploration of unknown lines and exploitation of proven strategies using the UCB1 formula during the Selection phase:

$$UCB = \frac{W}{N} + c \sqrt{\frac{\ln(N_{\text{parent}})}{N}}$$

### Visuals & Metrics
<!-- INSERT TERMINAL GIF OF AI BLOCKING A HUMAN TRAP -->
> *The AI calculating 2,000 rollouts in real-time to foresee and block a trap.*
> `![MCTS Terminal Gameplay](assets/tictactoe_mcts.gif)`

**Logged Data:**
* **Search Depth:** 2,000 Monte Carlo rollouts per AI turn.
* **Human Win Rate vs AI:** 0.0% (Mathematically optimal play achieved).
* **AI Strategy:** Forces a draw or exploits sub-optimal human moves instantly.

---

## Tech Stack & Libraries
* **Language:** Python
* **Deep Learning:** PyTorch, Torch.nn, Torch.optim
* **Data & Math:** NumPy, Math, Copy
* **Simulation:** OpenAI Gym / Gymnasium