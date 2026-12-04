# quantum-circuit-comp-rl

Training an artificial agent to compile a quantum simulation cheaply with PPO and A2C. The envirnment (`CompileEnv`) simulates 6-qubit XXZ spin chain for 100 time steps. At each step, the agent chooses to compile gates: cheaply with few T more error, precisely with more T less error, or three normal cost versios, plus two more `free` tricks (Z flips flipping the error sign and S layer adding phases to stop leakage). The goal is to keep the simulation as close as physically accurate while utilizing as little T gates as possible.  

The code trains PPO and A2C with Stable-Baselines3 on 3 training seeds for 200,000 steps each. Once training is completed, agents are frozen and evaluated against multiple baseline policies (random, greedy, fixed actions, twirling, cheap/normal mixtures) on the same 3 evaluation seeds, 10 episodes and Δ values. The `results/` folder contains how each algorithm turned out, along with a graph of the training process and a strip showing what PPO actually chose. 

## To Run

```
uv sync
uv run src/quantum/project4.py
```

`src/quantum/menu.npz` is the precomputed compiled steps which is already included. Has all the physics/quantum work already done so the agent doesn't need to understand any of it, just the results coming from it. 

To rebuild, (which is slow and needs qiskit + gridsynth): `uv run python -m quantum.menu`. To verify the env: `uv run python -m quantum.env`.

## Setup

| | |
|---|---|
| Python | 3.12.3 |
| stable-baselines3 | 2.9.2 |
| torch | 2.15.0 (run on CPU, 1 thread) |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |
| qiskit / scipy | 2.6.3 / 1.18.1 (only needed to rebuild `menu.npz`) |
| Hardware | Intel Core i7-1360P laptop CPU (16 threads), 7.6 GB RAM, Ubuntu on WSL2, no GPU |
| Runtime | about 3-4 min end-to-end |

## Hyperparameters

| lambda | K | total_timesteps | gamma | n_envs | n_steps |
|---|---|---|---|---|---|
| 3.0 | 100 | 200,000 | 0.99 | 8 | 200 |

- **lambda** - weight of the accuracy in reward, sets tradeoff between T gates and error
- **K** - steps per episode, bigger K punishes cheap compiling more
- **total_timesteps** - total steps per run, about 2,000 of 100 steps
- **gamma** - discount factor looking about 100 steps ahead (matches K), agent looks at whole episode
- **n_envs × n_steps** - since PPO/A2C are on-policy, collect fresh batches, learns, and throws away each time. Each batch is 8 environments x 200 steps

Everything else uses the Stable-Baselines3 defaults for PPO and A2C.

## Random Seeds

- Training seeds - 42, 43, 44 (for both PPO and A2C)
- Evaluation seeds - 101, 202, 303 (10 episodes each, for both Δ = 1 and Δ = 2)

## High Level Architecture

Built with Stable-Baselines3 + PyTorch, using the default `MlpPolicy` for both PPO and A2C:

- **Actor** - 11 inputs → 64 tanh → 64 tanh → 20 outputs
- **Critic** - 11 inputs → 64 tanh → 64 tanh → 1 linear output (state value)
- **No replay buffer or target networks** - on-policy, each batch steps is learned once and thrown away
- **Optimizers** - Adam for PPO (learning rate 0.0003), RMSprop for A2C (learning rate 0.0007)

## Evaluation Results

Frozen RL vs baselines on same episodes:

| Policy | Return | T/step | err_mean | Leak % |
|---|---|---|---|---|
| **PPO (3 seeds avg)** | **-1.009** | 233.8 | 0.080 | 1.81 |
| Best mixture (75% L1, 25% cheap) | -1.038 | 279.5 | 0.041 | 1.71 |
| Best fixed (L3 + S) | -1.146 | 282.5 | 0.073 | 0.04 |
| Random | -1.181 | 306.0 | 0.059 | 4.50 |
| Twirl (L1, random flips, S) | -1.226 | 305.0 | 0.075 | 2.08 |
| Greedy | -1.254 | 202.5 | 0.197 | 10.70 |
| A2C (3 seeds) | -1.280 | 305.0 | 0.093 | 12.81 |
| Normal compiler (L1) | -1.375 | 305.0 | 0.125 | 38.35 |

Better than the baselines? **PPO yes, A2C no**

## Results / Graph Explanation
**Training (left panel):** Both started essentially at the same level as random, around -1.17. PPO quickly rose and passses the best fixed action at around 40,000 steps, and improves steadily overtime reaching to -.98. A2C however stays about flat and only becomes better than the best fixed action 250000 steps. It improves quickly towards the end, but still only reaches about -1.11.

**Evaluation (middle and right panels):** Overall, PPO does have the best reward in both Δ levels with low T values. For Δ = 1, the most comparable is `best mixture` as it's actually slightly better, but uses more T gates. For Δ = 2, PPO is the best policy with greedy being the closest. 
 
**What PPO learned (policy strip):** This graph represents what PPO actually chose as the best policy for this round. It chose to use the cheapest compiler every single step and alternate the Z-flip, which flips the sign of the error and mostly cancels the overall error. This gets a low T cost without any additional error building up. It does this for free beating the fixed policy and doesn't even use the S layer. 

**Ways to improve**
- Use more qubits, larger physics model and larger chain to verify results
- Train with more steps, since both curves are still rising at the end
- For A2C, can use actual default parameters to get more updates
- Try with different λ values to see if the patterns are retained or not