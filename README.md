# quantum-circuit-comp-rl

Training an artificial agent to compile a quantum simulation cheaply using PPO and A2C. The environment (`CompileEnv`, see `env.md`) simulates a 6-qubit spin chain for 100 time steps. At each step the agent chooses how to compile that step into gates: a cheap version (few T gates, more error), a precise version (many T gates, less error), or one of three normal-cost versions, plus two free tricks (flipping the sign of the error and adding an S layer that stops leakage). The goal is to keep the simulation close to the ideal one while using as few T gates as possible.

The code trains PPO and A2C (Stable-Baselines3) on 3 training seeds each for 200,000 steps. Once training is completed, the frozen agents are evaluated with deterministic actions against baseline policies (random, greedy, every fixed action, twirling, and cheap/normal mixtures) on 3 evaluation seeds × 10 episodes × both Δ values. The results are printed in the `results/` folder along with a graph of the training process and evaluation returns, and a strip showing what PPO chooses each step. Each trained model is saved to `results/<alg>_seed<seed>/model.zip`.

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

- **Actor** - 11 inputs → 64 tanh → 64 tanh → 20 outputs (one probability per action)
- **Critic** - 11 inputs → 64 tanh → 64 tanh → 1 linear output (state value)
- **No replay buffer or target networks** - both are on-policy, so each batch of 1,600 steps is learned from once (PPO over 10 epochs) and then thrown away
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
**Training (left panel):** Both algorithms start near the random policy at about -1.17. PPO climbs quickly from around 25,000 steps and passes the best fixed action by about 40,000 steps, then keeps improving slowly to about -0.98 by the end. A2C stays flat near random for the first 100,000 steps and only starts improving near the end, finishing around -1.11, still below where PPO was halfway through.

**Evaluation (middle and right panels):** At Δ = 2, PPO is the best policy (-0.957), slightly ahead of greedy. At Δ = 1, the 25% cheap mixture is slightly better than PPO (-1.045 vs -1.061), but PPO is still well ahead of every fixed action. A2C collapsed into always choosing one fixed L1 action on every seed, so it scores the same as the normal compiler (seed 42) or L1 + S (seeds 43, 44).

**What PPO learned (policy strip):** At Δ = 2, PPO uses the cheapest compiler every step and **alternates the flip on and off** each step. Since flipping changes the sign of the error, back-to-back steps mostly cancel each other's error, so it gets low T cost (210 per step) without the error building up. It does this for free, which is why it beats every fixed policy.

**Why A2C did worse**
- **Far fewer gradient steps.** Both got 125 batches of 1,600 steps. A2C takes 1 gradient step per batch (125 total), while PPO reuses each batch for 10 epochs × 25 minibatches (about 31,000 total). A2C's default rollout is only 5 steps per env, so setting n_steps = 200 cut its number of updates by about 40×.
- **Collapsed to one action.** With so few updates, the deterministic A2C policies settled on a single L1 action and never found the flip trick that helped PPO.
- **Still improving.** A2C's training curve was still rising at the end, so it was cut off rather than converged.

**Ways to improve**
- Use A2C's default n_steps (5) so it gets many more updates from the same data
- Train both for more steps, since both curves were still rising
- Hide `err` from the observation, since it needs the ideal simulation that a real quantum computer wouldn't have
- Test on larger chains and other λ values to see if the flip pattern still works
