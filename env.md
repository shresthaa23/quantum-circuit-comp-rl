# Environment

| | |
|---|---|
| Action Space | `Discrete(20)` |
| Observation Space | `Box(0, [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2], (11,), float32)` |
| import | `from quantum.env import CompileEnv` |

## Description

A quantum simulation is run as K small time steps. Each step has to be **compiled** into gates a quantum computer can actually run. Precise compiling costs a lot of **T gates** (the expensive gate). Cheap compiling saves T gates but adds a small error, and that error **builds up** over the steps.

At each step the agent picks how to compile that step. The goal is to keep the simulation accurate while using as few T gates as possible.

The simulation is a 6-qubit XXZ spin chain with Δ ∈ {1, 2}, starting from `|111000⟩`, with time step dt = 0.1. Each compiled step is precomputed as a 64×64 matrix, so the env is plain numpy and runs fast.

## Action Space

The action is an integer in `{0, ..., 19}` that encodes three choices, `a = 4c + 2f + s`:

| Choice | Values | Meaning |
|---|---|---|
| `c` | 0–4 | Which compiled version of the step (sets the T cost) |
| `f` | 0, 1 | Flip the sign of the compile error. Costs 0 T |
| `s` | 0, 1 | Add an S gate on every qubit after the step. Stops the error from leaking into impossible states. Costs 0 T |

| c | Name | Precision ε | T per step (Δ=1 / Δ=2) | Note |
|---|---|---|---|---|
| 0 | `eps3e-2` | 0.03 | 195 / 210 | Cheap |
| 1 | `eps3e-3` | 0.003 | 420 / 395 | Precise |
| 2 | `L1` | 0.01 | 300 / 310 | The normal compiler |
| 3 | `L2` | 0.0085 | 330 / 330 | Same cost as L1, different error |
| 4 | `L3` | 0.0139 | 285 / 280 | Same cost as L1, different error |

T cost depends only on `c` and Δ, not on `f` or `s`. Use `env.decode_action(a)` and `env.find_action(name, f, s)` to convert between the integer and the triple.

## Observation Space

The observation is a `ndarray` with shape `(11,)`:

| Num | Observation | Min | Max |
|---|---|---|---|
| 0 | Progress k / K | 0 | 1 |
| 1 | Δ / 2 | 0.5 | 1 |
| 2–6 | Previous `c` (one-hot) | 0 | 1 |
| 7 | Previous `f` | 0 | 1 |
| 8 | Previous `s` | 0 | 1 |
| 9 | `leak` - probability the state left the valid (three 1s) states | 0 | 1 |
| 10 | `err` - max difference from the ideal simulation | 0 | 2 |

Slots 2–8 are 0 right after `reset`.

## Rewards

```
r = -(1/K) * (T / T_ref + λ * err)
```

- `T` is the T gates used this step and `T_ref` is the T cost of a normal L1 step (300 or 310).
- `λ` is the price of accuracy (default 3).
- Closer to 0 is better. A normal L1 episode with zero error would return -1.0.

## Starting State

Δ is picked at random from {1, 2}. The state starts at `|111000⟩`, so `leak = err = 0`.

## Episode End

- Termination: after K steps (default 100).
- Truncation: never.

## Arguments

```python
from quantum.env import CompileEnv

env = CompileEnv(K=100, lam=3.0, deltas=None, render_mode=None)
obs, info = env.reset(seed=0)
```

| Argument | Default | Meaning |
|---|---|---|
| `K` | 100 | Steps per episode (max 200) |
| `lam` | 3.0 | λ, the price of accuracy |
| `deltas` | `None` | `None` = random Δ each episode, `0` = Δ 1, `1` = Δ 2 |
| `render_mode` | `None` | `"human"` prints one line per step |

`reset(options={"delta_idx": i})` forces Δ for one episode.

## Info

| Key | Meaning |
|---|---|
| `delta_idx`, `k`, `T`, `err`, `leak` | Every step |
| `T_total`, `avg_T_per_step`, `err_max`, `err_mean`, `leak_final` | Last step only |
