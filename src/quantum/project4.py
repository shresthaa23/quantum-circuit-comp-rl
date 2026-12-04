import os
# tiny 64x64 matrices + tiny networks: multithreaded BLAS/torch is ~1000x SLOWER here (thread overhead),
# so force 1 thread. Must run before numpy / torch are imported.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import time
from pathlib import Path

import torch
torch.set_num_threads(1)
from stable_baselines3 import PPO, A2C
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import load_results
from stable_baselines3.common.results_plotter import ts2xy

from quantum.env import CompileEnv

# hyperparams
LAM = 3.0
K = 100
TOTAL_TIMESTEPS = 200_000
N_ENVS = 8
N_STEPS = 200
GAMMA = 0.99
ALGS = {"PPO": PPO, "A2C": A2C}

EVAL_EPISODES_PER_SEED = 10
DELTA_IDXS = [0, 1]
MIXTURE_PS = np.linspace(0.0, 1.0, 11)
STRIP_DELTA_IDX = 1
TRAIN_SEEDS = [42, 43, 44]
EVAL_SEEDS = [101, 202, 303]

# environment
env = CompileEnv(K=K, lam=LAM, deltas=None)

# variable setups
models = {}
train_times = {}
eval_results = {}
total_time = time.time()

#################### SETUPS ####################
# makes environment for stable baselines
def make_env(lam=LAM, k=K, delta_idx=None):
    env = CompileEnv(K=k, lam=lam, deltas=delta_idx)
    return env

# def to run one eval episode with any policy fn
# info = avg_T_per_step, err_max, err_mean, leak_final
def run_episode(env, policy_fn, seed, delta_idx):
    obs, info = env.reset(seed=seed, options={"delta_idx": delta_idx})
    total, done = 0.0, False
    while not done:
        action = policy_fn(env, obs)
        obs, reward, term, trunc, info = env.step(action)
        total += reward
        done = term or trunc
    return total, info

#################### BASELINE POLICIES ####################
# returns a random action item
def random_policy(env, obs):
    return int(env.np_random.integers(env.A))

# returns action based on one-step lookahead, best immediate reward
def greedy_policy(env, obs):
    # save env state (psi, k, prev_action, leak, err, T_total, err_sum, err_max)
    # for each action: step, record reward, restore state
    # return the action with the best reward
    # should fail from pile-up (hypothesis 1)
    best_a, best_r = 0, -np.inf
    for a in range(env.A):
        psi = env.U[env.d, a] @ env.psi
        z = env._z_expectations(psi)
        err = np.max(np.abs(z - env.z_ref[env.d, env.k + 1]))
        r = -(env.T[env.d, a] / env.T_ref[env.d] + env.lam * err) / env.K
        if r > best_r: best_a, best_r = a, r
    return best_a

# L1, random flips each step (theory answer to pile-up)
def twirl_policy(s):
    # f = random 0/1 each step, action = find_action("L1", f, s)
    # try s = 0 and s = 1
    def policy(env, obs):
        f = int(env.np_random.integers(2))
        return env.find_action("L1", f, s)
    return policy

# returns fixed action each time 
def fixed_policy(action):
    def policy(env, obs):
        return action
    return policy

# returns mixture of actions a vs b with probability p
def mixture_policy(a, b, p):
    def policy(env, obs):
        return a if env.np_random.random() < p else b
    return policy

#################### POLICIES DICTIONARY SETUP ####################
# dictionary of all policies to be ran - adding mixing/fixed below
policies = {
    "random": random_policy,
    "greedy": greedy_policy,
    "twirl s0": twirl_policy(0),
    "twirl s1": twirl_policy(1),
}

# adding all fixed state actions to policies
for a in range(env.A):
    c, f, s = env.decode_action(a)
    policies[f"fixed {c} f{f} s{s}"] = fixed_policy(a)

# adding mixed state actions to policies
cheap = env.find_action("eps3e-2", 0, 1)
normal = env.find_action("L1", 0, 1)
for p in [0.25, 0.5, 0.75]:
    policies[f"mix cheap/L1 p{p}"] = mixture_policy(cheap, normal, p)

#################### REAL POLICY ####################
# actual policy to be evaluated with stable-baslines 
def model_policy(model):
    def policy(env, obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    return policy

#################### TRAINING ####################
for alg in ALGS:
    for seed in TRAIN_SEEDS:
        log_dir = f"results/{alg}_seed{seed}"
        vec_env = make_vec_env(make_env, n_envs=N_ENVS, seed=seed, monitor_dir=log_dir)
        model = ALGS[alg]("MlpPolicy", vec_env, n_steps=N_STEPS, gamma=GAMMA, seed=seed, verbose=0)

        start_time = time.time()
        model.learn(total_timesteps=TOTAL_TIMESTEPS) 
        train_time = time.time() - start_time
        train_times[(alg, seed)] = train_time

        mean_return = np.mean([ep["r"] for ep in model.ep_info_buffer])
        print(f"{alg} seed {seed} done in {train_times[(alg, seed)]:.1f}s | mean return (last 100 episodes): {mean_return:.3f}")

        model.save(f"{log_dir}/model.zip")
        models[(alg, seed)] = model

# adding real policy to policies dictionary
for alg in ALGS:
    for seed in TRAIN_SEEDS:
        policies[f"{alg} seed{seed}"] = model_policy(models[(alg, seed)])


#################### EVALUATION ####################
# evaluating all the policies in the dictionary - theres alot
for name, policy in policies.items():
    eval_results[name] = []
    for seed in EVAL_SEEDS:
        for delta_idx in DELTA_IDXS:
            for episode in range(EVAL_EPISODES_PER_SEED):
                ret, info = run_episode(env, policy, seed + episode, delta_idx)
                eval_results[name].append({**info, "return": ret})

#################### RESULTS ####################
total_time = time.time() - total_time
os.makedirs("results/", exist_ok=True)

# def average one metric over a policy's eval episodes (all of them, or only one Delta)
def avg(episodes, metric, delta_idx=None):
    return np.mean([ep[metric] for ep in episodes if delta_idx is None or ep["delta_idx"] == delta_idx])

# def table of policies: {label: policy name}, best return first
def table(names, delta_idx=None):
    text = f"{'policy':<34}{'return':>9}{'T/step':>9}{'err_max':>9}{'err_mean':>9}{'leak %':>8}\n"
    for label in sorted(names, key=lambda l: -avg(eval_results[names[l]], "return", delta_idx)):
        eps = eval_results[names[label]]
        text += (f"{label:<34}{avg(eps, 'return', delta_idx):9.3f}{avg(eps, 'avg_T_per_step', delta_idx):9.1f}"
                 f"{avg(eps, 'err_max', delta_idx):9.3f}{avg(eps, 'err_mean', delta_idx):9.3f}"
                 f"{100 * avg(eps, 'leak_final', delta_idx):8.2f}\n")
    return text

# pool each algorithm's 3 training seeds into one entry
for alg in ALGS:
    eval_results[f"{alg} (all seeds)"] = [ep for seed in TRAIN_SEEDS for ep in eval_results[f"{alg} seed{seed}"]]

# the few policies worth comparing directly
best_fixed = max([n for n in eval_results if n.startswith("fixed")], key=lambda n: avg(eval_results[n], "return"))
best_mix = max([n for n in eval_results if n.startswith("mix")], key=lambda n: avg(eval_results[n], "return"))
KEY = {
    "PPO": "PPO (all seeds)",
    "A2C": "A2C (all seeds)",
    f"best fixed ({best_fixed})": best_fixed,
    f"best mixture ({best_mix})": best_mix,
    "normal compiler (fixed L1 f0 s0)": "fixed L1 f0 s0",
    "twirl (L1, random flips, S)": "twirl s1",
    "greedy": "greedy",
    "random": "random",
}
n_eval = len(EVAL_SEEDS) * len(DELTA_IDXS) * EVAL_EPISODES_PER_SEED

results = (
    "Evaluation: frozen deterministic agents vs baselines, same episodes for every policy\n"
    f"lambda: {LAM} | K: {K} | gamma: {GAMMA} | n_envs x n_steps: {N_ENVS} x {N_STEPS} | timesteps per run: {TOTAL_TIMESTEPS}\n"
    f"Training seeds: {TRAIN_SEEDS} | Eval seeds: {EVAL_SEEDS} | episodes per policy: {n_eval} (half per Delta)\n"
    f"Total time (training + eval): {total_time:.0f} s\n"
)
for (alg, seed), t in train_times.items():
    results += f"  {alg} seed {seed}: trained in {t:.0f} s\n"
results += (
    "\nreturn = -(T/step / T_ref) - lambda * err_mean   (closer to 0 is better; -1.0 = normal T cost with zero error)\n"
    "Given Delta the env has no randomness, so deterministic policies (fixed, greedy, PPO, A2C) play the\n"
    "same episode every time; only random / twirl / mixture policies change across eval seeds.\n"
)

results += "\nKEY POLICIES (both Deltas)\n" + table(KEY)
for d in DELTA_IDXS:
    results += f"\nKEY POLICIES (Delta = {env.delta_values[d]:.0f})\n" + table(KEY, d)

results += "\nPPO vs others (difference in mean return, + means PPO is better):\n"
for label, name in KEY.items():
    if label != "PPO":
        diff = avg(eval_results["PPO (all seeds)"], "return") - avg(eval_results[name], "return")
        results += f"  vs {label:<34}{diff:+.3f}\n"

results += "\nALL POLICIES (both Deltas)\n" + table({n: n for n in eval_results})

print("\n" + results)
with open("results/results.txt", "w") as f:
    f.write(results)


#################### PLOTTING ####################
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# training progress: return over the last 50 training episodes, averaged over the 3 seeds
window = 50
grid = np.linspace(0, TOTAL_TIMESTEPS, 200)
for alg in ALGS:
    curves = []
    for seed in TRAIN_SEEDS:
        x, y = ts2xy(load_results(f"results/{alg}_seed{seed}"), "timesteps")
        smooth = np.convolve(y, np.ones(window) / window, mode="valid")
        curves.append(np.interp(grid, x[window - 1:], smooth))
    axes[0].plot(grid, np.mean(curves, axis=0), label=f"{alg} (mean of {len(TRAIN_SEEDS)} seeds)")
axes[0].axhline(avg(eval_results[best_fixed], "return"), color="black", linestyle="--", label="best fixed")
axes[0].axhline(avg(eval_results["random"], "return"), color="gray", linestyle=":", label="random")
axes[0].set_xlabel("Training env steps")
axes[0].set_ylabel(f"Return (average of last {window} episodes)")
axes[0].set_title("Training progress")
axes[0].legend()
axes[0].grid(True)

# evaluation: return of the key policies, one panel per Delta (bar label = return and T gates per step)
labels = list(KEY)
for ax, d in zip(axes[1:], DELTA_IDXS):
    returns = [avg(eval_results[KEY[l]], "return", d) for l in labels]
    t_steps = [avg(eval_results[KEY[l]], "avg_T_per_step", d) for l in labels]
    ax.barh(labels, returns, color=["tab:blue" if l in ("PPO", "A2C") else "lightgray" for l in labels])
    for i, (r, t) in enumerate(zip(returns, t_steps)):
        ax.text(r, i, f"{r:.3f} ({t:.0f} T) ", va="center", ha="right", fontsize=8)
    ax.set_xlim(min(returns) * 1.35, 0)
    ax.invert_yaxis()
    ax.set_xlabel("Return (closer to 0 is better)")
    ax.set_title(f"Evaluation, Delta = {env.delta_values[d]:.0f}")
    ax.grid(True, axis="x")
axes[2].set_yticklabels([])

fig.tight_layout()
fig.savefig("results/training_graph.png")
plt.close(fig)

# what PPO learned: its choices in one Delta = 2 episode (best PPO seed)
best_seed = max(TRAIN_SEEDS, key=lambda s: avg(eval_results[f"PPO seed{s}"], "return"))
policy = model_policy(models[("PPO", best_seed)])
obs, info = env.reset(seed=EVAL_SEEDS[0], options={"delta_idx": STRIP_DELTA_IDX})
versions, flips, s_layers, errors = [], [], [], []
done = False
while not done:
    action = policy(env, obs)
    c, f, s = env.actions[action]
    versions.append(c)
    flips.append(f)
    s_layers.append(s)
    obs, reward, term, trunc, info = env.step(action)
    errors.append(info["err"])
    done = term or trunc

steps = np.arange(1, len(versions) + 1)
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
ax1.plot(steps, versions, "o", markersize=4)
ax1.set_yticks(range(env.C), env.c_names)
ax1.set_title(f"What PPO (seed {best_seed}) chooses each step, Delta = {env.delta_values[STRIP_DELTA_IDX]:.0f}")
ax2.step(steps, flips, where="mid", label="flip on")
ax2.step(steps, np.array(s_layers) + 1.5, where="mid", label="S layer on")
ax2.set_yticks([0, 1, 1.5, 2.5], ["flip off", "flip on", "S off", "S on"])
ax2.legend(loc="upper right")
ax3.plot(steps, errors)
ax3.set_xlabel("Trotter step")
ax3.set_ylabel("Error vs ideal")
for ax in (ax1, ax2, ax3):
    ax.grid(True)

fig.tight_layout()
fig.savefig("results/policy_strip.png")
plt.close(fig)
