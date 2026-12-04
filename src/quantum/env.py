"""
CompileEnv: a Gymnasium env for choosing how to compile each step of a
quantum simulation. This is the project's "CartPole-v1".

The physics (simulate a 6-qubit XXZ spin chain for K time steps) is already
baked into menu.npz by menu.py. Each "compiled version" of one time step is
just a 64x64 matrix U, so the env is pure numpy, no qiskit.

How it maps to a normal Gymnasium env:
  state       the 64-number quantum state psi (hidden from the agent)
  observation [k/K, Delta/2, previous action (one-hot c, f, s), leak, err]
              -> progress, which chain, what we did last, how bad things are
  action      one integer a in Discrete(A), meaning a triple (c, f, s):
                c = which compiled version (cheap / precise / lottery L1-L3)
                f = flip the sign of the rotations (0 T, flips the error sign)
                s = add an S gate on every qubit after the step (0 T, protects)
  transition  psi <- U[d, a] @ psi   (d = which Delta this episode)
  reward      -(1/K) * (T gates this step / T_ref  +  lam * err)
              -> pay for T gates, pay lam for being wrong
  episode     reset to the domain wall |111000>, run exactly K steps, done.

See 0-breakdown.md section 4 for the design.
"""
import os
# tiny 64x64 matrices + tiny networks: multithreaded BLAS/torch is ~1000x SLOWER here (thread overhead),
# so force 1 thread. Must run before numpy / torch are imported.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np

MENU_PATH = Path(__file__).with_name("menu.npz")


class CompileEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, menu_path=MENU_PATH, K=100, lam=3.0, deltas=None, render_mode=None):
        """
        menu_path   path to menu.npz (made by menu.py)
        K           steps per episode (100 for training, 200 for the 4.8 check)
        lam         price of accuracy in the reward
        deltas      None = random Delta each episode, or an int Delta index to fix it (for eval)
        render_mode None or "human" (prints one line per step)
        """
        super().__init__()

        # load the menu
        m = np.load(menu_path, allow_pickle=False)
        self.n = int(m["n"])
        self.dt = float(m["dt"])
        self.K_max = int(m["K_max"])
        self.delta_values = m["deltas"]                  # Shapes: (2,)
        self.actions = m["actions"]                      # Shapes: (A, 3) rows (c, f, s)
        self.c_names = [str(c) for c in m["c_names"]]    # length C
        self.U = m["U"]                                  # Shapes: (2, A, 64, 64) complex
        self.T = m["T"]                                  # Shapes: (2, A) int
        self.T_ref = m["T_ref"]                          # Shapes: (2,)
        self.z_ref = m["z_ref"]                          # Shapes: (2, K_max+1, n)
        self.psi0 = m["psi0"]                            # Shapes: (64,) complex
        self.sector = m["sector"]                        # Shapes: (64,) bool

        self.A = len(self.actions)
        self.C = len(self.c_names)
        self.dim = 2 ** self.n

        assert K <= self.K_max, f"K={K} but menu only has a reference up to K_max={self.K_max}"
        self.K = K
        self.lam = lam
        self.fixed_delta = deltas
        self.render_mode = render_mode

        # Z eigenvalue table: zsign[i, j] = +1 if qubit j is 0 in basis state i, else -1
        # qubit 0 = LEAST significant bit of i (qiskit convention, same as menu.py),
        # so |111000> (qubits 0,1,2 = 1) = index 0b000111 = 7.
        # !! this ordering must match menu.py (psi0, sector and z_ref all depend on it) !!
        idx = np.arange(self.dim)
        bits = (idx[:, None] >> np.arange(self.n)[None, :]) & 1   # bit j of i = qubit j
        self.zsign = (1 - 2 * bits).astype(np.float64)   # Shapes: (64, n)

        # spaces
        self.action_space = spaces.Discrete(self.A)
        # obs = [k/K, Delta/2, onehot(c_prev) (C), f_prev, s_prev, leak, err]
        self.obs_dim = 2 + self.C + 4
        low = np.zeros(self.obs_dim, dtype=np.float32)
        high = np.ones(self.obs_dim, dtype=np.float32)
        high[-1] = 2.0                                   # err = |z - z_ref| can be up to 2
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

        # episode state (filled in by reset)
        self.d = 0             # Delta index this episode
        self.psi = None        # current state, Shapes: (64,)
        self.k = 0             # steps taken so far
        self.prev_action = None
        self.leak = 0.0
        self.err = 0.0
        self.T_total = 0
        self.err_sum = 0.0
        self.err_max = 0.0

    # ------------------------------------------------------------------ helpers

    def decode_action(self, a):
        """Action int -> (c_name, f, s), e.g. 7 -> ("eps3e-3", 1, 1)."""
        c, f, s = self.actions[int(a)]
        return self.c_names[int(c)], int(f), int(s)

    def find_action(self, c_name, f, s):
        """Reverse of decode_action: (c_name, f, s) -> action int."""
        c = self.c_names.index(c_name)
        hits = np.where((self.actions == [c, f, s]).all(axis=1))[0]
        assert len(hits) == 1, f"no unique action for {(c_name, f, s)}"
        return int(hits[0])

    def _z_expectations(self, psi):
        """<Z_j> for each qubit j. Shapes: psi (64,) -> (n,)"""
        probs = np.abs(psi) ** 2         # (64,)
        return probs @ self.zsign        # (64,) @ (64, n) -> (n,)

    def _leakage(self, psi):
        """Probability of being outside the 3-ones sector (physically impossible states).
        Shapes: psi (64,) -> float in [0, 1]
        """
        p_in = np.sum(np.abs(psi[self.sector]) ** 2)        # prob. of exactly 3 ones
        return float(np.clip(1.0 - p_in, 0.0, 1.0))         # clip float rounding

    def _obs(self):
        """Build the observation vector. Shapes: -> (2 + C + 4,) float32"""
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        obs[0] = self.k / self.K                          # progress, 0 -> 1
        obs[1] = self.delta_values[self.d] / 2.0          # Delta = 1 or 2 -> 0.5 or 1.0

        # previous action: all zeros if there is none yet (right after reset)
        if self.prev_action is not None:
            c, f, s = self.actions[self.prev_action]
            obs[2 + c] = 1.0                              # one-hot compile version
            obs[2 + self.C] = f                           # flips on/off
            obs[2 + self.C + 1] = s                       # S layer on/off

        obs[-2] = self.leak                               # current damage
        obs[-1] = min(self.err, 2.0)
        return obs

    def _info(self, t_step=0, err=0.0, leak=0.0):
        """Info dict. Per-step numbers always; episode summary once k == K."""
        info = {"delta_idx": self.d, "k": self.k, "T": t_step, "err": err, "leak": leak}
        if self.k == self.K:
            info["T_total"] = self.T_total
            info["avg_T_per_step"] = self.T_total / self.K
            info["err_max"] = self.err_max
            info["err_mean"] = self.err_sum / self.K
            info["leak_final"] = leak
        return info

    # ------------------------------------------------------------------ gym API

    def reset(self, seed=None, options=None):
        """Start a new episode: pick Delta, go back to the domain wall, k = 0.
        options={"delta_idx": i} forces Delta index i for this one episode.
        Returns (obs, info).
        """
        super().reset(seed=seed)   # seeds self.np_random

        # 1. pick Delta index (priority: options > fixed in __init__ > random)
        if options is not None and "delta_idx" in options:
            self.d = int(options["delta_idx"])
        elif self.fixed_delta is not None:
            self.d = int(self.fixed_delta)
        else:
            self.d = int(self.np_random.integers(len(self.delta_values)))   # seeded rng

        # 2. back to the start state (copy so the menu is never modified)
        self.psi = self.psi0.copy()
        self.k = 0
        self.prev_action = None

        # 3. zero the damage and the accumulators
        # (psi0 is inside the sector and equals the reference at k=0, so both start at 0)
        self.leak = 0.0
        self.err = 0.0
        self.T_total = 0
        self.err_sum = 0.0
        self.err_max = 0.0

        return self._obs(), self._info()

    def step(self, action):
        """Apply one compiled time step. Returns (obs, reward, terminated, truncated, info)."""
        a = int(action)
        d = self.d

        # 1. state update: one 64x64 matrix times the state
        self.psi = self.U[d, a] @ self.psi          # (64, 64) @ (64,) -> (64,)
        self.k += 1                                 # z_ref[d, self.k] is now the matching ideal

        # 2. measure the damage
        leak = self._leakage(self.psi)
        z = self._z_expectations(self.psi)                           # (n,)
        err = float(np.max(np.abs(z - self.z_ref[d, self.k])))      # worst site, in [0, 2]

        # 3. reward: T cost scaled so a normal step ~ 1, plus lam * error, all over K
        t_step = int(self.T[d, a])
        reward = -(1.0 / self.K) * (t_step / self.T_ref[d] + self.lam * err)

        # 4. bookkeeping for obs and the episode summary
        self.T_total += t_step
        self.err_sum += err
        self.err_max = max(self.err_max, err)
        self.leak, self.err = leak, err
        self.prev_action = a

        # 5. end of episode: fixed length, no failure state
        terminated = self.k == self.K
        truncated = False

        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, truncated, self._info(t_step, err, leak)

    def render(self):
        """Print one line: step, action, damage."""
        c, f, s = self.decode_action(self.prev_action) if self.prev_action is not None else ("-", 0, 0)
        print(f"k={self.k:3d}  Δ={self.delta_values[self.d]:.0f}  a=({c}, f={f}, s={s})  "
              f"leak={self.leak:.4f}  err={self.err:.4f}")


# ---------------------------------------------------------------------- reuse

def run_fixed(env, action, delta_idx):
    """Play one whole episode with the same action every step (a fixed baseline).
    Returns (episode_return, final_info). Reused by the baselines / eval script.
    """
    obs, info = env.reset(options={"delta_idx": delta_idx})
    ret = 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        obs, r, terminated, truncated, info = env.step(action)
        ret += r
    # the last info has T_total, avg_T_per_step, err_max, err_mean, leak_final
    return ret, info


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    # (1) gymnasium's own sanity check: spaces, dtypes, reset/step signatures, seeding
    env = CompileEnv()
    check_env(env)
    print("check_env: ok")
    print(f"A={env.A} actions, C={env.C} compile versions {env.c_names}, obs dim={env.obs_dim}")

    # (2) section 4.8 correctness check: must match mini_e_verify Part 4 before training
    #     n=6, Delta=2, eps=1e-2 (= L1), dt=0.1, t=20 -> K=200
    print("\n4.8 check (K=200, Δ=2, L1, no flips):")
    check = CompileEnv(K=200, deltas=1)
    expected = {0: (310, 87.46, 0.925), 1: (310, 0.05, 0.141)}   # s -> (T/step, leak %, errmax)
    print(f"{'method':<8} {'T/step':>8} {'leak %':>9} {'errmax':>8}   expected")
    for s in (0, 1):
        a = check.find_action("L1", 0, s)
        _, info = run_fixed(check, a, delta_idx=1)
        eT, eleak, eerr = expected[s]
        name = "S" if s else "no S"
        print(f"{name:<8} {info['avg_T_per_step']:8.1f} {100 * info['leak_final']:8.2f}% "
              f"{info['err_max']:8.3f}   {eT}, {eleak:.2f}%, {eerr:.3f}")

    # (3) random policy: the floor every learned policy has to beat
    print("\nrandom policy (K=100, both Δ):")
    rng_env = CompileEnv()
    obs, info = rng_env.reset(seed=0)
    rng_env.action_space.seed(0)
    ret, done = 0.0, False
    while not done:
        obs, r, terminated, truncated, info = rng_env.step(rng_env.action_space.sample())
        ret += r
        done = terminated or truncated
    print(f"Δ={rng_env.delta_values[info['delta_idx']]:.0f}  return={ret:.3f}  "
          f"avg T/step={info['avg_T_per_step']:.1f}  err_max={info['err_max']:.3f}  "
          f"leak_final={100 * info['leak_final']:.2f}%")
