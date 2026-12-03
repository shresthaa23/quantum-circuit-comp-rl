"""menu.py: one-time setup. Precompute every quantum object the RL env needs.

Run once (needs qiskit + scipy):   uv run python -m quantum.menu
Writes:                             src/quantum/menu.npz  (next to this file)

After this, env.py is plain numpy: one 64x64 matrix multiply per env step.

What it produces (the "menu"):
  - For each chain (Delta = 1 or 2) and each of the 20 actions (c, f, s):
      U[d, a]  the 64x64 matrix of ONE compiled Trotter step
      T[d, a]  how many T gates that step costs
  - z_ref: the ideal <Z_j> trajectory from the UNCOMPILED Trotter step
    (exact bond unitaries), so env error = compile error only.
  - psi0 (domain wall), sector mask, T_ref (cost of a normal eps = 1e-2 step).

Pipeline in plain words:
  1. A "bond" is exp(-i dt (XX + YY + Delta ZZ)) on two neighbors.
     Exactly, this is rxx(2dt) . ryy(2dt) . rzz(2 Delta dt) (they commute).
  2. Compiled bond: each of those 3 rotations = CNOT . rz(angle) . CNOT
     (plus basis changes). Clifford+T can't do rz exactly, so gridsynth
     approximates rz(angle) to accuracy eps; that costs T gates.
     Knob c picks eps (or a "lottery" approximant near eps = 1e-2).
     Knob f sandwiches each rz as Z.rz.Z: same ideal gate, 0 T, but the
     sign of the small error flips.
  3. One Trotter step = even bonds (0,1),(2,3),(4,5), then odd (1,2),(3,4).
     Knob s adds S = diag(1, i) on every qubit after the step (0 T).
  4. Multiply it all into one 64x64 matrix per (Delta, action) and save.

Code adapted from mini_e/mini_e.py (rot, direct_bond, S layer, flips) and
mini_e_verify.py (numpy conventions). mini_e itself is NOT imported (it needs
research-repo modules); mini_c's rz_seq is replaced by qiskit's gridsynth_rz.

QUBIT ORDERING (used everywhere in this file, and by env.py):
  qiskit little-endian. Basis index x = sum_j bit_j * 2**j, so
  qubit 0 = LEAST significant bit. This is what qiskit's Operator(qc).data
  uses, and what mini_e / mini_e_verify use, so the 4x4 bond matrices drop
  in with no reordering. A 4x4 bond on qubits (a, b) has index bit_a + 2*bit_b.
  The domain wall "|111000>" is written q0 q1 ... q5, i.e. qubits 0,1,2 = 1,
  which is basis index 0b000111 = 7.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis import gridsynth_rz

# ---------- config ----------

N = 6                      # qubits in the chain
DT = 0.1                   # Trotter time step
K_MAX = 200                # reference length (t = 20 check); training uses K = 100
DELTAS = (1.0, 2.0)        # ZZ strength, one chain per value
OUT = Path(__file__).parent / "menu.npz"

# Bonds in Trotter order: even layer first, then odd layer.
EVEN_BONDS = [(i, i + 1) for i in range(0, N - 1, 2)]   # (0,1),(2,3),(4,5)
ODD_BONDS = [(i, i + 1) for i in range(1, N - 1, 2)]    # (1,2),(3,4)
BONDS = EVEN_BONDS + ODD_BONDS

# Compile versions (knob c). Value = gridsynth eps used for all 3 rotations.
# L2/L3 come from pick_lottery(); these defaults are a fallback.
C_NAMES = ["eps3e-2", "eps3e-3", "L1", "L2", "L3"]
LOTTERY_CANDIDATES = (0.006, 0.0085, 0.0098, 0.0121, 0.013, 0.0139, 0.016)
# pick_lottery() at n = 6, Delta = 2 chose 0.0085 (66 T/bond) and 0.0139 (56 T/bond)
# vs L1 = 62 T/bond: different coherent errors at about the same price.
# (0.0098 is the same circuit as 1e-2; 0.016 is too far off in T.)
LOTTERY_DEFAULT = (0.0085, 0.0139)
C_EPS = {"eps3e-2": 3e-2, "eps3e-3": 3e-3, "L1": 1e-2,
         "L2": LOTTERY_DEFAULT[0], "L3": LOTTERY_DEFAULT[1]}

# Bit table: BITS[x, j] = value of qubit j in basis state x (little-endian).
# Shapes: BITS (64, 6), WEIGHT (64,)
BITS = (np.arange(2**N)[:, None] >> np.arange(N)) & 1
WEIGHT = BITS.sum(axis=1)                 # number of 1s in each basis state

# Pauli matrices for the exact bond.
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


# ---------- T counting and single rotations ----------

def t_count(circ):
    """Number of T gates in a circuit: count of 't' plus 'tdg' ops."""
    ops = circ.count_ops()
    return int(ops.get("t", 0) + ops.get("tdg", 0))


@lru_cache(maxsize=None)
def rz_circuit(theta, eps):
    """gridsynth's Clifford+T approximation of rz(theta), as a 1-qubit circuit.
    Cached: gridsynth is deterministic and we reuse the same (angle, eps) a lot."""
    return gridsynth_rz(theta, eps)


def rz_matrix(theta, eps):
    """2x2 unitary of gridsynth's rz(theta) approximation, and its T count.
    Handy for checks: compare with the exact rz(theta) (up to global phase)."""
    circ = rz_circuit(theta, eps)
    return Operator(circ).data, t_count(circ)


# ---------- bonds ----------

def rot(qc, q, theta, eps, flip):
    """Append synthesized rz(theta) on qubit q to qc. If flip, sandwich it as
    Z . rz . Z (exactly the same ideal gate, since Z commutes with rz; 0 T).
    Copied from mini_e.rot, with rz_seq -> gridsynth_rz."""
    if flip:
        qc.z(q)
    qc.compose(rz_circuit(theta, eps), [q], inplace=True)
    if flip:
        qc.z(q)


def direct_bond(delta, dt, eps, flip):
    """Compiled 4x4 bond exp(-i dt (XX + YY + delta ZZ)) and its T count.

    Same gate sequence as mini_e.direct_bond:
      rxx(2dt) = H H . [CX . rz(2dt) on b . CX] . H H
      ryy(2dt) = same core, with (H S H) / (H Sdg H) basis change
      rzz(2 delta dt) = CX . rz(2 delta dt) on b . CX
    flip in {0, 1} applies to ALL 3 rotations (mini_e allowed one bit per
    rotation; our action space uses all-or-none: flips = (f, f, f)).
    Returns (U4, T): U4 in qiskit order (index = bit_a + 2*bit_b), T = int.
    """
    theta, zz = 2 * dt, 2 * delta * dt
    qc = QuantumCircuit(2)
    a, b = 0, 1
    # rxx(theta): done for you, follow this pattern for the other two.
    qc.h([a, b])
    qc.cx(a, b); rot(qc, b, theta, eps, flip); qc.cx(a, b)
    qc.h([a, b])
    # ryy(theta): same core, rotated into the Y basis by H S H (undo with H Sdg H)
    for q in (a, b):
        qc.h(q); qc.s(q); qc.h(q)
    qc.cx(a, b); rot(qc, b, theta, eps, flip); qc.cx(a, b)
    for q in (a, b):
        qc.h(q); qc.sdg(q); qc.h(q)
    # rzz(zz): CX . rz . CX directly
    qc.cx(a, b); rot(qc, b, zz, eps, flip); qc.cx(a, b)
    return Operator(qc).data, t_count(qc)


def exact_bond(delta, dt):
    """Exact (uncompiled) 4x4 bond exp(-i dt (XX + YY + delta ZZ)) via expm.
    np.kron(A, B) puts A on the MORE significant bit, i.e. qubit b; for a
    symmetric bond like this it doesn't matter, but keep it in mind."""
    h = np.kron(X, X) + np.kron(Y, Y) + delta * np.kron(Z, Z)
    return expm(-1j * dt * h)


# ---------- building full 64x64 matrices ----------

def embed_two_qubit(U4, i, j, n=N):
    """Embed a 4x4 gate on neighbors (i, j = i+1) into the 2^n space.
    Little-endian: qubit j is the more significant of the pair, so
        full = I(2^(n-1-j))  kron  U4  kron  I(2^i)
    and U4's own index (bit_i + 2*bit_j) lines up with qiskit's order."""
    assert j == i + 1, "only nearest-neighbor bonds (i, i+1) are supported"
    return np.kron(np.kron(np.eye(2 ** (n - 1 - j)), U4), np.eye(2**i))


def s_layer(n=N):
    """S = diag(1, i) on every qubit, as a 2^n x 2^n diagonal matrix.
    On basis state x this is i^(number of 1s in x) (same as mini_e_verify)."""
    weight = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).sum(axis=1)
    return np.diag(1j ** weight)


def step_matrix(bond_U4, n=N, s=0):
    """One Trotter step as a 2^n x 2^n matrix: even bonds, odd bonds, then S if s.

    Order matters: the FIRST gate applied is the RIGHTMOST factor. So
        U_step = S_layer . B(3,4) . B(1,2) . B(4,5) . B(2,3) . B(0,1)
    Shapes: bond_U4 (4, 4) -> returns (64, 64).
    """
    U = np.eye(2**n, dtype=complex)
    for i, j in BONDS:                                  # even layer, then odd layer
        U = embed_two_qubit(bond_U4, i, j, n) @ U       # new gate goes on the LEFT
    if s:
        U = s_layer(n) @ U                              # protection layer last
    return U


# ---------- states and measurements ----------

def domain_wall(n=N):
    """Domain wall |111000>: qubits 0..n/2-1 are 1. Basis index 2^(n/2) - 1 = 7."""
    psi = np.zeros(2**n, dtype=complex)
    psi[(1 << n // 2) - 1] = 1.0
    return psi


def sector_mask(n=N):
    """True for basis states with exactly n/2 ones (the physically allowed ones).
    Leakage = total probability outside this mask."""
    weight = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).sum(axis=1)
    return weight == n // 2


def z_expectations(psi, n=N):
    """<Z_j> for every qubit j. Z = +1 on bit 0, -1 on bit 1.
    Shapes: psi (2^n,) -> (n,)."""
    bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    return (np.abs(psi) ** 2) @ (1 - 2 * bits)


def reference_trajectory(delta, n=N, k_max=K_MAX):
    """Ideal <Z_j> after each step, using the UNCOMPILED step (exact bonds, no S).
    Index 0 = initial state. Shapes: returns (k_max + 1, n).
    (No S needed: exact bonds keep the number of 1s, so S only adds a phase
    that <Z_j> can't see. sanity_checks() verifies this.)"""
    U_ref = step_matrix(exact_bond(delta, DT), n, s=0)
    psi = domain_wall(n)
    z = np.zeros((k_max + 1, n))
    z[0] = z_expectations(psi, n)
    for k in range(1, k_max + 1):
        psi = U_ref @ psi
        z[k] = z_expectations(psi, n)
    return z


# ---------- actions and lottery ----------

def pick_lottery(delta=2.0, candidates=LOTTERY_CANDIDATES, ref_eps=1e-2, t_tol=8):
    """Choose L2, L3: approximants with T close to L1's but the most DIFFERENT
    coherent error (so switching between them can cancel errors).

    Pseudocode:
      1. E_ref = exact_bond(delta, DT)
      2. For eps in candidates (and ref_eps):
             U4, T = direct_bond(delta, DT, eps, flip=0)
             err  = U4 * phase - E_ref      (remove global phase first:
                    phase = conj(tr(E_ref^dag U4)) / |tr(E_ref^dag U4)|)
      3. Drop candidates that give the SAME circuit as ref_eps (e.g. 0.0098
         and 1e-2 were identical in mini_e) and those with |T - T_ref| > t_tol.
      4. Pick 2 that make err most different from L1's err, e.g. maximize
         ||err_a - err_L1|| + ||err_b - err_L1|| + ||err_a - err_b||.
         (Alternative score: leakage after 100 steps without S, as mini_e did.)
      5. Return (eps_a, eps_b). Write them into LOTTERY_DEFAULT once chosen.
    Returns a tuple of two eps values.
    """
    E_ref = exact_bond(delta, DT)

    def phase_free_err(U4):
        ov = np.trace(E_ref.conj().T @ U4)
        return U4 * np.conj(ov) / abs(ov) - E_ref      # remove the global phase

    U_l1, T_l1 = direct_bond(delta, DT, ref_eps, 0)
    err_l1 = phase_free_err(U_l1)
    pool = []                                          # (eps, T, err) of usable candidates
    for eps in candidates:
        U4, T4 = direct_bond(delta, DT, eps, 0)
        if np.abs(U4 - U_l1).max() < 1e-12 or abs(T4 - T_l1) > t_tol:
            continue                                   # same circuit as L1, or too pricey
        if any(np.abs(U4 - u).max() < 1e-12 for _, _, e2, u in pool):
            continue                                   # duplicate of another candidate
        pool.append((eps, T4, phase_free_err(U4), U4))
    if len(pool) < 2:
        print("  pick_lottery: <2 usable candidates, using defaults")
        return LOTTERY_DEFAULT

    best, best_score = None, -1.0
    for x in range(len(pool)):
        for y in range(x + 1, len(pool)):
            ea, eb = pool[x][2], pool[y][2]
            score = (np.linalg.norm(ea - err_l1) + np.linalg.norm(eb - err_l1)
                     + np.linalg.norm(ea - eb))
            if score > best_score:
                best, best_score = (pool[x][0], pool[y][0]), score
    print(f"  pick_lottery: L1 T/bond = {T_l1}; candidates "
          + ", ".join(f"{e}:{t}T" for e, t, _, _ in pool) + f" -> L2, L3 = {best}")
    return best


def build_actions():
    """All (c, f, s) combos. Shapes: (A, 3) int, A = 5 * 2 * 2 = 20.
    Row order: c slowest, s fastest, i.e. a = 4c + 2f + s."""
    return np.array([(c, f, s)
                     for c in range(len(C_NAMES))
                     for f in (0, 1)
                     for s in (0, 1)], dtype=int)


# ---------- the main build ----------

def build_menu():
    """Build every array of the output contract and return them as a dict."""
    actions = build_actions()
    A = len(actions)
    # Shapes: U (2, A, 64, 64) complex, T (2, A) int, z_ref (2, K_MAX+1, N)
    U = np.zeros((len(DELTAS), A, 2**N, 2**N), dtype=complex)
    T = np.zeros((len(DELTAS), A), dtype=int)
    T_ref = np.zeros(len(DELTAS))
    z_ref = np.zeros((len(DELTAS), K_MAX + 1, N))

    l2, l3 = pick_lottery()
    C_EPS["L2"], C_EPS["L3"] = l2, l3

    for d, delta in enumerate(DELTAS):
        print(f"Delta = {delta}")
        for a, (c, f, s) in enumerate(actions):
            eps = C_EPS[C_NAMES[c]]
            bond_U4, t_bond = direct_bond(delta, DT, eps, flip=f)   # compiled 4x4 + T
            U[d, a] = step_matrix(bond_U4, N, s)                    # full 64x64 step
            T[d, a] = t_bond * len(BONDS)                           # 5 bonds per step
        T_ref[d] = T[d, 4 * C_NAMES.index("L1")]                    # (L1, no flip, no S)
        z_ref[d] = reference_trajectory(delta)

    return {
        "n": np.int64(N),
        "dt": np.float64(DT),
        "K_max": np.int64(K_MAX),
        "deltas": np.array(DELTAS, dtype=float),
        "actions": actions,
        "c_names": np.array(C_NAMES),
        "U": U,
        "T": T,
        "T_ref": T_ref,
        "z_ref": z_ref,
        "psi0": domain_wall(N),
        "sector": sector_mask(N),
    }


def sanity_checks(menu):
    """Quick checks before saving; each prints a number and asserts it's OK."""
    U, T, actions = menu["U"], menu["T"], menu["actions"]

    # 1) every step matrix is unitary
    eye = np.eye(U.shape[-1])
    worst = max(np.abs(u.conj().T @ u - eye).max() for u in U.reshape(-1, *U.shape[-2:]))
    print(f"  unitarity, max |U^dag U - I|:         {worst:.1e}")
    assert worst < 1e-8

    # 2) T/step at L1, Delta = 2 should be ~310 (mini_e_verify Part 4, n = 6)
    d2 = list(menu["deltas"]).index(2.0)
    print(f"  T_ref (Delta = 1, 2):                 {menu['T_ref']}")
    assert abs(menu["T_ref"][d2] - 310) < 20, "expected ~310 T/step at L1, Delta = 2"

    # 3) flips and S cost 0 T: T only depends on (Delta, c)
    for c in range(len(menu["c_names"])):
        same_c = T[:, actions[:, 0] == c]
        assert (same_c == same_c[:, :1]).all(), f"T differs within c = {c}"
    print("  T independent of f and s:             ok")

    # 4) S doesn't change the ideal <Z>: exact step with and without S
    worst = 0.0
    for delta in DELTAS:
        E = exact_bond(delta, DT)
        U0, U1 = step_matrix(E, s=0), step_matrix(E, s=1)
        p0 = p1 = domain_wall()
        for _ in range(K_MAX):
            p0, p1 = U0 @ p0, U1 @ p1
            worst = max(worst, np.abs(z_expectations(p0) - z_expectations(p1)).max())
    print(f"  S changes ideal <Z>, max |.|:         {worst:.1e}")
    assert worst < 1e-9

    # 5) reference conserves the number of 1s: sum_j z_ref[d, k, j] == 0 for all k
    zsum = np.abs(menu["z_ref"].sum(axis=-1)).max()
    print(f"  reference sum_j <Z_j>, max |.|:       {zsum:.1e}")
    assert zsum < 1e-9
    # (the real correctness check, the 87% / 0.05% leakage row, runs in env.py)


def main():
    menu = build_menu()
    print("Sanity checks:")
    sanity_checks(menu)
    np.savez(OUT, **menu)
    print(f"Wrote {OUT}  (U: {menu['U'].shape}, T: {menu['T'].shape})")


if __name__ == "__main__":
    main()
