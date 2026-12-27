"""
spectra.py
Closed-form adjacency spectra (Theorems 1, 3, 4, 6 and the Hopfield graph).
Each function returns a sorted 1-D array of eigenvalues WITH multiplicities.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal


def jacobi_eigs(offdiag):
    """Eigenvalues of the symmetric tridiagonal matrix with zero diagonal."""
    b = np.asarray(offdiag, float)
    if len(b) == 0:
        return np.zeros(1)
    return eigh_tridiagonal(np.zeros(len(b) + 1), b, eigvals_only=True)


# ---- Theorem 1: sequential join of empty graphs -------------------------
def seq_join_spec(widths):
    N = sum(widths)
    L = len(widths)
    off = [np.sqrt(widths[i] * widths[i + 1]) for i in range(L - 1)]
    return np.sort(np.concatenate([jacobi_eigs(off), np.zeros(N - L)]))


def seq_join_spec_uniform(n, L):
    """Corollary 2: uniform width n, L layers -> 2n cos(j pi/(L+1))."""
    main = np.array([2 * n * np.cos(j * np.pi / (L + 1)) for j in range(1, L + 1)])
    return np.sort(np.concatenate([main, np.zeros(n * L - L)]))


# ---- Theorem 3: 3-layered PNN -------------------------------------------
def pnn3_spec(n, k, m):
    big = np.sqrt(m * (k * n + 1))
    return np.sort(np.concatenate([
        [big, -big],
        np.full(k - 1,  np.sqrt(m)),
        np.full(k - 1, -np.sqrt(m)),
        np.zeros(n + k * m - k)]))


# ---- Theorem 4: 4-layered PNN (and MNN) ---------------------------------
def pnn4_spec(r, s, t):
    return np.sort(np.concatenate([
        jacobi_eigs([np.sqrt(r * s * t), np.sqrt(t), np.sqrt(s)]),
        np.full(s - 1,  np.sqrt(t)),
        np.full(s - 1, -np.sqrt(t)),
        np.zeros(s * (t - 1) + r - 1)]))


mnn_spec = pnn4_spec


# ---- Theorem 6: cellular NN (king graph) --------------------------------
def cenn_spec(m, n):
    lam = [2 * np.cos(i * np.pi / (m + 1)) for i in range(1, m + 1)]
    mu  = [2 * np.cos(j * np.pi / (n + 1)) for j in range(1, n + 1)]
    return np.sort(np.array([(l + 1) * (u + 1) - 1 for l in lam for u in mu]))


# ---- Hopfield -----------------------------------------------------------
def hnn_spec(m):
    return np.sort(np.concatenate([[m - 1], np.full(m - 1, -1.0)]))


# ---- derived invariants -------------------------------------------------
def energy(ev):
    return float(np.sum(np.abs(ev)))


def spectral_radius(ev):
    return float(np.max(np.abs(ev)))


def zero_multiplicity(ev, tol=1e-9):
    return int(np.sum(np.abs(ev) < tol))
