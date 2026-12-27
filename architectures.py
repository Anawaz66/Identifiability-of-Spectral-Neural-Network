"""
architectures.py
Adjacency matrices of neural network architecture graphs.

Families (following Khan-Hayat et al., Alex. Eng. J. 66 (2023) 957-977
and Chandrashekar et al., Circuits Syst. Signal Process. 44 (2025) 1669-1696):

  seq_join(widths)      sequential join of empty graphs  (layered MLP / CVNN, GRNN)
  pnn3(n, k, m)         3-layered probabilistic neural network
  pnn4(r, s, t)         4-layered probabilistic neural network PNN(r,s,t,1)
  mnn(m, n, r)          modular neural network  (isomorphic to pnn4)
  cenn(m, n)            cellular neural network = king graph = P_m box-times P_n
  hnn(m)                Hopfield neural network = K_m
"""
import numpy as np


def seq_join(widths):
    """Sequential join of empty graphs with given layer widths."""
    idx, layers = 0, []
    for w in widths:
        layers.append(list(range(idx, idx + w)))
        idx += w
    N = idx
    A = np.zeros((N, N))
    for i in range(len(layers) - 1):
        for u in layers[i]:
            for v in layers[i + 1]:
                A[u, v] = A[v, u] = 1
    return A


def pnn3(n, k, m):
    """PNN(n,k,m): n inputs -- complete -- k classes of m hidden -- classwise -- k outputs."""
    inp = list(range(n))
    hid = [[n + c * m + j for j in range(m)] for c in range(k)]
    out = [n + k * m + c for c in range(k)]
    N = n + k * m + k
    A = np.zeros((N, N))
    for u in inp:
        for c in range(k):
            for v in hid[c]:
                A[u, v] = A[v, u] = 1
    for c in range(k):
        for v in hid[c]:
            A[v, out[c]] = A[out[c], v] = 1
    return A


def pnn4(r, s, t):
    """PNN(r,s,t,1): r inputs -- complete -- s classes of t (pattern)
       -- classwise -- s summation -- complete -- 1 output."""
    off = 0
    V1 = list(range(r)); off = r
    V2 = [[off + c * t + j for j in range(t)] for c in range(s)]; off += s * t
    V3 = [off + c for c in range(s)]; off += s
    V4 = off
    N = off + 1
    A = np.zeros((N, N))
    for u in V1:
        for c in range(s):
            for v in V2[c]:
                A[u, v] = A[v, u] = 1
    for c in range(s):
        for v in V2[c]:
            A[v, V3[c]] = A[V3[c], v] = 1
    for v in V3:
        A[v, V4] = A[V4, v] = 1
    return A


def mnn(m, n, r):
    """MNN(m,n,r,T): m inputs, n modules of r, n module outputs, 1 final output.
       Structurally identical to pnn4(m, n, r)."""
    return pnn4(m, n, r)


def cenn(m, n):
    """Cellular neural network: king graph = strong product P_m box-times P_n."""
    def path(k):
        A = np.zeros((k, k))
        for i in range(k - 1):
            A[i, i + 1] = A[i + 1, i] = 1
        return A
    Am, An = path(m), path(n)
    return (np.kron(Am, An) + np.kron(Am, np.eye(n)) + np.kron(np.eye(m), An))


def hnn(m):
    """Hopfield neural network = complete graph K_m."""
    return np.ones((m, m)) - np.eye(m)


def laplacian(A):
    return np.diag(A.sum(1)) - A
