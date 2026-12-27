"""Experiment in the supplement (Table S1).  Run: python3 pruning.py"""
import math, numpy as np, architectures as arch
n, L, runs = 20, 6, 50; rng = np.random.default_rng(2026)
A0 = arch.seq_join([n]*L); rho0 = 2*n*math.cos(math.pi/(L+1)); a0 = 2*n*(1-math.cos(math.pi/L))
ev = np.linalg.eigvalsh
print(f"rho = {rho0:.4f}, a = {a0:.4f}, rank = {2*(L//2)}")
for k in (18, 16, 14, 10):
    r = n*n-k*k; q = r/n**2; R = []
    for _ in range(runs):
        A = A0.copy()
        for i in range(L-1):
            e = rng.choice(n*n, r, replace=False); u, v = i*n+e//n, (i+1)*n+e % n; A[u, v] = A[v, u] = 0
        R.append((ev(A)[-1]/rho0, ev(arch.laplacian(A))[1]/a0, np.linalg.matrix_rank(A)))
    R = np.array(R)
    assert (R[:, 0] >= 1-q-1e-9).all() and (R[:, 1] <= 1-q+1e-9).all(), 'Corollary 10 violated'
    B = arch.seq_join([k]*L)
    print(f"q={q:.4f} | random: rho {R[:,0].mean():.3f} (sd {R[:,0].std():.3f}) a {R[:,1].mean():.3f} (sd {R[:,1].std():.3f}) rank {R[:,2].min():.0f}-{R[:,2].max():.0f}"
          f" | width {k}: rho {ev(B)[-1]/rho0:.3f} a {ev(arch.laplacian(B))[1]/a0:.3f} rank {np.linalg.matrix_rank(B)} | 1-q = {1-q:.4f}")
