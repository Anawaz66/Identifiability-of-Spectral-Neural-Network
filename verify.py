"""
verify.py -- verification of every result in the paper.   Run:  python3 verify.py
Needs numpy, networkx, python-flint.

 Part A  EXACT (integer arithmetic): characteristic polynomials of the explicit
         adjacency matrices are compared with the predicted polynomials.
 Part B  Floating point: spectra, energies, trace identities.
 Part C  Rank / nullity and cospectral layered graphs (exact).
 Part D  Laplacians: Theorems 2, 5, 7, 8, Corollaries 5-8, Proposition S3.
 Part E  Combinatorial parameters of the sample graphs (exhaustive search), Table 3.
 Part F  Identification of widths from spectra (Section 6).
 Part G  Removal of connections (Section 7).
 Part H  Comparison with the table values printed in the paper.
 The exit status is 1 if any check fails.
"""
import itertools, math, sys
from collections import defaultdict
from fractions import Fraction
import numpy as np, networkx as nx
from flint import fmpz_mat, fmpz_poly, fmpq_mat, fmpq
import architectures as arch, spectra as sp

X = fmpz_poly([0, 1]); FAILS = 0
def report(name, ok, extra=""):
    global FAILS
    FAILS += (not ok)
    print(f"  [{'ok' if ok else 'FAIL'}] {name} {extra}")
def imat(A): return fmpz_mat([[int(round(x)) for x in r] for r in np.asarray(A)])
def cp(A):   return imat(A).charpoly()
def jac(w):                               # det(xI-J), three-term recurrence
    p, q = fmpz_poly([1]), X
    for i in range(len(w) - 1): p, q = q, X * q - w[i] * w[i + 1] * p
    return q
def path(n): return arch.seq_join([1] * n)

print("PART A  exact characteristic polynomials")
W = [w for L in range(2, 7) for w in itertools.product((1, 2, 3), repeat=L)]
W += [(5,2,3,2,5),(1,7,2,9,3,1,4),(6,1,1,1,2,3,4,5),(4,)*6,(2,)*12,(3,4,4,2),(3,4,4,4,4,2)]
report("Theorem 1", all(cp(arch.seq_join(w)) == jac(w) * X**(sum(w)-len(w)) for w in W), f"{len(W)} width sequences, depth 2..12")
T = list(itertools.product(range(1, 6), repeat=3))
T2 = [(a, b, c) for a, b, c in itertools.product(range(1, 8), repeat=3) if a+b*c+b <= 45]
report("Theorem 3", all(cp(arch.pnn3(n,k,m)) == (X**2-m*(k*n+1))*(X**2-m)**(k-1)*X**(n+k*m-k) for n,k,m in T2), f"{len(T2)} triples")
report("Theorem 4", all(cp(arch.pnn4(r,s,t)) == (X**4-(r*s*t+t+s)*X**2+r*s*s*t)*(X**2-t)**(s-1)*X**(s*(t-1)+r-1) for r,s,t in T2), f"{len(T2)} triples")
def sizes(A): return A.shape[0], int(A.sum()) // 2
report("orders and sizes", all(sizes(arch.pnn3(n,k,m)) == (n+k*m+k, k*m*(n+1)) and
       sizes(arch.pnn4(n,k,m)) == (n+k*m+k+1, k*m*(n+1)+k) for n,k,m in T))
def mnn_direct(m, n, r):                  # built from the figure in the source paper
    G = nx.Graph()
    for a in range(n):
        for j in range(r):
            G.add_edges_from((("x", i), ("y", a, j)) for i in range(m))
            G.add_edge(("y", a, j), ("z", a))
        G.add_edge(("z", a), "T")
    return G
report("Proposition 1 (MNN = PNN4)", all(nx.is_isomorphic(mnn_direct(*p), nx.from_numpy_array(arch.pnn4(*p)))
       for p in itertools.product((2, 3, 4), repeat=3)), "27 triples, independent construction")

print("PART B  floating point"); worst = 0; cnt = 0
fam = [(arch.seq_join(w), sp.seq_join_spec(w)) for w in W]
fam += [(arch.seq_join([n]*L), sp.seq_join_spec_uniform(n, L)) for n in (1,2,3,4) for L in range(2, 13)]
fam += [(arch.pnn3(*p), sp.pnn3_spec(*p)) for p in T] + [(arch.pnn4(*p), sp.pnn4_spec(*p)) for p in T]
fam += [(arch.cenn(m,n), sp.cenn_spec(m,n)) for m in range(2,11) for n in range(m,11)]
fam += [(arch.hnn(m), sp.hnn_spec(m)) for m in range(2,13)]
tr = 0
for A, pred in fam:
    ev = np.linalg.eigvalsh(A); worst = max(worst, abs(ev - np.sort(pred)).max()); cnt += 1
    tr = max(tr, abs(ev.sum()), abs((ev**2).sum() - A.sum()))
report("all spectra", worst < 1e-12, f"{cnt} graphs, max deviation {worst:.1e}, max trace error {tr:.1e}")
E = lambda A: float(abs(np.linalg.eigvalsh(A)).sum()); s = math.sqrt; e = 0
for n in (1,2,3,4):
    for L in range(2, 13):
        th = math.pi/(2*(L+1)); f = 1/math.sin(th) if L % 2 == 0 else 1/math.tan(th)
        e = max(e, abs(E(arch.seq_join([n]*L)) - 2*n*(f-1)))
for a,b,c in T:
    e = max(e, abs(E(arch.pnn3(a,b,c)) - 2*s(c*(b*a+1)) - 2*(b-1)*s(c)))
    e = max(e, abs(E(arch.pnn4(a,b,c)) - 2*s(a*b*c+b+c+2*b*s(a*c)) - 2*(b-1)*s(c)))
    e = max(e, abs(E(arch.seq_join((a,b,c))) - 2*s(b*(a+c))))
    for d in range(1, 5):
        S, P4 = a*b+b*c+c*d, a*b*c*d
        e = max(e, abs(E(arch.seq_join((a,b,c,d))) - 2*s(S+2*s(P4))))
report("Proposition 2, Corollary 1 (energies)", e < 1e-11, f"max deviation {e:.1e}")
ok = True
for w in W:
    b = [s(w[i]*w[i+1]) for i in range(len(w)-1)]; c = 2*math.cos(math.pi/(len(w)+1))
    r = np.linalg.eigvalsh(arch.seq_join(w))[-1]; ok &= min(b)*c-1e-9 <= r <= max(b)*c+1e-9
report("Corollary 3 (spectral radius bounds)", ok)

print("PART C  rank and cospectrality (exact)")
report("Corollary 4", all(imat(arch.seq_join(w)).rank() == 2*(len(w)//2) for w in W), f"{len(W)} width sequences")
A, B = arch.seq_join((1,2,2,4)), arch.seq_join((2,1,4,2))
report("cospectral pair (1,2,2,4),(2,1,4,2)", cp(A) == cp(B) and sorted(A.sum(0)) != sorted(B.sum(0)), str(cp(A)))

print("PART D  Laplacians")
Lp = arch.laplacian; I = np.eye
def tau_kf(A):                            # exact number of spanning trees and Kirchhoff index
    L = imat(Lp(A)); N = len(A); c = L.charpoly()
    return abs(int(c[1])) // N, Fraction(N * abs(int(c[2])), abs(int(c[1])))
def lap_quot(w):                          # integer quotient of the Laplacian on the layers
    l = len(w); d = [(w[i-1] if i else 0)+(w[i+1] if i < l-1 else 0) for i in range(l)]
    return d, fmpz_mat([[d[i] if i == j else (-w[j] if abs(i-j) == 1 else 0) for j in range(l)] for i in range(l)])
ok1 = ok2 = ok3 = True
for w in W:
    A = arch.seq_join(w); N = sum(w); l = len(w); d, Q = lap_quot(w); p = Q.charpoly()
    for ni, di in zip(w, d): p *= (X-di)**(ni-1)
    ok1 &= p == cp(Lp(A)); tau, kf = tau_kf(A)
    ok2 &= tau == math.prod(w[1:-1])*math.prod(di**(ni-1) for ni, di in zip(w, d))
    sk = list(itertools.accumulate(w))
    ok3 &= kf == N*sum(Fraction(ni-1, di) for ni, di in zip(w, d)) + sum(Fraction(sk[i]*(N-sk[i]), w[i]*w[i+1]) for i in range(l-1))
report("Theorem 2 spectrum, exact", ok1, f"{len(W)} width sequences"); report("Theorem 2 tau, exact", ok2); report("Theorem 2 Kf, exact", ok3)
ok = True
for n in range(1, 6):
    for l in range(2, 11):
        pr = [2*n*(1-math.cos(j*math.pi/l)) for j in range(l)]+[n]*(2*(n-1))+[2*n]*((l-2)*(n-1))
        ev = np.linalg.eigvalsh(Lp(arch.seq_join([n]*l))); ok &= abs(np.sort(pr)-ev).max() < 1e-10
        if l >= 3: ok &= abs(ev[1]-2*n*(1-math.cos(math.pi/l))) < 1e-10
report("Corollary 5 (uniform width)", ok)
ok3 = ok4 = True
for a, b, c in T2:
    n, k, m = a, b, c; N = n+k*m+k; A = arch.pnn3(n,k,m)
    ok3 &= cp(Lp(A)) == X*(X**2-(k*m+n+m+1)*X+m*N)*(X**2-(n+m+1)*X+n*m)**(k-1)*(X-n-1)**(k*(m-1))*(X-k*m)**(n-1)
    F = Fraction
    ok3 &= tau_kf(A) == (m*(k*m)**(n-1)*(n+1)**(k*(m-1))*(n*m)**(k-1),
        N*(F(n-1,k*m)+F(k*(m-1),n+1)+F((k-1)*(n+m+1),n*m))+F(k*m+n+m+1,m))
    r, u, t = a, b, c; N = r+u*t+u+1; A = arch.pnn4(r,u,t)
    Q = fmpz_mat([[u*t,-u*t,0,0],[-r,r+1,-1,0],[0,-t,t+1,-1],[0,0,-u,u]])
    ok4 &= cp(Lp(A)) == Q.charpoly()*(X**2-(r+t+2)*X+r*t+r+1)**(u-1)*(X-r-1)**(u*(t-1))*(X-u*t)**(r-1)
    ok4 &= tau_kf(A) == ((u*t)**r*(r+1)**(u*(t-1))*(r*t+r+1)**(u-1),
        N*(F(r-1,u*t)+F(u*(t-1),r+1)+F((u-1)*(r+t+2),r*t+r+1))+F(N-r,u*t)+F((r+u*t)*(u+1),u*t)+F(N-1,u))
report("Theorem 5(i), Corollary 6, Proposition S3(i), exact", ok3, f"{len(T2)} triples"); report("Theorem 5(ii), Corollary 6, Proposition S3(ii), exact", ok4, f"{len(T2)} triples")
ok = True
for n in range(2, 41):
    L = imat(Lp(arch.cenn(2, n))); N = 2*n
    red = fmpz_mat([[L[i, j] for j in range(N-1)] for i in range(N-1)]); tau = red.det()
    c = L.charpoly(); ok &= tau == 2**(n+2)*6**(n-2) if n > 1 else True
    ok &= Fraction(int(-c[2]*N), int(c[1])) == Fraction(n*(n+1)**2, 6)
    ok &= c == imat(2*Lp(path(n))).charpoly()*(X-4)**2*(X-6)**(n-2)     # eigenvalues of 2L(P_n) are 4-4cos(j pi/n)
report("Corollary 7 (spectrum, tau, Kf of P2 x Pn), exact", ok, "n = 2..40")
def hat(A): d = 1/np.sqrt(A.sum(0)+1); return d[:, None]*(A+I(len(A)))*d
ok = True; g2 = True
for m in range(2, 10):
    for n in range(m, 10):
        a, b = (np.linalg.eigvalsh(hat(path(k))) for k in (m, n)); ev = np.linalg.eigvalsh(hat(arch.cenn(m, n)))
        ok &= abs(np.sort(np.outer(a, b).ravel()) - ev).max() < 1e-12
        g2 &= abs(np.sort(abs(ev))[-2] - np.linalg.eigvalsh(hat(path(n)))[-2]) < 1e-12
report("Theorem 7", ok, "36 products"); report("Corollary 8 (second eigenvalue)", g2)
ok = True
for m in range(2, 15):
    for n in range(m, 15):
        x = np.linalg.eigvalsh(Lp(arch.cenn(m, n)))[1]; l = 2-2*math.cos(math.pi/n)
        ok &= 2*l-1e-11 <= x <= (3-2/m)*l+1e-11
report("Theorem 8, consequence (bounds)", ok, "91 pairs")
def LB(m): A = path(m); return Lp(A), A+I(m)
ok = True
for m in range(2, 15):
    Lm, Bm = LB(m)
    for n in range(m, 31):
        x = np.linalg.eigvalsh(Lp(arch.cenn(m, n)))[1]; l = 2-2*math.cos(math.pi/n)
        lo, up = (np.linalg.eigvalsh(t*Lm+l*Bm)[0] for t in (2, 3))
        ok &= min(lo, 2*(2-2*math.cos(math.pi/m)))-1e-10 <= x <= up+1e-10
report("Theorem 8(i) sandwich", ok, "2 <= m <= 14, m <= n <= 30")
TAB_2 = {}
print("  Table 2: n^2 a and the two-term formula   (last column: n^5 * error at n = 40, 80)")
for m in (2, 3, 4, 5, 8):
    row = []; err = []
    for n in (10, 20, 40, 80):
        x = np.linalg.eigvalsh(Lp(arch.cenn(m, n)))[1]; l = 2-2*math.cos(math.pi/n)
        two = (3-2/m)*l-(m-1)*(m-2)/(9*m*m)*l*l; row += [n*n*x, n*n*two]; err.append(n**5*(x-two))
    TAB_2[m] = [round(z, 4) for z in row]+[round((3-2/m)*math.pi**2, 4)]
    print(f"  {m:3d} | "+" ".join(f"{z:8.4f}" for z in TAB_2[m])+f" | {err[2]:7.2f} {err[3]:7.2f}")
    report(f"Theorem 8(ii), m = {m}: n^5 error bounded", abs(err[3]) < 15 and abs(err[3]-err[2]) < 1)
print("  tau(P_3 x P_n), tau(P_4 x P_n):"); TAU = {}
for m in (3, 4):
    out = []
    for n in range(2, 7):
        L = imat(Lp(arch.cenn(m, n))); N = m*n
        out.append(int(fmpz_mat([[L[i, j] for j in range(N-1)] for i in range(N-1)]).det()))
    print("   ", m, out); TAU[m] = out

print("PART E  sample graphs")
def gamma(A):
    n = len(A); nb = [sum(1 << j for j in range(n) if A[i, j] or i == j) for i in range(n)]
    for k in range(1, n+1):
        for S in itertools.combinations(nb, k):
            u = 0
            for x in S: u |= x
            if u == (1 << n)-1: return k
def chrom(g):
    n = len(g)
    for k in range(1, n+1):
        col = {}
        def go(i):
            if i == n: return True
            for c in range(min(k, max(col.values(), default=-1)+2)):
                if all(col.get(j) != c for j in g[i]):
                    col[i] = c
                    if go(i+1): return True
                    del col[i]
            return False
        if go(0): return k
TAB_3 = {}
print(f"  {'graph':<18}{'|V|':>4}{'|E|':>5}{'w':>3}{'chi':>4}{'alp':>4}{'nu':>4}{'tau':>4}{'gam':>4} |{'rho':>8}{'energy':>9}{'rank':>5}{'eta':>4}{'a':>8}{'Kf':>10}")
for nm, A in [("(3,4,2)", arch.seq_join((3,4,2))), ("(3,4,4,2)", arch.seq_join((3,4,4,2))), ("(3,4,4,4,4,2)", arch.seq_join((3,4,4,4,4,2))),
              ("PNN(3,3,2)", arch.pnn3(3,3,2)), ("PNN(3,3,2,1)", arch.pnn4(3,3,2)), ("CeNN[4,5]", arch.cenn(4,5)), ("HNN_6", arch.hnn(6))]:
    g = nx.from_numpy_array(A); ev = np.linalg.eigvalsh(A)
    w = max(map(len, nx.find_cliques(g))); al = max(map(len, nx.find_cliques(nx.complement(g))))
    nu = len(nx.max_weight_matching(g, maxcardinality=True)); rk = imat(A).rank()
    TAB_3[nm] = [len(A), int(A.sum())//2, w, chrom(g), al, len(A)-al, nu, gamma(A), round(ev[-1], 3), round(abs(ev).sum(), 3), rk, len(A)-rk, round(np.linalg.eigvalsh(Lp(A))[1], 3), round(float(tau_kf(A)[1]), 2)]
    print(f"  {nm:<18}{len(A):>4}{int(A.sum())//2:>5}{w:>3}{chrom(g):>4}{al:>4}{nu:>4}{len(A)-al:>4}{gamma(A):>4} |{ev[-1]:>8.4f}{abs(ev).sum():>9.4f}{rk:>5}{len(A)-rk:>4}{np.linalg.eigvalsh(Lp(A))[1]:>8.4f}{float(tau_kf(A)[1]):>10.4f}")
report("gamma of 4-layer joins is 2", all(gamma(arch.seq_join(w)) == 2 for w in itertools.product((2,3,4), repeat=4)))
print("  source-paper checks:")
print("   gamma(GRNN(q,s,t,k)) for all q,s,t,k in 2..3:", {gamma(arch.seq_join(w)) for w in itertools.product((2,3), repeat=4)}, "(source states 4)")
print("   |E| GRNN(2,3,4,5):", sizes(arch.seq_join((2,3,4,5)))[1], " source formula t(s+q+k) =", 4*(3+2+5))
al = lambda A: max(map(len, nx.find_cliques(nx.complement(nx.from_numpy_array(A)))))
print("   alpha(MNN(4,3,2)):", al(arch.mnn(4,3,2)), " max{m+n,nr+1} =", max(7,7), "; MNN(6,3,2):", al(arch.mnn(6,3,2)), " max{m+n,nr+1} =", max(9,7), " source max{m+r,nr+1} =", max(8,7))
print("PART F  identification from spectra")
def lspec(w):
    d, Q = lap_quot(w); p = Q.charpoly()
    for a, b in zip(w, d): p *= (X-b)**(a-1)
    return p
def aspec(w): return jac(w)*X**(sum(w)-len(w))
def widths(L, N):
    for c in itertools.combinations(range(1, N), L-1):
        c = (0,)+c+(N,); w = tuple(c[i+1]-c[i] for i in range(L))
        if w <= w[::-1]: yield w
# Theorem 9: the six invariants used in the proof separate all graphs of depth 4
def inv(a, b, c, d):
    p, q = a+c, b+d
    return (a+b+c+d, a*b+b*c+c*d, a*b*c*d, a*b**2+b*p**2+c*q**2+d*c**2, a*b**3+b*p**3+c*q**3+d*c**3, a*b**4+b*p**4+c*q**4+d*c**4)
seen = set(); cnt = 0
for N in range(4, 61):
    for w in widths(4, N): seen.add(inv(*w)); cnt += 1
report("Theorem 9 (depth 4)", len(seen) == cnt, f"{cnt} graphs, order <= 60, no coincidence")
# Theorem 10: the family (T,c,T,d,T)
ok = ok2 = ok3 = True
for a, b in itertools.permutations(range(1, 6), 2):
    for c, d in itertools.combinations(range(1, 6), 2):
        w1, w2 = (a,b,c,a,b,d,a,b), (a,b,d,a,b,c,a,b)
        ok &= aspec(w1) == aspec(w2) and lspec(w1) == lspec(w2) and w1 != w2 and w1 != w2[::-1]
        z, h, s1, t = X-a-b, (X-a)*(X-b), c+d, c*d
        ok2 &= lap_quot(w1)[1].charpoly() == X**3*z**5-2*s1*X**2*z**3*h+s1**2*X**2*z**2*h+t*X*z*h*(2*h+a*b)-s1*t*X*h*(2*h-a*b)+t**2*X**2*h
        ok3 &= cp(arch.seq_join(w1)) == aspec(w1) and cp(Lp(arch.seq_join(w1))) == lspec(w1)
report("Theorem 10 cospectral for A and L, not isomorphic", ok, "200 pairs"); report("Theorem 10 displayed polynomial", ok2); report("Theorem 10, full matrices", ok3)
ok = True
for k in (1, 2, 3, 4):
    for T_ in itertools.product((1, 2, 3), repeat=k): ok &= aspec(T_+(1,)+T_+(4,)+T_) == aspec(T_+(4,)+T_+(1,)+T_)
report("Theorem 10(i) adjacency spectra, |T| <= 4", ok)
u, v_ = (2,3,3,2,3,2,1,3,6), (3,3,2,3,3,1,2,3,5)
report("depth 9 pair", aspec(u) == aspec(v_) and lspec(u) == lspec(v_) and u != v_[::-1])
u, v_ = (1,1,2,1,1,3), (2,1,1,2,1,2)
report("depth 6 pair, Laplacian only", lspec(u) == lspec(v_) and aspec(u) != aspec(v_))
# Proposition 3: probabilistic and cellular families
R = range(1, 13)
D3 = defaultdict(set)
for n, k, m in itertools.product(R, repeat=3):
    key = (n+k*m+k, k, m*(k*n+1), m if k > 1 else 0); D3[key].add((n, k, m))
report("Proposition 3(i)", all(len(x) == 1 or all(t[1] == 1 for t in x) and len({frozenset((m, n+1)) for n, k, m in x}) == 1 for x in D3.values()), "1728 triples")
D4 = defaultdict(set)
for r, s_, t in itertools.product(R, repeat=3): D4[(r+s_*t+s_+1, r*s_*t+s_*t+s_, r*s_**2*t**s_, 2*s_+2)].add((r, s_, t))
report("Proposition 3(ii)", all(len(x) == 1 for x in D4.values()), "1728 triples")
report("ranks 2k and 2s+2", all(imat(arch.pnn3(*p)).rank() == 2*p[1] and imat(arch.pnn4(*p)).rank() == 2*p[1]+2 for p in T))

print("PART G  removal of connections")
import random; random.seed(1)
okr = okw = okp = oka = oku = True; trials = 0
while trials < 1000:
    w = [random.randint(2, 5) for _ in range(random.randint(2, 7))]; A = arch.seq_join(w).astype(int); N = len(A); st = [0]+list(itertools.accumulate(w))
    keep = {random.randrange(st[i], st[i+1]) for i in range(len(w))}
    allE = [(u, v) for u in range(N) for v in range(u+1, N) if A[u, v]]; Ek = [e for e in allE if not keep & set(e)]
    def cut(E_):
        F = np.zeros_like(A)
        for u, v in E_: F[u, v] = F[v, u] = 1
        return F
    F = cut(random.sample(Ek, random.randint(1, len(Ek)))); trials += 1
    okr &= imat(A-F).rank() == 2*(len(w)//2)+imat(F).rank()
    F = cut(random.sample(allE, random.randint(1, len(allE)-1))); r = int(F.sum())//2
    e0, e1 = np.linalg.eigvalsh(A), np.linalg.eigvalsh(A-F); okw &= abs(e0-e1).max() <= s(r)+1e-9
    Jm = np.diag([s(w[i]*w[i+1]) for i in range(len(w)-1)], 1); y = abs(np.linalg.eigh(Jm+Jm.T)[1][:, -1])
    loss = sum(2*F[st[i]:st[i+1], st[i+1]:st[i+2]].sum()*y[i]*y[i+1]/s(w[i]*w[i+1]) for i in range(len(w)-1))
    okp &= -1e-9 <= e0[-1]-e1[-1] <= loss+1e-9
    dF = F.sum(0); am = max(dF[u]+dF[v] for u in range(N) for v in range(N) if F[u, v])
    oka &= np.linalg.eigvalsh(Lp(A-F))[1] >= np.linalg.eigvalsh(Lp(A))[1]-am-1e-9
report("Theorem 11 (rank)", okr, "1000 random deletions, exact"); report("Proposition S1(i)", okw, "1000 random deletions")
report("Proposition 4", okp, "1000 random deletions"); report("Proposition S1(ii)", oka, "1000 random deletions")
rng = np.random.default_rng(1)
for _ in range(200):
    n, l = int(rng.integers(2, 8)), int(rng.integers(3, 7)); r = int(rng.integers(1, n*n)); q = r/n**2; A = arch.seq_join([n]*l)
    for i in range(l-1):
        for e_ in rng.choice(n*n, r, replace=False): u, v = i*n+e_//n, (i+1)*n+e_%n; A[u, v] = A[v, u] = 0
    oku &= np.linalg.eigvalsh(A)[-1] >= (1-q)*2*n*math.cos(math.pi/(l+1))-1e-9 and np.linalg.eigvalsh(Lp(A))[1] <= (1-q)*2*n*(1-math.cos(math.pi/l))+1e-9
report("Corollary 10", oku, "200 random deletions")

bad = 0; mx = 0
for w in ((20,)*6, (5, 30, 10, 8), (12,)*4):
    A = arch.seq_join(w); N = len(A); e0 = np.linalg.eigvalsh(A); De = A.sum(0).max(); lg = math.log(2*N/.05)
    for p in (.1, .5, .9):
        for _ in range(100):
            U = np.triu(rng.random((N, N)) < p, 1); B = A*(U+U.T); bd = s(2*p*(1-p)*De*lg)+2/3*lg
            dv = abs(np.linalg.eigvalsh(B)-p*e0).max(); bad += dv > bd; mx = max(mx, dv/bd)
report("Proposition S2 (random removal)", bad <= 45, f"bound exceeded in {bad} of 900 trials (5% allowed), largest ratio {mx:.2f}")
okc = True
for _ in range(200):
    w = [random.randint(2, 5) for _ in range(random.randint(2, 6))]; A = arch.seq_join(w).astype(int); r0 = imat(A).rank()
    u, v = random.choice(np.argwhere(A)); A[u, v] = A[v, u] = 0; okc &= imat(A).rank() == r0+2
report("Corollary 9", okc, "200 random connections, exact")
def G_(w): return nx.from_numpy_array(arch.seq_join(w))
L4 = [w for w in itertools.product((1, 2, 3), repeat=4)]
report("Lemma 6.1 (depth 4, widths <= 3)", all(nx.is_isomorphic(G_(a_), G_(b_)) == (a_ == b_ or a_ == b_[::-1]) for a_ in L4 for b_ in L4 if sum(a_) == sum(b_)))
report("Proposition 3(iii)", all(sizes(arch.cenn(m, n)) == (m*n, 4*m*n-3*(m+n)+2) for m in range(2, 9) for n in range(2, 9)))

print("PART H  table values printed in the paper")
REF_2 = {2: [19.5774, 19.5774, 19.6987, 19.6987, 19.7291, 19.7291, 19.7367, 19.7367, 19.7392],
        3: [22.8108, 22.8166, 22.9751, 22.9758, 23.0157, 23.0157, 23.0257, 23.0257, 23.0291],
        4: [24.4222, 24.4318, 24.6121, 24.6132, 24.6587, 24.6588, 24.6702, 24.6702, 24.674],
        5: [25.3873, 25.3995, 25.594, 25.5953, 25.6444, 25.6445, 25.6568, 25.6569, 25.661],
        8: [26.832, 26.849, 27.0662, 27.068, 27.1228, 27.123, 27.1368, 27.1368, 27.1414]}
REF_3 = {'(3,4,2)': [9, 20, 2, 2, 5, 4, 4, 2, 4.472, 8.944, 2, 7, 4.0, 15.4],
        '(3,4,4,2)': [13, 36, 2, 2, 7, 6, 6, 2, 5.753, 14.913, 4, 9, 2.735, 29.7],
        '(3,4,4,4,4,2)': [21, 68, 2, 2, 11, 10, 10, 4, 6.928, 25.048, 6, 15, 1.306, 78.88],
        'PNN(3,3,2)': [12, 24, 2, 2, 6, 6, 6, 4, 4.472, 14.601, 6, 6, 1.268, 43.0],
        'PNN(3,3,2,1)': [13, 27, 2, 2, 7, 6, 6, 3, 4.511, 17.936, 8, 5, 1.714, 43.95],
        'CeNN[4,5]': [20, 55, 4, 4, 6, 14, 10, 4, 6.153, 36.65, 20, 0, 0.945, 99.68],
        'HNN_6': [6, 15, 6, 6, 1, 5, 3, 1, 5.0, 10.0, 6, 0, 6.0, 5.0]}
report("Table 2", TAB_2 == REF_2); report("Table 3", TAB_3 == REF_3)
report("Table S3 (spanning trees)", TAU == {3: [192, 17745, 1612127, 146356224, 13286470095], 4: [2304, 1612127, 1064918960, 698512774464, 457753027631164]})
print(f"\nFAILURES: {FAILS}")
sys.exit(1 if FAILS else 0)
