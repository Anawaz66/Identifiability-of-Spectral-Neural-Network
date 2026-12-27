"""Exact confirmation of the pairs exported by enumerate.c (Section S7).
Run: python3 confirm_pairs.py pairs8.txt pairs9.txt
For every pair, the characteristic polynomials of the full adjacency and Laplacian matrices are computed
in integer arithmetic and compared, and the graphs are checked to be non-isomorphic (Lemma 6.1).
Every pair of depth 8 must belong to the family (a,b,c,a,b,d,a,b), (a,b,d,a,b,c,a,b) of Theorem 10(ii)."""
import sys
from flint import fmpz_mat
import architectures as arch

def in_family(u, v):
    for p in (u, u[::-1]):
        for q in (v, v[::-1]):
            a, b, c, d = p[0], p[1], p[2], p[5]
            if p == (a, b, c, a, b, d, a, b) and q == (a, b, d, a, b, c, a, b) and a != b and c != d:
                return True
    return False

def poly(M): return fmpz_mat([[int(x) for x in r] for r in M]).charpoly()

for name in sys.argv[1:]:
    pairs = [tuple(tuple(map(int, w.split(","))) for w in line.split()) for line in open(name) if line.strip()]
    fam = 0; depth = None
    for u, v in pairs:
        A, B = arch.seq_join(u), arch.seq_join(v); depth = len(u)
        assert len(u) == len(v) and u != v and u != v[::-1], (u, v)
        assert poly(A) == poly(B), ("adjacency", u, v)
        assert poly(arch.laplacian(A)) == poly(arch.laplacian(B)), ("Laplacian", u, v)
        fam += depth == 8 and in_family(u, v)
    if depth == 8: assert fam == len(pairs), "a pair of depth 8 is outside the family"
    assert len(set(pairs)) == len(pairs)
    print(f"{name}: all {len(pairs)} pairs confirmed exactly" + (f", {fam} in the family of Theorem 10(ii)" if depth == 8 else ""))
