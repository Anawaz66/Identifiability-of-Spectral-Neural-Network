"""Symbolic part of the proof of Theorem 9 (needs sympy).  Run: python3 depth4_proof.py"""
from sympy import symbols, expand, factor, Rational as Q
from sympy.polys.fields import field
from sympy import QQ
K, N, S, P, X = field('N S P X', QQ)
A2, A1, A0 = S**2-4*P, -(N*S*X+2*P*S-X**2-N**2*P), S*X**2-N*P*X+P**2     # A2 y^2 + A1 y + A0 = 0
c1, c0 = -A1/A2, -A0/A2
class E:                                       # u + v*y modulo the quadratic
    def __init__(s, u, v=0): s.u, s.v = K(0)+u, K(0)+v
    def __add__(s, o): o = o if isinstance(o, E) else E(o); return E(s.u+o.u, s.v+o.v)
    __radd__ = __add__
    def __neg__(s): return E(-s.u, -s.v)
    def __sub__(s, o): return s+(-(o if isinstance(o, E) else E(o)))
    def __rsub__(s, o): return (-s)+o
    def __mul__(s, o):
        o = o if isinstance(o, E) else E(o); w = s.v*o.v
        return E(s.u*o.u+w*c0, s.u*o.v+s.v*o.u+w*c1)
    __rmul__ = __mul__
y = E(0, 1); yi = E(-c1/c0, 1/c0)              # y = ad
be, s = P*yi, X*yi; r = N-s; T = S-be; U = r*s-T   # bc, b+c, a+d, ab+cd, ac+bd
ee, ff, ef = r*r-4*y, s*s-4*be, T-U            # (a-d)^2, (b-c)^2, (a-d)(b-c)
class R:                                       # w0 + w1 (a-d) + w2 (b-c)
    def __init__(z, *w): z.w = [q if isinstance(q, E) else E(q) for q in (list(w)+[0, 0])[:3]]
    def __add__(z, o): return R(*[i+j for i, j in zip(z.w, o.w)])
    def __mul__(z, o):
        a0, a1, a2 = z.w; b0, b1, b2 = o.w
        return R(a0*b0+a1*b1*ee+a2*b2*ff+(a1*b2+a2*b1)*ef, a0*b1+a1*b0, a0*b2+a2*b0)
h = K(1)/K(2)
a, d, b, c = R(r*h, h), R(r*h, -h), R(s*h, 0, h), R(s*h, 0, -h); p, q = a+c, b+d
def pw(z, k):
    o = R(1)
    for _ in range(k): o = o*z
    return o
D = lambda k: (a*pw(b, k)+b*pw(p, k)+c*pw(q, k)+d*pw(c, k)).w[0]
for k in (0, 1, 2, 3, 4): print(f"D{k}: divided difference =", factor(D(k).v.as_expr()))
C = N*S*X-P*S-4*X**2
assert (D(1).u, D(1).v) == (2*S, K(0)) and (D(2).u, D(2).v) == (N*S-X, K(0))
assert D(3).v == P*C/A0
n_, s_, p_, x_ = symbols('N S P X')
num = (D(4).v*A0**2/P).as_expr()
f = factor(num.subs(p_, x_*(n_*s_-4*x_)/s_)); print("D4 numerator on C = 0:", f)
assert expand(f*s_**3 - (x_**3*(4*n_*s_*x_-s_**3-16*x_**2)*(n_**2*s_**2-20*n_*s_*x_+2*s_**3+68*x_**2))) == 0
a, b, c, d = symbols('a b c d'); al = a*d
v = {n_: a+b+c+d, s_: a*b+b*c+c*d, p_: a*b*c*d, x_: a*d*(b+c)}
quad = (s_**2-4*p_)*al**2-(n_*s_*x_+2*p_*s_-x_**2-n_**2*p_)*al+(s_*x_**2-n_*p_*x_+p_**2)
assert expand(quad.subs(v)) == 0
assert expand(a*b*b*(a+c)+b*c*(a+c)*(b+d)+c*d*(b+d)*c-(s_**2-p_).subs(v)) == 0
print("all identities confirmed")
