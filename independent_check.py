"""Second check of Theorems 8-11, Corollary 9 and Proposition S2.
Uses networkx constructions and none of the other files.  Run: python3 independent_check.py"""
import networkx as nx, itertools, random, math, numpy as np
random.seed(11); rng=np.random.default_rng(11)
def G(w):
    g=nx.Graph(); L=[[(i,j) for j in range(k)] for i,k in enumerate(w)]
    for l in L: g.add_nodes_from(l)
    for a,b in zip(L,L[1:]): g.add_edges_from(itertools.product(a,b))
    return g
from flint import fmpz_mat
M=lambda g:nx.to_numpy_array(g,dtype=int)
Lap=lambda A:np.diag(A.sum(0))-A
cp=lambda A:str(fmpz_mat(A.tolist()).charpoly())
# Thm 9 from full matrices
from collections import defaultdict
D=defaultdict(list);c=0
for w in itertools.product(range(1,8),repeat=4):
    if w<=w[::-1]:
        A=M(G(w));D[cp(A),cp(Lap(A))].append(w);c+=1
assert c==1225 and all(len(v)==1 for v in D.values()),'Theorem 9 failed'
print('T9: no coincidence among',c,'graphs')
# Thm 10 with isomorphism test
ok=n=0
for _ in range(60):
    a,b=random.sample(range(1,7),2);x,y=random.sample(range(1,7),2)
    g,h=G((a,b,x,a,b,y,a,b)),G((a,b,y,a,b,x,a,b));A,B=M(g),M(h);n+=1
    ok+=cp(A)==cp(B) and cp(Lap(A))==cp(Lap(B)) and not nx.is_isomorphic(g,h)
assert ok==n==60,'Theorem 10 failed'
print('T10: all 60 pairs passed')
g,h=G((2,3,3,2,3,2,1,3,6)),G((3,3,2,3,3,1,2,3,5));assert cp(M(g))==cp(M(h)) and cp(Lap(M(g)))==cp(Lap(M(h))) and not nx.is_isomorphic(g,h),'depth 9 pair failed'
print('depth 9 pair: passed')
# Thm 8 with king graph from networkx strong product, high precision
for m in (3,6,7):
    e=[]
    for k in (30,60,90):
        K=nx.strong_product(nx.path_graph(m),nx.path_graph(k));ev=np.linalg.eigvalsh(nx.laplacian_matrix(K).toarray().astype(float))[1]
        d=2-2*math.cos(math.pi/k);e.append(round(float(k**5*(ev-(3-2/m)*d+(m-1)*(m-2)/(9*m*m)*d*d)),2))
    assert max(map(abs,e))<20 and abs(e[2]-e[1])<abs(e[1]-e[0]),'Theorem 8 failed'
    print('T8: m =',m,' n^5*error at n = 30, 60, 90:',e)
# Thm 11, Cor 9
rk=lambda A:fmpz_mat(A.tolist()).rank();ok=0
for _ in range(300):
    w=[random.randint(2,6) for _ in range(random.randint(2,6))];g=G(w);sf=[(i,random.randrange(k)) for i,k in enumerate(w)]
    E=[e for e in g.edges if e[0] not in sf and e[1] not in sf];F=random.sample(E,random.randint(1,len(E)))
    f=nx.Graph();f.add_nodes_from(g);f.add_edges_from(F);h=g.copy();h.remove_edges_from(F)
    ok+=rk(M(h))==2*(len(w)//2)+rk(M(f))
assert ok==300,'Theorem 11 failed'
print('T11: all 300 checks passed')
ok=0
for _ in range(100):
    w=[random.randint(2,5) for _ in range(random.randint(2,6))];g=G(w);r=rk(M(g));g.remove_edge(*random.choice(list(g.edges)));ok+=rk(M(g))==r+2
assert ok==100,'Corollary 9 failed'
print('C9: all 100 checks passed')
# condition of Thm 11 needed?
g=G((2,2));g2=g.copy();g2.remove_edges_from(list(g.edges));assert rk(M(g2))==0
print('T11: the assumption is needed (all edges removed: rank 0)')
# Prop S2
fail=t=0;tight=[]
for w in ((20,)*6,(5,30,10,8),(12,)*4):
  A=M(G(w));N=len(A);ev=np.linalg.eigvalsh(A);De=A.sum(0).max()
  for p in (.1,.5,.9):
    for _ in range(100):
      U=np.triu(rng.random((N,N))<p,1);B=A*(U+U.T);l=math.log(2*N/.05);b=math.sqrt(2*p*(1-p)*De*l)+2/3*l
      x=abs(np.linalg.eigvalsh(B)-p*ev).max();fail+=x>b;t+=1;tight.append(x/b)
assert fail<=.05*t,'Proposition S2 failed'
print('S2: bound exceeded in',fail,'of',t,'trials (5% allowed); largest ratio',round(float(max(tight)),2))
print('independent check: all passed')
