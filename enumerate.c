/* enumerate.c -- search for layered graphs with equal spectra (Section 6).
   Usage:  gcc -O3 enumerate.c -o enumerate ;  ./enumerate L1 L2 NMAX [pairs.txt]
   Lists all width sequences up to reversal with L1 <= depth <= L2 and order <= NMAX (NMAX < 200),
   evaluates both characteristic polynomials at a fixed point modulo the prime 2^61-1,
   sorts, and counts equal values.  Equal spectra always give equal values, so "0" is a proof that
   there is no coincidence.  With a file name as the fourth argument, every pair that
   agrees in both values is written to that file; confirm_pairs.py then checks these pairs exactly. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
typedef unsigned __int128 u128; typedef uint64_t u64;
static const u64 M=2305843009213693951ULL; // 2^61-1
static inline u64 mul(u64 a,u64 b){u128 t=(u128)a*b;u64 r=(u64)(t&M)+(u64)(t>>61);return r>=M?r-M:r;}
static inline u64 sub(u64 a,u64 b){return a>=b?a-b:a+M-b;}
static u64 pw(u64 a,int k){u64 r=1;while(k){if(k&1)r=mul(r,a);a=mul(a,a);k>>=1;}return r;}
static const u64 X=1234567890123456789ULL%2305843009213693951ULL;
typedef struct{u64 a,l;unsigned char w[9];}R; static R*r;static long n=0,cap=0;static int w[12];
static u64 pt[200][200];
static void rec(int N,int L){
 int i; for(i=0;i<L-1-i;i++){if(w[i]<w[L-1-i])break;if(w[i]>w[L-1-i])return;}
 u64 p=1,q=X; for(i=0;i<L-1;i++){u64 t=sub(mul(X,q),mul(w[i]*w[i+1],p));p=q;q=t;}
 u64 A=mul(q,pw(X,N-L)); u64 g=1; p=1;q=0;
 for(i=0;i<L;i++){int d=(i?w[i-1]:0)+(i<L-1?w[i+1]:0);g=mul(g,pt[d][w[i]-1]);
  u64 xd=sub(X,d); u64 t; if(i==0)t=xd; else t=sub(mul(xd,q),mul(w[i-1]*w[i],p)); if(i==0){p=1;}else p=q; q=t;}
 if(n==cap){cap=cap?cap*2:1<<20;r=realloc(r,cap*sizeof(R));}
 r[n].a=A;r[n].l=mul(q,g);for(i=0;i<9;i++)r[n].w[i]=i<L?w[i]:0;n++;}
static void go(int i,int left,int L,int N){if(i==L-1){w[i]=left;rec(N,L);return;}for(int v=1;v<=left-(L-1-i);v++){w[i]=v;go(i+1,left-v,L,N);}}
static int ca(const void*x,const void*y){const R*a=x,*b=y;return a->a<b->a?-1:a->a>b->a;}
static int cl(const void*x,const void*y){const R*a=x,*b=y;if(a->l!=b->l)return a->l<b->l?-1:1;return ca(x,y);}
static void pr(FILE*f,R*a){for(int i=0;i<9&&a->w[i];i++)fprintf(f,i?",%d":"%d",a->w[i]);fprintf(f," ");}
int main(int c,char**v){if(c<4){fprintf(stderr,"usage: enumerate L1 L2 NMAX [pairs.txt]\n");return 2;}int L1=atoi(v[1]),L2=atoi(v[2]),NM=atoi(v[3]);
 for(int d=0;d<200;d++)for(int k=0;k<200;k++)pt[d][k]=pw(sub(X,d),k);
 for(int L=L1;L<=L2;L++)for(int N=L;N<=NM;N++)go(0,N,L,N);
 long A=0,Lc=0,J=0; FILE*f=c>4?fopen(v[4],"w"):NULL;
 qsort(r,n,sizeof(R),ca);for(long i=1;i<n;i++)A+=r[i].a==r[i-1].a;
 qsort(r,n,sizeof(R),cl);
 for(long i=1;i<n;i++)if(r[i].l==r[i-1].l){Lc++;if(r[i].a==r[i-1].a){J++;if(f){pr(f,r+i-1);pr(f,r+i);fprintf(f,"\n");}}}
 if(f)fclose(f);
 printf("depth %d-%d N<=%d: %ld graphs, A %ld, L %ld, joint %ld\n",L1,L2,NM,n,A,Lc,J);return 0;}
