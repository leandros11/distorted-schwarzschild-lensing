import sys
import sympy as S
x,y,a,s=S.symbols('x y a s', real=True)
U=a*(3*x*x*y*y-x*x-y*y+1)/4
V1=-a*x*(1-y*y)
V2=a*a*(x*x-1)*(1-y*y)*((x*x-1)*(1-y*y)-8*x*x*y*y)/16
ux,uy=S.diff(U,x),S.diff(U,y)
vx=(1-y*y)/(x*x-y*y)*(x*((x*x-1)*ux**2-(1-y*y)*uy**2)-2*y*(x*x-1)*ux*uy+2*x*ux-2*y*uy)
vy=1/(x*x-y*y)*(y*(x*x-1)*((x*x-1)*ux**2-(1-y*y)*uy**2)+2*x*(x*x-1)*(1-y*y)*ux*uy+2*y*(x*x-1)*ux+2*x*(1-y*y)*uy)
assert S.simplify(S.diff(V1+V2,x)-vx)==0 and S.simplify(S.diff(V1+V2,y)-vy)==0
print('Exact vacuum potential residuals:', S.simplify(S.diff(V1+V2,x)-vx), S.simplify(S.diff(V1+V2,y)-vy), flush=True)
print('Harmonic residual:',S.simplify(S.diff((x*x-1)*ux,x)+S.diff((1-y*y)*uy,y)), flush=True)
print('Equatorial missing term:',S.factor(V2.subs({x:2*s-1,y:0})), flush=True)
z=1+S.cos(S.pi/9)
amin=S.simplify((3-2*z)/(4*z*(z-1)*(2*z-1)))
print('critical s, alpha:',z.evalf(14),amin.evalf(14),flush=True)
for av in [-.004,0,.004]:
    roots=[1.5] if av==0 else [float(S.re(r)) for r in S.nroots(3-2*s-4*av*s*(s-1)*(2*s-1)) if abs(float(S.im(r)))<1e-10 and float(S.re(r))>1]
    for r in roots:
        bc=r/(1-1/r)**.5*S.exp(-2*av*r*(1-r))
        print('orbit',av,r,'2b=',float(2*bc),flush=True)
# Differentiate the full four-dimensional metric before taking y=0.
coords=S.symbols('t s y phi', real=True)
t,r,Y,p=coords
u=U.subs({x:2*r-1,y:Y}); v=V1.subs({x:2*r-1,y:Y})
g=[-(1-1/r)*S.exp(2*u),S.exp(2*(v-u))/(1-1/r),r*r*S.exp(2*(v-u))/(1-Y*Y),r*r*(1-Y*Y)*S.exp(-2*u)]
g0=[z.subs(Y,0) for z in g]
d=[[S.diff(z,c).subs(Y,0) for c in coords] for z in g]
dd=[[[S.diff(z,c,c2).subs(Y,0) for c2 in coords] for c in coords] for z in g]
def N(k,i,j): return (d[k][i] if j==k else 0)+(d[k][j] if i==k else 0)-(d[i][k] if i==j else 0)
G=[[[N(k,i,j)/(2*g0[k]) for j in range(4)] for i in range(4)] for k in range(4)]
def dg(k,i,j,l):
    dn=(dd[k][i][l] if j==k else 0)+(dd[k][j][l] if i==k else 0)-(dd[i][k][l] if i==j else 0)
    return dn/(2*g0[k])-N(k,i,j)*d[k][l]/(2*g0[k]**2)
ric=[]
for i in range(4):
    ri=sum(dg(k,i,i,k)-dg(k,i,k,i)+sum(G[k][i][i]*G[l][k][l]-G[l][i][k]*G[k][i][l] for l in range(4)) for k in range(4))
    ric.append(S.simplify(ri/g0[i]))
scalar=sum(ric)
for i in range(4): print('Gmixed',i,S.factor(ric[i]-scalar/2),flush=True)
