import sys,json
from pathlib import Path
import sympy as S
a,x,y,s=S.symbols('a x y s', real=True)
alpha=(2-x)/(x*(x*x-1))
polar=2+2*a*(3*x*x-1)
assert S.factor(polar.subs(a,alpha)+4*(x**3-3*x*x+1)/(x*(x*x-1)))==0
F=(1-y*y)*S.exp(-a*y*y)
K=-S.exp(2*a)*S.diff(F,y,2)/2
Ktest=S.exp(a*(2-y*y))*(1+a-(5*a+2*a*a)*y*y+2*a*a*y**4)
assert S.simplify(K-Ktest)==0
su=S.Rational(3,2)-3*a
V=a*(1-2*s)+a*a*s*s*(s-1)**2
logwpp=-1/(s-1)**2+3/s**2-8*a
abar2=2*S.exp(2*V)/(s*(s-1)*(-logwpp))
assert S.simplify(S.diff(abar2.subs(s,su),a).subs(a,0))==-15
import recalculate as R
import numpy as np
checks=[]
for av in [-.004,0,.004]:
    ru,bc=R.ring(av)
    u,v,*_=R.potentials(ru,np.pi/2,av)
    analytic=np.sqrt(2*np.exp(2*v)/(ru*(ru-1)*(-R.logwpp(ru,av))))
    # Estimate the logarithmic coefficient using pairs of near-critical rays.
    q1=R.integrals_b(bc*(1+1e-6),av,eps=1e-11)
    q2=R.integrals_b(bc*(1+1e-7),av,eps=1e-11)
    estimated=(q2['Phi']-q1['Phi'])/np.log(10)
    checks.append(dict(alpha=av,analytic_abar=analytic,estimated_abar=estimated,relative_difference=(estimated-analytic)/analytic))
    assert abs((estimated-analytic)/analytic)<2e-5
    # Full initialization and pole cases must satisfy the normalized constraint.
    for inc in [0,np.pi/4,np.pi/2]:
        for chi in [0,.7,1.5,np.pi]:
            r=R.trace(av,inc,.8,chi)
            assert r['fate'] in ['boundary','capture'] and r['residual']<1e-6
R.save_json('strong_deflection_checks.json',checks)
print('PASS: horizon curvature, polar stability, first-order strong coefficient, numerical strong-deflection limit, launch constraints')
print(json.dumps(checks,indent=2))
