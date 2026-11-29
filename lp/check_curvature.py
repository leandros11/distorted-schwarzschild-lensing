"""Four-dimensional curvature at linear order in the quadrupole, with r_s=1.

Analytic metric derivatives through second order; no field equations used.
The a derivative is evaluated by complex step and checked by central differences.
"""
import json
from pathlib import Path
import numpy as np


def metric_derivatives(r, th, a):
    s, c = np.sin(th), np.cos(th)
    f = 1 - 1/r
    U = a*(2*c*c*(r-.5)**2-r*(r-1)*s*s)
    V = -2*a*(r-.5)*s*s
    W = V-U
    ur = a*(2*r-1)*(3*c*c-1)
    ut = -2*a*s*c*(3*r*r-3*r+.5)
    urr = 2*a*(3*c*c-1)
    utt = -2*a*(c*c-s*s)*(3*r*r-3*r+.5)
    urt = -6*a*(2*r-1)*s*c
    vr, vt = -2*a*s*s, -4*a*(r-.5)*s*c
    vrr, vtt, vrt = 0*a, -4*a*(r-.5)*(c*c-s*s), -4*a*s*c
    wr, wt = vr-ur, vt-ut
    wrr, wtt, wrt = vrr-urr, vtt-utt, vrt-urt
    F = 1/(r*(r-1))
    Fp = -(2*r-1)/(r*r*(r-1)**2)
    g = np.array([-f*np.exp(2*U),np.exp(2*W)/f,
                  r*r*np.exp(2*W),r*r*s*s*np.exp(-2*U)],dtype=complex)
    L = np.zeros((4,4),dtype=complex)
    L[1] = [F+2*ur,2*wr-F,2/r+2*wr,2/r-2*ur]
    L[2] = [2*ut,2*wt,2*wt,2*c/s-2*ut]
    L2 = np.zeros((4,4,4),dtype=complex)
    L2[1,1] = [Fp+2*urr,2*wrr-Fp,-2/r**2+2*wrr,-2/r**2-2*urr]
    L2[2,2] = [2*utt,2*wtt,2*wtt,-2/s**2-2*utt]
    L2[1,2] = [2*urt,2*wrt,2*wrt,-2*urt]
    L2[2,1] = L2[1,2]
    dg = np.zeros((4,4,4),dtype=complex)
    ddg = np.zeros((4,4,4,4),dtype=complex)
    for i in range(4):
        dg[:,i,i] = g[i]*L[:,i]
        ddg[:,:,i,i] = g[i]*(L2[:,:,i]+np.outer(L[:,i],L[:,i]))
    return g,dg,ddg


def curvature(r, th, a):
    g,dg,ddg = metric_derivatives(r,th,a)
    G = np.zeros((4,4,4),dtype=complex)
    dG = np.zeros((4,4,4,4),dtype=complex)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                B = dg[j,i,k]+dg[k,i,j]-dg[i,j,k]
                G[i,j,k] = B/(2*g[i])
                for l in range(4):
                    dG[l,i,j,k] = (ddg[l,j,i,k]+ddg[l,k,i,j]-ddg[l,i,j,k])/(2*g[i])-dg[l,i,i]*B/(2*g[i]**2)
    R = np.zeros((4,4,4,4),dtype=complex)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                for l in range(4):
                    R[i,j,k,l] = dG[k,i,l,j]-dG[l,i,k,j]+sum(G[i,k,e]*G[e,l,j]-G[i,l,e]*G[e,k,j] for e in range(4))
    Rlow = g[:,None,None,None]*R
    denom = g[:,None,None,None]*g[None,:,None,None]*g[None,None,:,None]*g[None,None,None,:]
    kretsch = np.sum(Rlow*Rlow/denom)
    ricci = np.einsum('abad->bd',R)
    symmetry_error = np.max(np.abs(Rlow+Rlow.swapaxes(0,1)))/(1+np.max(np.abs(Rlow)))
    return kretsch,ricci,float(symmetry_error)


def main():
    rows=[]
    for r in [1.01,1.5,2.,5.,10.]:
        bg=12/r**6
        K0,_,sym = curvature(r,np.pi/2,0.)
        deriv = curvature(r,np.pi/2,1e-25j)[0].imag/1e-25/bg
        central = (curvature(r,np.pi/2,1e-7)[0]-curvature(r,np.pi/2,-1e-7)[0]).real/(2e-7*bg)
        manuscript_coeff = 4*(r**3+1.5*r-1)
        rows.append(dict(r=r,schwarzschild_rel_error=float(abs(K0/bg-1)),symmetry_error=sym,
            linear_coefficient=float(deriv),central_coefficient=float(central),eq8_coefficient=manuscript_coeff,
            full_relative_shift_plus=float((curvature(r,np.pi/2,1e-4)[0]/bg-1).real),
            full_relative_shift_minus=float((curvature(r,np.pi/2,-1e-4)[0]/bg-1).real)))
    angular=[]
    for th in [.3,.7,1.1,np.pi/2]:
        r=1.0001
        coeff=curvature(r,th,1e-25j)[0].imag/1e-25/(12/r**6)
        angular.append(dict(theta=th,coefficient_near_horizon=float(coeff),horizon_gaussian_prediction=float(6-12*np.cos(th)**2)))
    ricci_derivative=curvature(2.,.7,1e-25j)[1].imag/1e-25
    result={'r_s':1,'equator':rows,'horizon_limit_check':angular,
            'max_linear_ricci_component':float(np.max(np.abs(ricci_derivative)))}
    assert max(x['schwarzschild_rel_error'] for x in rows)<1e-10
    assert max(abs(x['linear_coefficient']/x['eq8_coefficient']-1) for x in rows)<1e-9
    assert max(x['symmetry_error'] for x in rows)<1e-10
    Path(__file__).with_name('curvature_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()

