"""Checks of the component ray equations and the angular curvature coefficient.

From the project root run python reproduce/check_geodesics_curvature.py.
Works in r_s=1 units. The regular test points avoid polar coordinate singularities.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lp"))
from check_curvature import curvature


def field(position, a):
    r, theta, _ = position
    x, y = 2*r - 1, np.cos(theta)
    t = (x*x-1)*(1-y*y)
    z = x*x*y*y
    u = a*(3*z-x*x-y*y+1)/4
    v = -a*x*(1-y*y) + a*a*t*(t-8*z)/16
    f = 1-1/r
    lapse = np.sqrt(f)*np.exp(u)
    inverse = np.array([f*np.exp(-2*(v-u)), np.exp(-2*(v-u))/r**2,
                        np.exp(2*u)/(r*np.sin(theta))**2])
    return lapse, inverse


def gradient(fun, x):
    directions = np.eye(len(x))*1e-24j
    return np.array([fun(x+d).imag/1e-24 for d in directions])


def component_flow(position, momentum, a):
    r, theta, _ = position
    x, y = 2*r-1, np.cos(theta)
    t, z = (x*x-1)*(1-y*y), x*x*y*y
    dt = np.array([2*x*(1-y*y), -2*y*(x*x-1)])
    dz = np.array([2*x*y*y, 2*y*x*x])
    du = a*np.array([x*(3*y*y-1), y*(3*x*x-1)])/2
    dv = a*np.array([y*y-1, 2*x*y]) + a*a*((t-4*z)*dt-4*t*dz)/8
    jacobian = np.array([2, -np.sin(theta)])
    ur, ut = du*jacobian
    dr, dtheta = (dv-du)*jacobian
    lapse, inverse = field(position, a)
    wr, wt, wp = inverse*momentum**2
    p2 = wr+wt+wp
    factor = lapse/np.sqrt(p2)
    radial = -(p2+wr)/(2*r*(r-1))-(p2+wp)*ur+(wr+wt)*dr+(wt+wp)/r
    polar = -(p2+wp)*ut+(wr+wt)*dtheta+wp/np.tan(theta)
    return factor*np.r_[inverse*momentum, radial, polar, 0.]


def h_time(z, a):
    lapse, inverse = field(z[:3], a)
    return lapse*np.sqrt(np.dot(inverse, z[3:]**2))


def h_affine(z, a, energy):
    lapse, inverse = field(z[:3], a)
    return (np.dot(inverse, z[3:]**2)-(energy/lapse)**2)/2


def hamiltonian_flow(fun, state):
    hq, hp = np.split(gradient(fun, state), 2)
    return np.r_[hp, -hq]


def main():
    curvature_errors, force_errors, path_errors = [], [], []
    for r in (1.05, 1.5, 2., 5., 10.):
        for theta in (.12, .45, .97, np.pi/2, 2.15):
            actual = curvature(r, theta, 1e-24j)[0].imag/1e-24/(12/r**6)
            exact = (4*r**3 + 6*r - 4)-(12*r**3+6*r-6)*np.cos(theta)**2
            curvature_errors.append(abs(actual-exact)/max(1, abs(exact)))
    for a in (-.004, 0., .004):
        for r in (1.15, 1.9, 5.):
            for theta in (.35, 1.1, np.pi/2):
                z = np.array([r, theta, .1, -.65, .46, .73])
                energy = h_time(z, a)
                lapse, _ = field(z[:3], a)
                direct = component_flow(z[:3], z[3:], a)
                reduced = hamiltonian_flow(lambda x: h_time(x, a), z)
                affine = hamiltonian_flow(lambda x: h_affine(x, a, energy), z)
                for comparison in (reduced, affine*lapse**2/energy):
                    force_errors.append(np.max(abs(direct-comparison)/(1+abs(direct))))
        # Stop both trajectories at the same coordinate time on an inclined ray.
        z0 = np.array([5., .8, .2, -.65, .46, .73])
        energy = h_time(z0, a)
        end_time = 1.5
        def rhs_affine(_, state):
            z = state[:6]
            lapse, _ = field(z[:3], a)
            return np.r_[hamiltonian_flow(lambda x: h_affine(x, a, energy), z),
                         energy/lapse**2]
        def event(_, state):
            return state[-1]-end_time
        event.terminal = True
        tol = dict(method="DOP853", rtol=1e-12, atol=1e-14)
        coord = solve_ivp(lambda _, y: component_flow(y[:3], y[3:], a),
                          (0, end_time), z0, **tol)
        aff = solve_ivp(rhs_affine, (0, 10.), np.r_[z0, 0.], events=event, **tol)
        assert coord.success and aff.status == 1
        path_errors.append(max(abs(aff.y_events[0][0,:6]-coord.y[:,-1])))
    print("Curvature (25 sites), maximum scaled residual:", max(curvature_errors))
    print("Time/affine forces (27 states), maximum scaled residual:", max(force_errors))
    print("Time/affine paths (3 rays), maximum absolute endpoint residual:", max(path_errors))
    assert max(curvature_errors)<1e-10 and max(force_errors)<1e-12 and max(path_errors)<1e-10


if __name__ == "__main__":
    main()
