"""Recreate Fig. 4 and Table 4. Run this file from any working directory."""

import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PI = math.pi
R_OBS = 5.0
CASES = [(a, inc) for a in (-0.004, 0.0, 0.004) for inc in (0, 45, 90)]
# (number of position angles around full circle, rtol, horizon offset, radial tolerance)
PRODUCTION = (96, 2e-9, 1e-5, 2e-6)
REFINED = (192, 2e-11, 1e-6, 2.5e-7)


def fields(a, r, s, y):
    x = 2*r - 1
    b, c = x*x - 1, s*s
    j = b + (1 - 9*x*x)*y*y
    u = a*(3*x*x*y*y - x*x - y*y + 1)/4
    v = -a*x*c + a*a*b*c*j/16
    ur = a*x*(3*y*y - 1)
    ut = -s*a*y*(3*x*x - 1)/2
    vr = -2*a*c + a*a*x*c*(j + b*(1 - 9*y*y))/4
    vt = -s*(2*a*x*y + a*a*y*b*(-j + c*(1 - 9*x*x))/8)
    return u, v, ur, ut, vr, vt


def trace(a, inc, chi, zeta, settings, outer=8.0, limit=250.0):
    """First horizon or outward sphere event and normalized null residual."""
    _, rtol, offset, _ = settings
    th = math.radians(inc)
    if inc == 0:
        chi = 0.0  # choose a regular meridian at the polar observer
    f0 = 1 - 1/R_OBS
    u, v, *_ = fields(a, R_OBS, math.sin(th), math.cos(th))
    scale = math.exp(v - 2*u)
    tangent = R_OBS*math.sin(zeta)/math.sqrt(f0) if zeta != PI else 0.0
    meridian = chi in (0., PI, 2*PI)
    ell = 0.0 if meridian else tangent*math.sin(th)*math.sin(chi)*math.exp(-2*u)
    ell2 = ell*ell
    initial = (R_OBS, -scale*math.cos(zeta), th, tangent*scale*math.cos(chi))

    def rhs(_, state):
        r, radial, theta, polar = state
        s, y = math.sin(theta), math.cos(theta)
        u, v, ur, ut, vr, vt = fields(a, r, s, y)
        inv = 1/r
        f = 1 - inv
        k = f*inv**2
        kr = (inv**2 - 2*f*inv)*inv**2
        potential = math.exp(2*v - 4*u)
        radial_force = potential*(2*vr - 4*ur) - kr*polar**2
        polar_force = potential*(2*vt - 4*ut)
        if ell2:
            weight = ell2*math.exp(2*v)*(inv/s)**2
            radial_force -= weight*(inv**2 + f*(2*vr - 2*inv))
            polar_force -= weight*f*(2*vt - 2*y/s)
        return f*radial, f*radial_force/2, k*polar, polar_force/2

    def horizon(_, state):
        return state[0] - (1 + offset)

    def sphere(_, state):
        return state[0] - outer

    horizon.terminal = sphere.terminal = True
    horizon.direction, sphere.direction = -1, 1
    sol = solve_ivp(rhs, (0, limit), initial, method="DOP853", rtol=rtol,
                    atol=rtol/100, max_step=2, events=(horizon, sphere))
    if sol.status != 1:
        raise RuntimeError(f"Unresolved ray {a, inc, chi, zeta}: {sol.message}")
    r, radial, theta, polar = sol.y
    s, y = np.sin(theta), np.cos(theta)
    u, v, *_ = fields(a, r, s, y)
    k = (1 - 1/r)/r**2
    kinetic = radial**2 + k*polar**2
    if ell2:
        kinetic += k*ell2*np.exp(2*v)/s**2
    potential = np.exp(2*v - 4*u)
    error = np.max(np.abs(kinetic - potential)/(kinetic + potential))
    return bool(sol.t_events[0].size), float(error)


def edge(a, inc, chi, settings, outer=8., limit=250., tolerance=None):
    width = tolerance or settings[3]
    lo, hi = 0., 1.25
    rays = 2
    in_cap, err1 = trace(a, inc, chi, lo, settings, outer, limit)
    out_cap, err2 = trace(a, inc, chi, hi, settings, outer, limit)
    if not in_cap or out_cap:
        raise ValueError(f"Invalid central-edge bracket {a, inc, chi, outer}")
    worst = max(err1, err2)
    while hi - lo > width:
        mid = (hi + lo)/2
        captured, error = trace(a, inc, chi, mid, settings, outer, limit)
        worst = max(worst, error)
        if captured:
            lo = mid
        else:
            hi = mid
        rays += 1
    return lo, hi, worst, rays


def curve(task):
    a, inc, settings = task
    chi = np.linspace(0., PI, settings[0]//2 + 1)
    if inc == 0:
        edges = [edge(a, inc, 0., settings)] * len(chi)
    else:
        edges = [edge(a, inc, float(c), settings) for c in chi]
    zeta = np.array([(e[0] + e[1])/2 for e in edges])
    x = zeta*np.sin(chi)
    y = zeta*np.cos(chi)
    # All vertical extrema in these configurations are at meridional tips.
    if np.argmax(y) != 0 or np.argmin(y) != len(y)-1:
        raise ValueError("An interior vertical extremum requires refinement")

    @lru_cache(None)
    def tight_radius(c):
        lo, hi, *_ = edge(a, inc, c, settings, tolerance=2e-9)
        return (lo+hi)/2

    if inc == 45 and a:
        i = int(np.argmax(x))
        opt = minimize_scalar(lambda c: -tight_radius(c)*math.sin(c),
                              bounds=(chi[i-1],chi[i+1]), method="bounded",
                              options={"xatol": 1e-6})
        if not opt.success:
            raise RuntimeError(opt.message)
        xmax = -opt.fun
    else:
        xmax = x[len(x)//2]
    omega = 2*np.trapezoid(1-np.cos(zeta), chi)
    spans = dict(HX=float(np.degrees(2*xmax)), HY=float(np.degrees(y[0]-y[-1])),
                 Yc=float(np.degrees((y[0]+y[-1])/2)), Omega=float(omega))
    return dict(a=a, inclination=inc, settings=settings, **spans,
                max_null_residual=max(e[2] for e in edges),
                samples=[[float(c), e[0], e[1]] for c, e in zip(chi, edges)])


def survey(task):
    a, inc = task
    rows = []
    for angle in range(16):
        chi = 2*PI*angle/16
        for radius in range(19):
            zeta = PI*radius/18
            captured, _ = trace(a, inc, chi, zeta, PRODUCTION, limit=500.)
            rows.append((chi, zeta, int(captured)))
    return a, inc, rows


def sensitivity(case):
    a, inc = case
    results = []
    for chi in (0., PI/4, PI/2, PI):
        bins = [edge(a, inc, chi, PRODUCTION, outer=b, limit=500.)[:2] for b in (7.,8.,9.)]
        results.append(dict(a=a, inclination=inc, chi=chi, bins=bins))
    return results


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(fields)
        writer.writerows(rows)


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#155983", "#353535", "#B4501A")
    patterns = ("-", (0, (3, 2)), (0, (6, 1.5, 1.2, 1.5)))
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1,3, figsize=(7.15,2.85), sharex=True, sharey=True)
        for ax, inc in zip(axes,(0,45,90)):
            for row, color, pattern in zip((r for r in rows if r["inclination"] == inc), colors, patterns):
                chi, lo, hi = np.array(row["samples"]).T
                zeta = np.degrees((lo + hi)/2)
                x, y = zeta*np.sin(chi), zeta*np.cos(chi)
                ax.plot(np.r_[x,-x[-2::-1]],np.r_[y,y[-2::-1]], color=color, ls=pattern,
                        lw=1.6, label=rf'$\alpha={row["a"]:+.3f}$' if row["a"] else r'$\alpha=0$')
            ax.axhline(0, color=".82", lw=.55, zorder=0)
            ax.axvline(0, color=".82", lw=.55, zorder=0)
            ax.set(aspect="equal", xlim=(-43,43), ylim=(-43,43), xticks=(-30,0,30),
                   yticks=(-30,0,30), xlabel=r"$X$ [deg]", title=rf"$\theta_{{\rm o}}={inc}^\circ$")
            ax.tick_params(direction="in")
        axes[0].set_ylabel(r"$Y$ [deg]")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
        fig.subplots_adjust(left=.085,right=.99,top=.89,bottom=.26,wspace=.16)
        fig.savefig(PROJECT/"figures"/"inclinations.pdf", bbox_inches="tight", pad_inches=.025)
        plt.close(fig)


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [(a,i,s) for s in (PRODUCTION, REFINED) for a,i in CASES]
        curves = list(pool.map(curve, jobs))
        surveys = list(pool.map(survey, [(a,i) for a,i in CASES if a]))
        boundaries = sum(pool.map(sensitivity, [(0.004,45),(-0.004,90)]), [])
    rows = curves[:len(CASES)]
    refined = curves[len(CASES):]
    lookup = {(r["a"],r["inclination"]):r for r in rows}
    checks = []
    for a, inc, rays in surveys:
        samples = np.array(lookup[a, inc]["samples"])
        for chi, zeta, captured in rays:
            half_chi = min(chi, 2*PI-chi)
            _, lo, hi = samples[np.argmin(abs(samples[:,0] - half_chi))]
            if lo <= zeta <= hi or captured != (zeta < lo):
                raise ValueError(f"Survey differs from central boundary: {a,inc,chi,zeta}")
            checks.append((a,inc,chi,zeta,captured))
    assert all(len(set(tuple(b) for b in item["bins"])) == 1 for item in boundaries)
    exact_zeta = math.asin(math.sqrt(27*(1-1/R_OBS)/(4*R_OBS**2)))
    for r in curves:
        if r["a"] == 0.:
            assert all(lo <= exact_zeta <= hi for _,lo,hi in r["samples"])
        if r["inclination"] == 90:
            from scipy.optimize import brentq
            a = r["a"]
            ring = brentq(lambda t: 2*t-3+4*a*t*(t-1)*(2*t-1),1.,2.)
            h = lambda t: (t-1)*math.exp(-4*a*t*(t-1))/t**3
            analytic = math.asin(math.sqrt(h(R_OBS)/h(ring)))
            _,lo,hi = r["samples"][len(r["samples"])//2]
            assert lo <= analytic <= hi
    # Table 4 uses the refined measurements and the exact undistorted circle.
    # Keep both numerical resolutions intact in the diagnostics file.
    published = [dict(r) for r in refined]
    for r in published:
        if r["a"] == 0:
            diameter = 2 * math.degrees(exact_zeta)
            r.update(HX=diameter, HY=diameter, Yc=0., Omega=2*PI*(1-math.cos(exact_zeta)))
    fields = ("a","inclination","HX","HY","Yc","Omega","max_null_residual")
    write_csv(HERE/"inclination_table.csv",fields,([r[f] for f in fields] for r in published))
    write_csv(HERE/"inclination_survey.csv",("a","inclination_deg","chi_rad","zeta_rad","captured"),checks)
    with (PROJECT/"inclination_rows.tex").open("w",encoding="ascii") as out:
        out.write(r"\newcommand{\InclinationRows}{%" + "\n")
        for r in published:
            value = f'{r["a"]:+.3f}' if r["a"] else "0"
            out.write(rf'\({value}\) & {r["inclination"]} & {r["HX"]:.3f} & {r["HY"]:.3f} & '
                      f'{r["Yc"]:.3f} & {r["Omega"]:.6f} ' + r'\\' + '\n')
        out.write("}\n")
    diagnostics = dict(production=rows, refined=refined, boundary_sensitivity=boundaries,
                       schwarzschild_omega=2*PI*(1-math.cos(exact_zeta)),
                       survey_rays=len(checks), survey_disagreements=0,
                       refinement_max_abs={f:max(abs(r[f]-t[f]) for r,t in zip(rows,refined))
                                           for f in ("HX","HY","Yc","Omega")})
    (HERE/"inclination_checks.json").write_text(json.dumps(diagnostics,indent=2),encoding="utf-8")
    figure(rows)
    print(diagnostics["refinement_max_abs"], flush=True)


if __name__ == "__main__":
    main()
