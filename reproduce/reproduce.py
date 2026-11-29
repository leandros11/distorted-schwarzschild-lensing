"""Rebuild the tables, figures and numerical checks for the equatorial draft.

Run from any directory: python reproduce.py
Requires mpmath, numpy, scipy and matplotlib. All distances and times use r_s=1.
"""

import csv
import json
import math
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
if (PROJECT/"project"/"main.tex").is_file():
    PROJECT = PROJECT/"project"
FIGURES = PROJECT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
M = mp.mpf
mp.mp.dps = 50
DISTORTIONS = ("-0.004", "-0.002", "0", "0.002", "0.004")
PLOTTED = ("-0.004", "0", "0.004")
CONFIGURATIONS = ((3, 3), (3, 5), (3, 10), (5, 5), (10, 10))
EXPONENTS = (3, 5, 7, 9, 11, 13)


class EquatorialMetric:
    """Exact metric and finite integrals, using the Nov 8 regularization."""

    def __init__(self, a):
        self.a = M(a)
        self.m = mp.findroot(
            lambda r: 2*r - 3 + 4*self.a*r*(r-1)*(2*r-1), M("1.5")
        )
        self.hm = self.h(self.m)
        self.dc = 1/mp.sqrt(self.hm)
        self.k = ((self.m-1)**-2 - 3*self.m**-2 + 8*self.a)/2
        assert self.k > 0 and 1 < self.m < 2
        self.coefficient = {
            kind: self.n(self.m, kind)/mp.sqrt(self.k) for kind in ("phi", "time")
        }

    def u(self, r):
        return -self.a*r*(r-1)

    def v(self, r, linear=False):
        v1 = -2*self.a*(r-M("0.5"))
        return v1 if linear else v1 + self.a**2*r**2*(r-1)**2

    def lapse2(self, r):
        r = M(r)
        return (1-1/r)*mp.exp(2*self.u(r))

    def circumferential(self, r):
        return r*mp.exp(-self.u(r))

    def h(self, r):
        r = M(r)
        return (r-1)/r**3*mp.exp(4*self.u(r))

    def dlogh(self, r):
        return 1/(r-1) - 3/r - 4*self.a*(2*r-1)

    def delta_logh(self, r, shift):
        return (
            mp.log1p(shift/(r-1)) - 3*mp.log1p(shift/r)
            - 4*self.a*shift*(2*r-1+shift)
        )

    def n(self, r, kind, linear=False):
        if kind == "phi":
            return self.dc*mp.exp(self.v(r, linear)+2*self.u(r))/r**2
        return mp.exp(self.v(r, linear))/self.lapse2(r)

    def critical_q(self, shift):
        m = self.m
        if abs(shift) < M("1e-8"):
            correction = sum(
                (-1)**(j+1)*shift**j/M(j)*((m-1)**-j - 3*m**-j)
                for j in range(3, 10)
            )
            delta = -self.k*shift**2 + correction
        else:
            delta = self.delta_logh(m, shift) - self.dlogh(m)*shift
        return -mp.expm1(delta)

    def critical_endpoint(self, endpoint, kind):
        length = M(endpoint)-self.m
        coefficient = self.coefficient[kind]
        assert length > 0 and self.critical_q(length) > 0
        logh3 = 2/(self.m-1)**3 - 6/self.m**3
        at_zero = coefficient * (
            mp.diff(lambda r: mp.log(self.n(r, kind)), self.m) + logh3/(12*self.k)
        )

        def regular(shift):
            if abs(shift) < M("1e-17"):
                return at_zero
            return self.n(self.m+shift, kind)/mp.sqrt(self.critical_q(shift)) - coefficient/shift

        return (mp.quad(regular, [0, length/10, length])
                + coefficient*mp.log(length*mp.sqrt(2*self.k)))

    def clock_endpoint(self, endpoint):
        length = M(endpoint)-self.m
        return mp.quad(
            lambda s: self.n(self.m+s, "time")*mp.sqrt(self.critical_q(s)),
            [0, length/10, length],
        )

    @lru_cache(maxsize=2048)
    def turning_point(self, epsilon):
        delta = mp.sqrt(2*epsilon/self.k)
        return self.m + mp.findroot(
            lambda s: self.delta_logh(self.m, s) + 2*mp.log1p(epsilon),
            (M("0.9")*delta, M("1.1")*delta),
        )

    @lru_cache(maxsize=4096)
    def leg(self, endpoint, epsilon, kind, linear=False):
        endpoint = M(endpoint)
        turning = self.turning_point(epsilon)
        assert self.m < turning < endpoint
        assert self.h(endpoint)*(1+epsilon)**2 < self.hm
        factor = 1+epsilon if kind == "phi" else 1

        def integrand(z):
            if abs(z) < M("1e-19"):
                return 2*factor*self.n(turning, kind, linear)/mp.sqrt(-self.dlogh(turning))
            numerator = self.n(turning+z*z, kind, linear)*factor
            return 2*z*numerator/mp.sqrt(-mp.expm1(self.delta_logh(turning, z*z)))

        end = mp.sqrt(endpoint-turning)
        scale = mp.sqrt(turning-self.m)
        knots = [z for z in (scale/10, scale, 10*scale, 100*scale) if z < end]
        return mp.quad(integrand, [M(0), *knots, end])

    def total(self, endpoints, epsilon, kind, linear=False):
        return sum(self.leg(radius, epsilon, kind, linear) for radius in endpoints)

    def angle(self, radius, epsilon=0):
        return mp.asin(self.dc*(1+epsilon)*mp.sqrt(self.h(radius)))


def adm_ray(a, d, source, observer, rtol, horizon_offset=1e-5):
    """Independent coordinate-time DOP853 integration with canonical p_r."""
    def fields(r):
        f = 1-1/r
        g = 1/(r*(r-1))
        u = -a*r*(r-1)
        du = -a*(2*r-1)
        v = -2*a*(r-0.5) + a*a*r*r*(r-1)**2
        dv = -2*a + 2*a*a*r*(r-1)*(2*r-1)
        lapse = math.sqrt(f)*math.exp(u)
        inv_b = f*math.exp(2*(u-v))
        inv_c = math.exp(2*u)/r**2
        return (
            lapse, inv_b, inv_c, lapse*(g/2+du),
            inv_b*(g+2*(du-dv)), inv_c*(2*du-2/r)
        )

    def rhs(_, state):
        r, p_r, _azimuth = state
        lapse, inv_b, inv_c, lapse_r, inv_b_r, inv_c_r = fields(r)
        p = math.sqrt(inv_b*p_r*p_r + inv_c*d*d)
        q = lapse/p
        return (
            q*inv_b*p_r,
            -p*lapse_r - q/2*(inv_b_r*p_r*p_r + inv_c_r*d*d),
            q*inv_c*d,
        )

    def turn_event(_, state):
        return state[1]

    def horizon_event(_, state):
        return state[0] - (1+horizon_offset)

    def observer_event(_, state):
        return state[0] - observer

    for function, direction in ((turn_event, 1), (horizon_event, -1), (observer_event, 1)):
        function.terminal = True
        function.direction = direction

    lapse, inv_b, inv_c, *_ = fields(source)
    p_r = -math.sqrt((lapse**-2 - inv_c*d*d)/inv_b)
    kwargs = dict(method="DOP853", rtol=rtol, atol=rtol/20, max_step=0.12)
    inward = solve_ivp(rhs, (0, 300), (source, p_r, 0), events=(turn_event, horizon_event), **kwargs)
    segments = [inward]
    if inward.t_events[0].size:
        outward = solve_ivp(
            rhs, (inward.t[-1], 300), inward.y[:, -1], events=observer_event, **kwargs
        )
        segments.append(outward)
        outcome = "return" if outward.t_events[0].size else "unresolved"
    else:
        outcome = "capture" if inward.t_events[1].size else "unresolved"
    energy_errors = []
    for segment in segments:
        for radius, momentum in zip(segment.y[0], segment.y[1]):
            lapse, inv_b, inv_c, *_ = fields(radius)
            energy_errors.append(abs(lapse*math.sqrt(inv_b*momentum**2 + inv_c*d*d)-1))
    return dict(
        status=outcome, phi=float(segments[-1].y[2, -1]),
        time=float(segments[-1].t[-1]), energy_error=max(energy_errors),
    )


def write_csv(filename, rows):
    with (ROOT/filename).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure_style():
    plt.rcParams.update({
        "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.19, "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.bbox": "tight",
    })


def capture_figure(angles):
    figure, axis = plt.subplots(figsize=(4.25, 3.05), layout="constrained")
    zero = angles[len(angles)//2]
    for key, label, color, style in (
        ("at_coord", r"$2\psi_c,\ R_{\rm O}=5$", "#0072B2", "-"),
        ("at_circ", r"$2\psi_c,\ \sqrt{C(R_{\rm O})}=5$", "#D55E00", "--"),
        ("width", r"$2d_c$", "#30343A", ":")
    ):
        axis.plot(
            [1000*row["a"] for row in angles],
            [100*(row[key]/zero[key]-1) for row in angles],
            color=color, ls=style, linewidth=1.8, label=label,
        )
    axis.axhline(0, color="#91969c", lw=0.7)
    axis.set(xlabel=r"Quadrupole amplitude $10^3\alpha$", ylabel="Change from Schwarzschild (%)")
    axis.legend(loc="upper right", fontsize=8.3)
    figure.savefig(FIGURES/"capture.pdf")
    plt.close(figure)


def endpoint_figure(metric_map, constants):
    figure, axes = plt.subplots(1, 2, figsize=(6.7, 2.65), layout="constrained")
    radius_grid = np.linspace(2, 10, 100)
    for a, color, style in zip(PLOTTED, ("#0072B2", "#30343A", "#D55E00"), ("--", "-", "-.")):
        metric = metric_map[a]
        for axis, kind in zip(axes, ("phi", "time")):
            def tail(radius):
                rr = M(radius)
                return float(metric.n(rr, kind)/mp.sqrt(metric.critical_q(rr-metric.m)))
            base = float(constants[a, 2, kind])
            y = [base + quad(tail, 2, r, epsabs=1e-10)[0] for r in radius_grid]
            axis.plot(radius_grid, y, ls=style, color=color, lw=1.6, label=rf"$\alpha={a}$")
    axes[0].set(ylabel=r"$\mathcal{F}_\phi(R)$ [rad]")
    axes[1].set(ylabel=r"$\mathcal{F}_t(R)$")
    for axis in axes:
        axis.set(xlabel=r"Endpoint radius $R$")
    axes[0].legend(fontsize=8.0, loc="lower right")
    figure.savefig(FIGURES/"endpoints.pdf")
    plt.close(figure)


def residual_figure(rays):
    figure, axes = plt.subplots(1, 2, figsize=(6.7, 2.65), layout="constrained")
    for axis, kind in zip(axes, ("phi", "time")):
        for radii, color, marker in (((3, 5), "#0072B2", "o"), ((3, 10), "#D55E00", "s")):
            sample = [r for r in rays if (r["source"], r["observer"]) == radii
                      and r["a"] == 0.004 and r["kind"] == kind]
            axis.loglog(
                [r["epsilon"] for r in sample], [abs(r["residual"]) for r in sample],
                marker=marker, markersize=3.7, color=color, lw=1.1,
                label=f"$(R_{{\\rm S}},R_{{\\rm O}})={radii}$",
            )
        axis.set(xlabel=r"$\epsilon=d/d_c-1$")
    axes[0].set(ylabel=r"$|\Phi+\mathcal{A}_\phi\ln\epsilon-\mathcal{B}_\phi|$ [rad]")
    axes[1].set(ylabel=r"$|\widehat{T}+\mathcal{A}_t\ln\epsilon-\mathcal{B}_t|$")
    axes[0].legend(fontsize=8.0)
    figure.savefig(FIGURES/"residuals.pdf")
    plt.close(figure)


def scientific(value, digits=2):
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def write_tex_tables(data):
    output = ["% Generated by reproduce/reproduce.py from the numerical results."]
    row_end = r" \\"
    output.append(r"\newcommand{\CaptureRows}{%")
    for row in data["capture"]:
        output.append(
            f'{row["a"]:+.3f} & {row["m"]:.6f} & {row["width"]:.6f} & '
            f'{row["at_coord"]:.3f} & {row["at_circ"]:.3f} & '
            f'{row["Aphi"]:.6f} & {row["At"]:.6f}'+row_end
        )
    output.append("}")
    output.append(r"\newcommand{\EndpointRows}{%")
    for row in data["finite_offsets"]:
        output.append(
            f'{row["a"]:+.3f} & ({row["source"]},{row["observer"]}) & '
            f'{row["Bphi"]:.6f} & {row["Bt"]:.6f} & {row["clock"]:.6f}'+row_end
        )
    output.append("}")
    output.append(r"\newcommand{\WindingRows}{%")
    for row in data["windings"]:
        output.append(
            f'{row["a"]:+.3f} & ({row["source"]},{row["observer"]}) & '
            + "$" + scientific(row["eps1"]) + "$ & "
            + f'{row["proper_delta21"]:.5f} & {row["proper_delta32"]:.5f} & '
            + f'{row["proper_limit"]:.5f}'+row_end
        )
    output.append("}")
    for key, value in data["text_values"].items():
        output.append(rf"\newcommand{{\{key}}}{{{value}}}")
    (PROJECT/"tables.tex").write_text("\n".join(output)+"\n", encoding="ascii")


def main():
    figure_style()
    models = {a: EquatorialMetric(a) for a in DISTORTIONS}
    constants = {
        (a, radius, kind): metric.critical_endpoint(radius, kind)
        for a, metric in models.items() for radius in (2, 3, 5, 10) for kind in ("phi","time")
    }
    capture = []
    for a in (str(M("-0.004")+i*M("0.0001")) for i in range(81)):
        metric = EquatorialMetric(a)
        radius = mp.findroot(lambda r: metric.circumferential(r)-5, (M(4), M(6)))
        capture.append(dict(
            a=float(a), m=float(metric.m), width=float(2*metric.dc),
            at_coord=float(mp.degrees(2*metric.angle(5))),
            at_circ=float(mp.degrees(2*metric.angle(radius))), r_for_circ5=float(radius),
            Aphi=float(metric.coefficient["phi"]), At=float(metric.coefficient["time"]),
        ))
    capture_summary = [row for row in capture if row["a"] in set(map(float, DISTORTIONS))]
    assert len(capture_summary) == len(models)
    assert abs(capture_summary[2]["width"] - 3*math.sqrt(3)) < 1e-13
    schw_at_infty = mp.log(216*(7-4*mp.sqrt(3)))
    for radius in (2, 3, 5, 10):
        tail = 2*(mp.atanh(mp.sqrt((1+3/M(radius))/3)) - mp.atanh(1/mp.sqrt(3)))
        assert abs(2*constants["0",radius,"phi"]-(schw_at_infty-2*tail)) < M("1e-25")
    for metric in models.values():
        assert abs(metric.coefficient["time"]-metric.dc*metric.coefficient["phi"]) < M("1e-45")
        # The selected exterior range permits at most one subsequent extremum, a minimum.
        assert all(metric.h(r)<metric.hm for r in (2,3,5,10))
    capture_figure(capture)
    endpoint_figure(models, constants)
    print("Checked critical data, endpoints and the analytic Schwarzschild limit.", flush=True)

    offsets, rays = [], []
    for a in PLOTTED:
        metric = models[a]
        clock = {r: metric.clock_endpoint(r) for r in (3,5,10)}
        for source, observer in CONFIGURATIONS:
            endpoints = (source, observer)
            bp, bt = (sum(constants[a,r,kind] for r in endpoints) for kind in ("phi","time"))
            clock_sum = sum(clock[r] for r in endpoints)
            assert abs(bt-metric.dc*bp-clock_sum) < M("1e-25")
            offsets.append(dict(a=float(a), source=source, observer=observer, Bphi=float(bp),
                                Bt=float(bt), clock=float(clock_sum)))
            for exponent in EXPONENTS:
                epsilon = M(10)**(-exponent)
                for kind, constant in (("phi",bp), ("time",bt)):
                    exact = metric.total(endpoints, epsilon, kind)
                    leading = -metric.coefficient[kind]*mp.log(epsilon)+constant
                    rays.append(dict(a=float(a), source=source, observer=observer,
                                     epsilon=float(epsilon), kind=kind, exact=float(exact),
                                     leading=float(leading), residual=float(exact-leading)))
        print(f"Near-threshold quadratures complete for a={a}.", flush=True)
    residual_figure(rays)

    ode_checks, capture_checks = [], []
    for a, metric in models.items():
        eps = M("1e-5")
        for endpoints in ((3,5),(3,10),(10,10)):
            d = float(metric.dc*(1+eps))
            result = adm_ray(float(a), d, *endpoints, 3e-13)
            coarse = adm_ray(float(a), d, *endpoints, 3e-10)
            assert result["status"] == coarse["status"] == "return"
            actual_epsilon = M(d)/metric.dc-1
            discrepancies = {
                kind: result[kind]-float(metric.total(endpoints, actual_epsilon, kind))
                for kind in ("phi","time")
            }
            ode_checks.append(dict(a=float(a), source=endpoints[0], observer=endpoints[1],
                                   epsilon=float(eps), status=result["status"],
                                   phi_error=discrepancies["phi"], time_error=discrepancies["time"],
                                   energy_error=result["energy_error"],
                                   phi_tolerance_change=result["phi"]-coarse["phi"],
                                   time_tolerance_change=result["time"]-coarse["time"]))
        for offset in (1e-4, 1e-5):
            capture_check = adm_ray(float(a), float(metric.dc*(1-eps)), 10, 10, 3e-13, offset)
            assert capture_check["status"] == "capture"
            capture_checks.append(dict(a=float(a), source=10, epsilon=-float(eps),
                                       horizon_offset=offset, **capture_check))
    max_phi = max(abs(row["phi_error"]) for row in ode_checks)
    max_time = max(abs(row["time_error"]) for row in ode_checks)
    assert max_phi < 2e-7 and max_time < 5e-7
    print(f"ADM checks complete: max |delta Phi|={max_phi:.3g}, max |delta T|={max_time:.3g}.", flush=True)

    windings, linear_examples = [], []
    for a in PLOTTED:
        metric = models[a]
        for endpoints in ((3,5),(3,10)):
            epsilons, times = [], []
            bp = sum(constants[a,r,"phi"] for r in endpoints)
            for order in (1,2,3):
                target = (2*order+1)*mp.pi
                center = float((bp-target)/metric.coefficient["phi"])
                root = brentq(
                    lambda value: float(metric.total(endpoints, mp.exp(M(value)), "phi")-target),
                    center-0.5, center+0.5, xtol=1e-12,
                )
                epsilon = mp.exp(M(root))
                assert abs(metric.total(endpoints, epsilon, "phi")-target) < M("1e-9")
                epsilons.append(epsilon)
                times.append(metric.total(endpoints, epsilon, "time"))
            lapse = mp.sqrt(metric.lapse2(M(endpoints[1])))
            windings.append(dict(
                a=float(a), source=endpoints[0], observer=endpoints[1],
                eps1=float(epsilons[0]), eps2=float(epsilons[1]), eps3=float(epsilons[2]),
                proper_delta21=float(lapse*(times[1]-times[0])),
                proper_delta32=float(lapse*(times[2]-times[1])),
                proper_limit=float(2*mp.pi*lapse*metric.dc),
            ))
        if a != "0":
            for endpoints in ((3,5),(3,10),(10,10)):
                for kind in ("phi","time"):
                    epsilon = M("0.001")
                    full = metric.total(endpoints, epsilon, kind)
                    linear = metric.total(endpoints, epsilon, kind, linear=True)
                    error = (full/linear-1)*100
                    linear_examples.append(dict(a=float(a), source=endpoints[0], observer=endpoints[1],
                                                kind=kind, epsilon=float(epsilon), percent=float(error)))
        print(f"Fixed-source image solutions and time delays complete for a={a}.", flush=True)

    # Repeat a difficult asymmetric ray with a fresh metric and higher precision.
    eps = M("1e-13")
    previous = models["0.004"]
    low = [previous.total((3,10), eps, k) for k in ("phi","time")]
    with mp.workdps(70):
        high_metric = EquatorialMetric("0.004")
        high = [high_metric.total((3,10), M("1e-13"), k) for k in ("phi","time")]
        assert max(abs(a-b) for a,b in zip(low,high)) < M("1e-22")
    text_values = {
        "MaxPhiError": scientific(max_phi, 1), "MaxTimeError": scientific(max_time, 1),
        "MaxEnergyError": scientific(max(r["energy_error"] for r in ode_checks),1),
        "PhiResidualSmall": scientific(max(abs(row["residual"]) for row in rays
                                            if row["kind"]=="phi" and row["epsilon"]==1e-9), 1),
        "TimeResidualSmall": scientific(max(abs(row["residual"]) for row in rays
                                             if row["kind"]=="time" and row["epsilon"]==1e-9), 1),
    }
    for sign, label in ((-0.004,"Minus"),(0.004,"Plus")):
        for kind, letter in (("phi","Phi"),("time","Time")):
            row = next(r for r in linear_examples if r["a"]==sign and r["source"]==10
                       and r["observer"]==10 and r["kind"]==kind)
            text_values[f"Linear{label}{letter}"] = f'{row["percent"]:.3f}'
    data = dict(capture=capture_summary, finite_offsets=offsets, windings=windings,
                linear_v_comparisons=linear_examples, ode_checks=ode_checks,
                capture_checks=capture_checks, text_values=text_values)
    (ROOT/"results.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    write_csv("capture_scan.csv", capture)
    write_csv("strong_deflection_scan.csv", rays)
    write_tex_tables(data)


if __name__ == "__main__":
    main()
