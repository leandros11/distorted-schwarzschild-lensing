# Finite-distance lensing by a quadrupolarly distorted Schwarzschild black hole

Numerical analysis accompanying the paper by I. Contopoulos, D. Papadopoulos and L. Perivolaropoulos. The repository includes the scripts, input parameters, numerical results and figures distributed with Online Resource 1.

The calculations use an exact, static vacuum metric with an external quadrupolar distortion. Lengths and times are given in Schwarzschild-radius units, with `r_s = 2M`. The symbol `a` in the data files denotes the paper's distortion parameter α. The finite illumination sphere defines the outer event for the sky maps. The time-delay calculations instead use the specified source and receiver radii.

| Paper result | Where to find it |
| --- | --- |
| Equatorial potential, photon trajectories, lens map and first-order errors (Figs. 1–3 and 5) | [Ray integrator and quadratures](lp/recalculate.py), [numerical data](lp/data/), [figures](lp/figures/) |
| Inclined capture boundaries and solid angles (Fig. 4, Table 4) | [Sky-map integrator](reproduce/inclinations.py), [published table](reproduce/inclination_table.csv), [baseline and refined boundaries](reproduce/inclination_checks.json) |
| Equatorial convergence tests and same-flash image delays (Tables 1, 2 and 5) | [Table generator](lp/build_results.py), [tabulated results](lp/data/results.tex), [independent precision check](reproduce/check_table1.py) |
| Capture at fixed circumference, finite endpoint terms and winding delays (Figs. 6–8, Tables 3, 6 and 7) | [Regularized integrals and independent ray integration](reproduce/reproduce.py), [numerical results](reproduce/results.json), [strong-deflection scan](reproduce/strong_deflection_scan.csv) |
| Capture threshold for α = 0 and ±10⁻⁴ (Fig. 9) | [Threshold scan](reproduce/weak_scan.py), [outcomes and residuals](reproduce/weak_threshold.csv) |
| Exact metric, curvature and equations of motion | [Symbolic vacuum check](lp/verify_metric.py), [stability checks](lp/verify_extended.py), [curvature and Hamiltonian checks](reproduce/check_geodesics_curvature.py) |

## Reproduce the results

Run commands from the repository root with Python 3.12. Use separate virtual environments for the two sets of pinned dependencies. For the equatorial and inclined-ray checks below, activate a fresh environment and run

```sh
python -m pip install -r reproduce/requirements.txt
python reproduce/check_table1.py
python reproduce/check_geodesics_curvature.py
```

For the symbolic checks and the original ray integrator, activate a second environment and run `python -m pip install -r lp/requirements.txt`. The [supplement guide](README.txt) gives the commands for each implementation and the order for regenerating its figures and tables. Scripts that regenerate a result write to the corresponding data or figure directory in the checkout.

For Table 4, the six distorted rows use 192 edge samples. The three Schwarzschild rows use the exact circle. The [diagnostics](reproduce/inclination_checks.json) retain both numerical resolutions for all nine cases. The winding delays in Table 7 compare rays emitted in a single flash and are expressed in the receiver's proper time.
