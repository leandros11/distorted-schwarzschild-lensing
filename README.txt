Online Resource 1
Finite-distance lensing by a quadrupolarly distorted Schwarzschild black hole
General Relativity and Gravitation
I. Contopoulos, D. Papadopoulos and L. Perivolaropoulos
Corresponding author: L. Perivolaropoulos
Department of Physics, University of Ioannina, Ioannina 45110, Greece.
leandros@uoi.gr

Numerical data, ray integrations and checks for the finite-distance lens maps,
capture boundaries and winding-image delays.

The two sets of calculations use the same exact Weyl potentials and the
normalization r_s=2M. In the scripts a or alpha denotes the quadrupole.
Unless stated otherwise, lengths and times in the data are divided by r_s.
Observer coordinates, illumination radius, and convergence tests are
specified per experiment in the paper.

The September implementation is in lp/. To reproduce it in a Python 3.12
environment with the packages listed in lp/requirements.txt, run:
    python lp/verify_metric.py
    python lp/check_curvature.py
    python lp/recalculate.py equatorial
    python lp/recalculate.py refine
    python lp/recalculate.py convergence
    python lp/recalculate.py census
    python lp/verify_extended.py
    python lp/recalculate.py plots
    python lp/build_results.py
These commands produce the five orbit/sky/perturbation plots in lp/figures/
and the data in lp/data/. The paper uses the independent rendering for
Figure 4. Figure 1 shows the potentials, Figure 2 the trajectories, Figure 3
the lens map and times, and Figure 5 the first-order errors. Tables 1, 2,
and 5 read the table macros from lp/data/results.tex. The numerical
sky census records capture, boundary and timeout as distinct fates.
The curvature script uses the metric through first order to check the
linear coefficient of the four-dimensional invariant. Only that coefficient
is used in the paper. Its finite-amplitude diagnostics use the truncated
metric and are not exact-vacuum predictions.

The second implementation is in reproduce/. Use the package versions in
reproduce/requirements.txt in a separate environment when replicating
the recorded configurations. From numerical_analysis/ run:
    python reproduce/reproduce.py
    python reproduce/inclinations.py
    python reproduce/weak_scan.py
    python reproduce/check_table1.py
The first command regenerates Figures 6-8 and Tables 3, 6 and 7, including
tables.tex. It uses arbitrary-precision quadratures, coordinate-time ADM
integrations and separate endpoint regularization. The second produces
Figure 4, inclination_rows.tex and reproduce/inclination_table.csv for Table 4,
96/192-sample boundary brackets and 1,824 sightline fates. The table uses
the 192-sample geometry for distorted rows and the analytic angular extents
and solid angle for Schwarzschild. The CSV residual is the numerical
constraint diagnostic in the refined edge search even for Schwarzschild.
Both numerical resolutions are retained in reproduce/inclination_checks.json.
The fourth checks all 15 Table 1 quadratures with 50-decimal arithmetic.
The third runs the 36-ray signed threshold scan and the three fixed-impact
examples in Figure 9. weak_threshold.csv reports both the outcome and the
normalized constraint error. It imports the equatorial launch and event
handling from lp/recalculate.py.

For fixed-source rays the September dataset uses n=0,1,2 at (5,5).
The additional unequal-endpoint study uses n=1,2,3 at (3,5) and (3,10).
The published table labels distinguish initial and asymptotic delays.
All inputs and generated files included here are for the local test
geometry. The illumination sphere supplies a stopping event for sky maps.

To check the angular curvature coefficient (Appendix C) and the explicit
spatial ray equations (Appendix D), run from numerical_analysis/:
    python reproduce/check_geodesics_curvature.py
This compares the analytic expression with a Riemann-tensor contraction at
25 sites, tests both Hamiltonians at 27 phase-space points, and compares three
inclined trajectories at equal coordinate time in r_s=1 units.
