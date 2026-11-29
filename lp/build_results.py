import sys,json,math,platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recalculate as R
import scipy,numpy,matplotlib
p=R.OUT/'data'
def read(f):return json.loads((p/f).read_text())
def sci(x):
    if x==0:return '0'
    m,e=f'{x:.2e}'.split('e')
    return m+ r'\times10^{'+str(int(e))+'}'
def table(name,spec,header,rows):
    return '\\newcommand{\\'+name+'}{%\n\\begin{tabular}{'+spec+'}\n\\toprule\n'+header+r'\\'+'\n\\midrule\n'+'\n'.join(r+r'\\' for r in rows)+'\n\\bottomrule\n\\end{tabular}}\n'
q=read('quadrature_checks.json');curves=read('curves.json');conv=read('convergence.json');im=read('images.json');pert=read('perturbation.json');census=read('census.json')
assert all(z['fate']=='boundary' for z in q)
assert all(z['fate'] in ['capture','boundary'] for z in census)
tex='% Generated directly from the numerical JSON files. Do not hand-edit.\n'
tex+=table('QuadratureTable','rrrr',r'rtol & $\max|\Delta\Phi|$ [rad] & $\max|\Delta T|/\rs$ & $\max\epsilon_H$',
    [' & '.join('$'+sci(v)+'$' for v in [t,max(abs(z['dPhi']) for z in q if z['tol']==t),max(abs(z['dT']) for z in q if z['tol']==t),max(z['residual'] for z in q if z['tol']==t)]) for t in [2e-7,2e-9,2e-11]])
rows=[]
for c in conv:
    s=c['settings'];rows.append(f"{2*(s['n']-1)} & ${sci(s['rtol'])}$ & ${sci(s['hoff'])}$ & ${sci(s['angtol'])}$ & {c['H']*180/math.pi:.6f} & {c['Omega']:.9f} & ${sci(c['max_residual'])}$")
# Append the settings used for the plotted sky and the tabulated distorted edges.
inclined = json.loads((p.parents[1]/'reproduce'/'inclination_checks.json').read_text())
for resolution in ('production', 'refined'):
    case = next(c for c in inclined[resolution] if c['a'] == .004 and c['inclination'] == 45)
    count, tolerance, horizon, edge = case['settings']
    rows.append(f"{count} & ${sci(tolerance)}$ & ${sci(horizon)}$ & ${sci(edge)}$ & {case['HX']:.6f} & {case['Omega']:.9f} & ${sci(case['max_null_residual'])}$")
tex+=table('ConvergenceTable','rrrrrrr',r'$N_\chi$ & rtol & $\epsilon_r$ & $\epsilon_\zeta$ [rad] & $H_X$ [deg] & $\Omega_{\rm cap}$ [sr] & $\max\epsilon_H$',rows)
tex+=table('EquatorialTable','rrrr',r'$\alpha$ & $r_{\rm u}/\rs$ & $2b_{\rm u}/\rs$ & $2\psi_{\rm c}$ [deg]',
    [f"{a:+.3f} & {R.ring(a)[0]:.7f} & {2*R.ring(a)[1]:.7f} & {2*R.angle_analytic(a)*180/math.pi:.6f}" for a in [-.004,0,.004]])
tex+=table('SkyTable','rrrrrr',r'$\alpha$ & $\theta_{\rm o}$ & $H_X$ & $H_Y$ & $Y_c$ & $\Omega_{\rm cap}$',
    [f"{c['alpha']:+.3f} & {c['inc']*180/math.pi:.0f} & {c['H']*180/math.pi:.3f} & {c['V']*180/math.pi:.3f} & {c['Ycenter']*180/math.pi:.3f} & {c['Omega']:.6f}" for c in curves])
rows=[]
for a in [-.004,0,.004]:
    ii=[z for z in im if z['alpha']==a];lim=2*math.pi*R.ring(a)[1]*math.sqrt(.8)*math.exp(a*5*(1-5))
    rows.append(f"{a:+.3f} & {ii[0]['b']:.8f} & {ii[1]['b']:.8f} & {ii[2]['b']:.8f} & {ii[1]['tau']-ii[0]['tau']:.6f} & {ii[2]['tau']-ii[1]['tau']:.6f} & {lim:.6f}")
tex+=table('DelayTable','rrrrrrr',r'$\alpha$ & $b_0/\rs$ & $b_1/\rs$ & $b_2/\rs$ & $\Delta\tau_{10}/\rs$ & $\Delta\tau_{21}/\rs$ & $2\pi b_{\rm u}\sqrt{A_o}/\rs$',rows)
fixed=[]
for a in [-.004,0,.004]:
    ro=R.brentq(lambda r:r*math.exp(-a*r*(1-r))-5,3,7)
    fixed.append(dict(alpha=a,ro=ro,diameter=2*R.angle_analytic(a,ro)*180/math.pi))
tex+='\\newcommand{\\FixedCircDiameters}{'+', '.join('$'+f"{z['diameter']:.3f}"+r'^\circ$' for z in fixed)+'}\n'
tex+='\\newcommand{\\MaxBoundaryResidual}{$'+sci(max(c['max_residual'] for c in curves))+'$}\n'
tex+='\\newcommand{\\DerivativeDifference}{$'+sci(abs(pert['derivative']-pert['derivative_half_h']))+'$}\n'
(p/'results.tex').write_text(tex,encoding='utf-8')
R.save_json('fixed_circumference.json',fixed)
summary=dict(python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,production_curves=len(curves),production_boundary_samples=96,sky_survey_rays=len(census),sky_survey_fates={k:sum(z['fate']==k for z in census) for k in ['capture','boundary','unresolved','failed']},max_survey_constraint=max(z['residual'] for z in census),equatorial_quadrature_rays=len(q)//3)
R.save_json('run_summary.json',summary)
print(tex)
print(summary)
