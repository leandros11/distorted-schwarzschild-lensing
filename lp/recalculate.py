"""Reproducible local-vacuum calculations; units r_S=E=1.
No external matching or old figure data are used.
"""
import sys, os, json, csv, time, argparse
from pathlib import Path
import numpy as np
import numpy.random
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'work'/'mpl-cache'))
from scipy.integrate import solve_ivp,quad
from scipy.optimize import brentq,minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'figures').mkdir(exist_ok=True)
(OUT/'data').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.labelsize':10,'figure.dpi':150,'savefig.bbox':'tight','text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','legend.labelcolor':'black'})

def potentials(r,th,a):
    x=2*r-1; co=np.cos(th); si=np.sin(th); y2=co*co; z=si*si; dz=2*si*co
    A=x*x-1; B=A*z-8*x*x*y2
    U=a/4*(3*x*x*y2-x*x-y2+1)
    V=-a*x*z+a*a/16*A*z*B
    Ur=a*x*(3*y2-1)
    Ut=-a/4*(3*x*x-1)*dz
    Vr=2*(-a*z+a*a/16*(2*x*z*B+A*z*(2*x*z-16*x*y2)))
    Vt=-a*x*dz+a*a/16*(A*dz*B+A*z*(9*x*x-1)*dz)
    return U,V,Ur,Ut,Vr,Vt

def ring(a):
    ru=brentq(lambda r:3-2*r-4*a*r*(r-1)*(2*r-1),1.01,2.0,xtol=5e-15)
    bc=np.sqrt(ru**3/(ru-1))*np.exp(2*a*ru*(ru-1))
    return ru,bc

def logw(r,a):return np.log(r-1)-3*np.log(r)+4*a*r*(1-r)
def logwp(r,a):return 1/(r-1)-3/r+4*a*(1-2*r)
def logwpp(r,a):return -1/(r-1)**2+3/r**2-8*a
def angle_analytic(a,ro=5):return np.arcsin(ring(a)[1]*np.exp(logw(ro,a)/2))

def integrals_r0(r0,a,re=5,ro=5,eps=2e-10):
    b=np.exp(-logw(r0,a)/2)
    def integrand(z,kind):
        dr=z*z; r=r0+dr
        dl=np.log1p(dr/(r0-1))-3*np.log1p(dr/r0)+4*a*dr*(1-r-r0)
        ratio=2/np.sqrt(-logwp(r0,a)) if z==0 else 2*z/np.sqrt(-np.expm1(dl))
        U=a*r*(1-r); V=a*(1-2*r)+a*a*r*r*(r-1)**2
        return ratio*(b*np.exp(V+2*U)/r**2 if kind==0 else np.exp(V-2*U)/(1-1/r))
    vals=[]; errors=[]
    for kind in [0,1]:
        q=[quad(integrand,0,np.sqrt(rmax-r0),args=(kind,),epsabs=eps,epsrel=eps,limit=300) for rmax in [re,ro]]
        vals.append(sum(i[0] for i in q));errors.append(sum(i[1] for i in q))
    psi_e=np.pi-np.arcsin(b*np.exp(logw(re,a)/2))
    psi_o=np.arcsin(b*np.exp(logw(ro,a)/2))
    return dict(r0=r0,b=b,Phi=vals[0],T=vals[1],delta=psi_o-psi_e+vals[0],quad_err=max(errors))

def integrals_b(b,a,re=5,ro=5,eps=2e-10):
    ru,_=ring(a)
    r0=brentq(lambda r:logw(r,a)+2*np.log(b),ru,min(re,ro),xtol=5e-15)
    return integrals_r0(r0,a,re,ro,eps)

def rhs(t,z,a,L):
    r,th,v,p,phi,T=z
    U,V,Ur,Ut,Vr,Vt=potentials(r,th,a)
    f=1-1/r; K=f/r**2; Kr=(3-2*r)/r**4
    S=np.exp(2*V-4*U)
    if L==0: J=0; JL2=0; JthetaL2=0
    else:
        si=np.sin(th); J=K*np.exp(2*V)/(si*si);JL2=J*L*L
        JthetaL2=JL2*(2*Vt-2*np.cos(th)/si)
    Hr=.5*(-S*(2*Vr-4*Ur)+Kr*p*p+JL2*(Kr/K+2*Vr))
    Ht=.5*(-S*(2*Vt-4*Ut)+JthetaL2)
    return [f*v,K*p,-f*Hr,-Ht,J*L,S]

def trace(a,inc,zeta,chi=0,ro=5,rb=8,rtol=2e-9,hoff=1e-5,tmax=250,maxstep=2,keep=False):
    U,V,*_=potentials(ro,inc,a); f=1-1/ro
    # At the symmetry axis every launch plane is equivalent. Choose a regular
    # meridional representative; the azimuthal basis itself is undefined there.
    polar=abs(np.sin(inc))<1e-12
    initial_phi=chi if polar else 0.
    if polar:chi=0.
    L=ro*np.sin(inc)*np.exp(-2*U)/np.sqrt(f)*np.sin(zeta)*np.sin(chi)
    if abs(L)<1e-14:L=0.
    ini=[ro,inc,-np.exp(V-2*U)*np.cos(zeta),ro*np.exp(V-2*U)/np.sqrt(f)*np.sin(zeta)*np.cos(chi),initial_phi,0]
    def horizon(t,z):return z[0]-1-hoff
    def outer(t,z):return z[0]-rb
    horizon.terminal=outer.terminal=True;horizon.direction=-1;outer.direction=1
    # Event wrappers carry the terminal attributes through solve_ivp's args mechanism.
    def h_event(t,z,*args):return horizon(t,z)
    def o_event(t,z,*args):return outer(t,z)
    h_event.terminal=o_event.terminal=True;h_event.direction=-1;o_event.direction=1
    sol=solve_ivp(rhs,(0,tmax),ini,args=(a,L),rtol=rtol,atol=rtol*.01,method='DOP853',max_step=maxstep,events=[h_event,o_event])
    fate='capture' if len(sol.t_events[0]) else ('boundary' if len(sol.t_events[1]) else 'unresolved')
    if not sol.success:fate='failed'
    r,th,v,p,phi,T=sol.y;U,V,*_=potentials(r,th,a);K=(1-1/r)/r**2;S=np.exp(2*V-4*U)
    JL2=0 if L==0 else K*np.exp(2*V)*L*L/np.sin(th)**2
    c=v*v+K*p*p+JL2
    residual=float(np.max(np.abs(c-S)/(c+S)))
    result=dict(fate=fate,L=L,residual=residual,T=float(T[-1]),phi=float(phi[-1]),r=float(r[-1]),theta=float(th[-1]),steps=len(sol.t))
    if keep:result['trajectory']=sol.y.T.tolist()
    return result

def boundary(a,inc,chi,angtol=2e-6,**kw):
    lo=0.;hi=1.25;worst=0.;count=0
    if trace(a,inc,hi,chi,**kw)['fate']!='boundary':raise ValueError('upper bracket does not escape')
    while hi-lo>angtol:
        mid=(hi+lo)/2; t=trace(a,inc,mid,chi,**kw);count+=1;worst=max(worst,t['residual'])
        if t['fate']=='capture':lo=mid
        elif t['fate']=='boundary':hi=mid
        else:raise ValueError(('Unclassified near boundary',a,inc,chi,mid,t))
    return dict(chi=chi,zeta=(lo+hi)/2,width=hi-lo,residual=worst,rays=count)

def curve(a,inc,n=25,**kw):
    st=time.time(); half=[boundary(a,inc,c,**kw) for c in np.linspace(0,np.pi,n)]
    # Reflection about meridional screen axis: chi -> 2 pi-chi.
    full=half+[dict(h,chi=2*np.pi-h['chi']) for h in half[-2:0:-1]]
    chis=np.array([h['chi'] for h in full]);zetas=np.array([h['zeta'] for h in full])
    omega=2*np.pi*np.mean(1-np.cos(zetas))
    X=zetas*np.sin(chis);Y=zetas*np.cos(chis)
    print('curve',a,inc,n,'seconds',round(time.time()-st,2),'Omega',omega,flush=True)
    H=float(X.max()-X.min())
    Hraw=H
    if a!=0 and 1e-6<inc<np.pi/2-1e-6:
        optkw=dict(kw);optkw['angtol']=min(optkw.get('angtol',2e-6),2e-8)
        opt=minimize_scalar(lambda chi:-boundary(a,inc,chi,**optkw)['zeta']*np.sin(chi),bounds=(.8,2.3),method='bounded',options={'xatol':2e-5})
        H=float(-2*opt.fun)
    return dict(alpha=a,inc=inc,n=n,Omega=omega,H=H,H_sampled=Hraw,V=float(Y.max()-Y.min()),Ycenter=float((Y.max()+Y.min())/2),max_residual=max(h['residual'] for h in full),boundary=full)

def save_json(name,value):
    (OUT/'data'/name).write_text(json.dumps(value,indent=2),encoding='utf-8')

def main():
    mode=sys.argv[1] if len(sys.argv)>1 else 'pilot'
    if mode=='pilot':
        for a in [-.004,0,.004]:
            z=angle_analytic(a)
            print(a,'analytic',z,'num',boundary(a,np.pi/2,np.pi/2),flush=True)
            vals=integrals_b(3,a)
            q=trace(a,np.pi/2,np.arcsin(3*np.exp(logw(5,a)/2)),np.pi/2,rb=5,keep=False,rtol=2e-11,maxstep=.5)
            print('quad',vals,'ode',q,flush=True)
    elif mode in ['curves','refine']:
        curves=[]
        for a in [-.004,0,.004]:
            for inc in [0.,np.pi/4,np.pi/2]:
                curves.append(curve(a,inc,n=49 if mode=='refine' else 25))
                save_json('curves.json',curves)
    elif mode=='equatorial':
        values=[];images=[];checks=[];perturb=[]
        for a in [-.004,-.002,0,.002,.004]:
            ru,bc=ring(a)
            for ratio in np.geomspace(1.005,1.65,85):
                values.append(dict(alpha=a,ratio=float(ratio),**integrals_b(bc*ratio,a)))
            for n in [0,1,2]:
                target=(2*n+1)*np.pi
                r0=brentq(lambda r:integrals_r0(r,a)['Phi']-target,ru+1e-7,4.999,xtol=2e-13)
                q=integrals_r0(r0,a)
                images.append(dict(alpha=a,n=n,tau=np.sqrt(.8)*np.exp(a*5*(1-5))*q['T'],**q))
            for ratio in [1.01,1.1,1.5]:
                b=bc*ratio;q=integrals_b(b,a)
                for tol in [2e-7,2e-9,2e-11]:
                    z=np.arcsin(b*np.exp(logw(5,a)/2))
                    ray=trace(a,np.pi/2,z,np.pi/2,rb=5,rtol=tol,maxstep=2)
                    checks.append(dict(alpha=a,ratio=ratio,tol=tol,dPhi=ray['phi']-q['Phi'],dT=ray['T']-q['T'],**ray))
        h=2.5e-6
        deriv=(integrals_b(3,h)['delta']-integrals_b(3,-h)['delta'])/(2*h)
        deriv2=(integrals_b(3,h/2)['delta']-integrals_b(3,-h/2)['delta'])/h
        base=integrals_b(3,0)['delta'];baseang=angle_analytic(0)
        slopeang=np.tan(baseang)*(1.5+2*5*(1-5))
        for a in [-.002,-.001,-.0005,-.00025,.00025,.0005,.001,.002]:
            exact=integrals_b(3,a)['delta'];ang=angle_analytic(a)
            perturb.append(dict(alpha=a,delta=exact,linear_delta=base+a*deriv,delta_error=abs(exact-base-a*deriv),angle=ang,linear_angle=baseang+a*slopeang,angle_error=abs(ang-baseang-a*slopeang)))
        save_json('equatorial.json',values);save_json('images.json',images);save_json('quadrature_checks.json',checks)
        save_json('perturbation.json',dict(derivative=deriv,derivative_half_h=deriv2,data=perturb))
        print('equatorial complete',len(values),len(images),'slope diff',deriv-deriv2,flush=True)
    elif mode=='convergence':
        checks=[]
        for settings in [dict(n=13,rtol=2e-7,hoff=1e-4,angtol=8e-6,maxstep=2),dict(n=25,rtol=2e-9,hoff=1e-5,angtol=2e-6,maxstep=2),dict(n=49,rtol=2e-11,hoff=1e-6,angtol=5e-7,maxstep=1)]:
            c=curve(.004,np.pi/4,**settings);checks.append(dict(settings=settings,**c));save_json('convergence.json',checks)
        # Boundary and timeout sensitivity checks at common directions.
        sensitivity=[]
        for a,inc in [(.004,np.pi/4),(-.004,np.pi/2)]:
            for chi in [0.,np.pi/4,np.pi/2,np.pi]:
                for rb,tmax in [(7,250),(8,250),(9,500)]:
                    sensitivity.append(dict(alpha=a,inc=inc,rb=rb,tmax=tmax,**boundary(a,inc,chi,rb=rb,tmax=tmax)))
        save_json('sensitivity.json',sensitivity)
    elif mode=='census':
        # Coarse all-sky survey: never classify timeouts as capture.
        census=[]
        for a in [-.004,.004]:
            for inc in [0.,np.pi/4,np.pi/2]:
                for chi in np.linspace(0,2*np.pi,16,endpoint=False):
                    for zeta in np.linspace(0,np.pi,19):
                        t=trace(a,inc,zeta,chi,tmax=500)
                        census.append(dict(alpha=a,inc=inc,chi=float(chi),zeta=float(zeta),**t))
                save_json('census.json',census)
                print('census',a,inc,len(census),flush=True)
    elif mode=='plots':
        makeplots()

def linear_error_figure():
    p=json.loads((OUT/'data'/'perturbation.json').read_text())['data'];fig,axs=plt.subplots(1,2,figsize=(8,3.4))
    for sign,style in [(1,'o-'),(-1,'s--')]:
        pp=sorted([z for z in p if z['alpha']*sign>0],key=lambda z:abs(z['alpha']))
        for ax,key in zip(axs,['delta_error','angle_error']):ax.loglog([1000*abs(z['alpha']) for z in pp],[z[key] for z in pp],style,label=fr'$\alpha {">" if sign>0 else "<"}0$')
    axs[0].set(xlabel=r'$10^3|\alpha|$',ylabel=r'$|\widehat\delta-\widehat\delta^{(1)}|$ [rad]');axs[1].set(xlabel=r'$10^3|\alpha|$',ylabel=r'$|\psi_{\rm c}-\psi_{\rm c}^{(1)}|$ [rad]');axs[0].legend(fontsize=8)
    from matplotlib.ticker import NullFormatter
    for ax in axs:
        ax.set_xticks([0.25, 0.5, 1, 2], labels=['0.25', '0.5', '1', '2'])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout();fig.savefig(OUT/'figures'/'linear_error.pdf');plt.close(fig)


def makeplots():
    colors={-.004:'#245b91',-.002:'#6e9cb8',0:'#333333',.002:'#c18e51',.004:'#ac442f'}
    def read(n):return json.loads((OUT/'data'/n).read_text())
    fig,axs=plt.subplots(1,3,figsize=(12,3.5))
    rr=np.linspace(1.0001,8,1200)
    for a in [-.004,0,.004]:
        axs[0].plot(rr,np.exp(logw(rr,a)),color=colors[a],label=fr'$\alpha={a:+.3f}$')
        U=a*rr*(1-rr);V1=a*(1-2*rr);V2=a*a*rr**2*(rr-1)**2
        axs[1].plot(rr,U,color=colors[a]);axs[2].plot(rr,V2,color=colors[a])
    axs[0].set(xlabel=r'$r/r_{\rm S}$',ylabel=r'$r_{\rm S}^2 W$');axs[0].legend(fontsize=8)
    axs[1].set(xlabel=r'$r/r_{\rm S}$',ylabel=r'$U(r,\pi/2)$')
    axs[2].set(xlabel=r'$r/r_{\rm S}$',ylabel=r'$V_2(r,\pi/2)$')
    fig.tight_layout();fig.savefig(OUT/'figures'/'potential.pdf');plt.close(fig)
    vals=read('equatorial.json');fig,axs=plt.subplots(1,2,figsize=(9,3.6))
    for a in colors:
        v=[z for z in vals if z['alpha']==a]
        for ax,key in zip(axs,['delta','T']):ax.plot([z['ratio'] for z in v],[z[key] for z in v],color=colors[a],label=fr'$\alpha={a:+.3f}$')
    axs[0].set(xlabel=r'$b/b_{\rm u}$',ylabel=r'$\widehat\delta$ [rad]');axs[1].set(xlabel=r'$b/b_{\rm u}$',ylabel=r'$T/r_{\rm S}$');axs[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'figures'/'lens_map.pdf');plt.close(fig)
    curves=read('curves.json');fig,axs=plt.subplots(1,3,figsize=(11,3.5))
    for ax,inc in zip(axs,[0.,np.pi/4,np.pi/2]):
        for a in [-.004,0,.004]:
            c=next(z for z in curves if z['alpha']==a and z['inc']==inc);bd=c['boundary']+[c['boundary'][0]]
            xx=[z['zeta']*np.sin(z['chi'])*180/np.pi for z in bd];yy=[z['zeta']*np.cos(z['chi'])*180/np.pi for z in bd]
            ax.plot(xx,yy,color=colors[a],label=fr'$\alpha={a:+.3f}$')
        ax.set(aspect='equal',xlabel=r'$X$ [deg]',ylabel=r'$Y$ [deg]',title=fr'$\theta_{{\rm o}}={inc*180/np.pi:.0f}^\circ$')
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.08),ncol=3,frameon=False);fig.tight_layout();fig.savefig(OUT/'figures'/'inclined_capture.pdf');plt.close(fig)
    linear_error_figure()
    # Illustrative meridional/equatorial trajectories: never Euclidean measured angles.
    fig,axs=plt.subplots(1,3,figsize=(10,3.3))
    traj=[]
    for ax,a in zip(axs,[-.004,0,.004]):
        for factor in [.9,1.02,1.15,1.5]:
            b=ring(a)[1]*factor;z=np.arcsin(b*np.exp(logw(5,a)/2));ray=trace(a,np.pi/2,z,np.pi/2,keep=True)
            q=np.array(ray['trajectory']);ax.plot(q[:,0]*np.cos(q[:,4]),q[:,0]*np.sin(q[:,4]),lw=.9,ls='--' if ray['fate']=='capture' else '-',color='#555555' if ray['fate']=='capture' else colors[a]);traj.append(dict(alpha=a,bc_factor=factor,**ray))
        ax.add_patch(plt.Circle((0,0),1,color='#bbbbbb'));ax.add_patch(plt.Circle((0,0),8,fill=False,ls=':',lw=.7,color='#888888'));ax.plot(5,0,'ko',ms=3)
        ax.set(aspect='equal',xlim=(-8.5,8.5),ylim=(-8.5,8.5),xlabel=r'$r\cos\phi/r_{\rm S}$',ylabel=r'$r\sin\phi/r_{\rm S}$',title=fr'$\alpha={a:+.3f}$')
    fig.tight_layout();fig.savefig(OUT/'figures'/'trajectories.pdf');plt.close(fig);save_json('trajectories.json',traj)
    print('figures generated',flush=True)

if __name__=='__main__':main()
