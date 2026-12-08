"""2D Allen-Cahn; dimensionless, periodic five-point FDM, explicit Euler."""
import numpy as np

def local_energy(p,W,d): return W*p*p*(1-p)**2-d*p*p*(3-2*p)

def run(R,d,k,N=128,domain=64.,T=15.,W=1.,M=1.,tol=.003):
    if not (N>=16 and domain>0 and 0<R<domain/3 and 0<d<W/3 and k>0 and W>0 and M>0 and T>=10 and tol>0):
        raise ValueError('Require R < domain/3, 0 < drive < W/3, positive parameters, T >= 10.')
    dx=domain/N; x=(np.arange(N)+.5)*dx-domain/2; r=np.hypot(x[:,None],x[None,:])
    p=.5*(1-np.tanh((r-R)*np.sqrt(W/(2*k)))); initial=p.copy()
    dtmax=.85/(M*(4*k/dx**2+2*W+6*d)); steps=int(np.ceil(T/dtmax)); dt=T/steps
    keep=set(np.unique(np.rint(np.linspace(0,steps,101)).astype(int))); hist=[]
    for i in range(steps+1):
        if i in keep:
            E=(local_energy(p,W,d)+.5*k*((np.roll(p,-1,0)-p)**2+(np.roll(p,-1,1)-p)**2)/dx**2).sum()*dx**2
            hist.append([i*dt,np.sqrt(max(0,p.sum()*dx**2)/np.pi),p.mean(),E,p.max()])
        if i==steps: break
        lap=(np.roll(p,1,0)+np.roll(p,-1,0)+np.roll(p,1,1)+np.roll(p,-1,1)-4*p)/dx**2
        chem=2*W*p*(1-p)*(1-2*p)-6*d*p*(1-p)
        p += dt*M*(k*lap-chem)
    h=np.asarray(hist)
    if not np.isfinite(p).all() or p.min() < -1e-8 or p.max()>1+1e-8: raise RuntimeError('Unstable field.')
    fit=(h[:,0]>=2)&(h[:,0]<=8); v=float(np.polyfit(h[fit,0],h[fit,1],1)[0])
    label='shrink' if p.max()<.5 else ('grow' if v>tol else ('shrink' if v<-tol else 'stationary'))
    return initial,p,h,v,label,dt
