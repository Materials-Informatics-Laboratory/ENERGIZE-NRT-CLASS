"""Periodic, semi-implicit Fourier Cahn-Hilliard solver (dimensionless)."""
import numpy as np
from scipy.fft import fft2,ifft2,fftfreq

def simulate(mean,kappa,seed,N,domain,W,M,dt,T,times):
    if not (N>=32 and domain>0 and 0<mean<1 and kappa>0 and W>0 and M>0 and 0<dt<=.25/(M*W) and T>0): raise ValueError('Invalid parameters; use dt <= 0.25/(M*W).')
    if 2-12*mean+12*mean*mean>=0: raise ValueError('Mean composition outside the spinodal of this double well.')
    dx=domain/N; q=2*np.pi*fftfreq(N,d=dx); q2=q[:,None]**2+q[None,:]**2
    rng=np.random.default_rng(int(seed)); noise=rng.normal(0,.04,(N,N)); c=mean+noise-noise.mean(); hat=fft2(c); dc=hat[0,0].copy()
    steps=int(np.ceil(T/dt)); dt=T/steps
    wanted=np.unique(np.rint(np.asarray(times)/dt).astype(int)); wanted=wanted[(wanted>=0)&(wanted<=steps)]; fields=[]; ts=[]; energies=[]; mass=[]
    denom=1+dt*M*kappa*q2*q2
    for i in range(steps+1):
        if i in wanted:
            fields.append(c.copy()); ts.append(i*dt); mass.append(c.mean()); energies.append(float(W*np.mean(c*c*(1-c)**2)+.5*kappa*np.sum(q2*abs(hat/c.size)**2)))
        if i==steps: break
        chem=2*W*c*(1-c)*(1-2*c); hat=(hat-dt*M*q2*fft2(chem))/denom; hat[0,0]=dc; c=ifft2(hat).real
        if i%100==0 and (not np.isfinite(c).all() or np.max(abs(c))>3): raise RuntimeError('CH unstable; reduce DT.')
    return np.array(ts),np.array(fields),np.array(energies),np.array(mass)

def radial_spectrum(c,domain):
    N=c.shape[0]; dx=domain/N; q=2*np.pi*fftfreq(N,d=dx); qr=np.hypot(q[:,None],q[None,:]); dq=2*np.pi/domain
    # All modes included, including corners; zero mode removed. Radial mean per mode.
    bins=np.rint(qr/dq).astype(int); n=bins.max()+1; power=abs(fft2(c-c.mean())/c.size)**2; count=np.bincount(bins.ravel(),minlength=n); total=np.bincount(bins.ravel(),weights=power.ravel(),minlength=n); avg=np.divide(total,count,out=np.zeros(n),where=count>0)
    return np.arange(1,n)*dq,avg[1:],count[1:],power

def chord_width(c,domain):
    # Pooled mean chord width = total length / number of crossings, in periodic x/y lines.
    # Threshold at each snapshot's mean; include only lines with crossings, avoiding censored chords.
    b=c>=c.mean(); dx=domain/c.shape[0]; lengths=0.; chords=0
    for axis in [0,1]:
        crossings=np.sum(b!=np.roll(b,1,axis=axis),axis=axis); valid=crossings>0
        lengths+=valid.sum()*domain; chords+=crossings[valid].sum()
    return float(lengths/chords) if chords else float('nan')
