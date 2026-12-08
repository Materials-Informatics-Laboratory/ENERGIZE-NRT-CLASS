from pathlib import Path
import csv,json,itertools,shutil,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error,mean_squared_error
import joblib
import config as C
from cahn_hilliard import simulate,radial_spectrum,chord_width
BASE=Path(__file__).resolve().parent; OUT=BASE/'results'; P=OUT/'plots'; REF=BASE/'reference_data'
def init(): P.mkdir(parents=True,exist_ok=True)
def save(fig,name): fig.savefig(P/name,dpi=150,bbox_inches='tight'); plt.close(fig)
def writecsv(path,header,rows):
    with path.open('w',newline='') as f: w=csv.writer(f); w.writerow(header); w.writerows(rows)
def settings(): return dict(N=C.GRID_SIZE,domain=C.DOMAIN_SIZE,W=C.W,M=C.MOBILITY,dt=C.DT,T=C.FINAL_TIME)
def load():
    if not (OUT/'scattering_data.npz').exists(): raise SystemExit('Run 01_generate_scattering_data.py first (or --reference).')
    return np.load(OUT/'scattering_data.npz',allow_pickle=False)
def features(c,domain):
    q,s,counts,power=radial_spectrum(c,domain); width=chord_width(c,domain); sigma=float(c.std()); peak=q[np.argmax(s)]; return q,s,counts,power,width,sigma,peak

def generate(reference=False):
    init(); t0=time.perf_counter()
    if reference: shutil.copyfile(REF/'scattering_data.npz',OUT/'scattering_data.npz'); print('Using genuine precomputed PF spectra; config sweep edits ignored.')
    else:
        cases=list(itertools.product(C.MEAN_COMPOSITIONS,C.KAPPA_VALUES,C.RANDOM_SEEDS)); s=settings();
        if len(set(cases))!=len(cases) or len(cases)<4 or C.FINAL_TIME<=15 or C.SNAPSHOTS<4: raise ValueError('Use >=4 distinct trajectories, FINAL_TIME > 15 and >=4 snapshots.')
        times=np.geomspace(15,C.FINAL_TIME,C.SNAPSHOTS); fields=[]; spectra=[]; y=[]; meta=[]; diagnostics=[]
        for i,(mean,k,seed) in enumerate(cases):
            ts,fs,en,mass=simulate(mean,k,seed,**s,times=times); print(f'{i+1}/{len(cases)} c0={mean:g}, kappa={k:g}, seed={seed}, mass drift={np.max(abs(mass-mean)):.2e}',flush=True)
            for t,c,e,m in zip(ts,fs,en,mass):
                q,sp,count,power,width,sigma,peak=features(c,s['domain']);
                if np.isfinite(width): fields.append(c.astype(np.float32)); spectra.append(sp); y.append([width,sigma]); meta.append([i,mean,k,seed,t,peak]); diagnostics.append([e,m])
        np.savez_compressed(OUT/'scattering_data.npz',q=q,counts=count,fields=fields,spectra=spectra,targets=y,meta=meta,diagnostics=diagnostics,settings=json.dumps(s))
    (OUT/'model.joblib').unlink(missing_ok=True)
    z=load(); q=z['q']; meta=z['meta']; Y=z['targets']; S=z['spectra']; s=json.loads(str(z['settings'])); fields=z['fields']; dg=z['diagnostics']; ids=np.where(meta[:,0]==meta[0,0])[0]; ix=ids[np.linspace(0,len(ids)-1,4).astype(int)]
    writecsv(OUT/'scattering_labels.csv',['trajectory','mean_c','kappa','seed','time','q_peak','chord_width','composition_std','free_energy_density','mean_c_measured'],[list(m)+list(y)+list(d) for m,y,d in zip(meta,Y,dg)])
    writecsv(OUT/'scattering_profiles.csv',['trajectory','time']+[f'q={x:.6g}' for x in q],[list(m[[0,4]])+list(sp) for m,sp in zip(meta,S)])
    fig,ax=plt.subplots(2,4,figsize=(13,6.1),layout='constrained')
    for j,i in enumerate(ix):
        im=ax[0,j].imshow(fields[i].T,origin='lower',cmap='coolwarm',vmin=0,vmax=1); ax[0,j].set_title(f't={meta[i,4]:g}'); ax[0,j].set_xticks([]); ax[0,j].set_yticks([])
        power=radial_spectrum(fields[i],s['domain'])[3]; ax[1,j].imshow(np.log10(np.fft.fftshift(power)+1e-12),cmap='magma',vmin=-10,vmax=-2,origin='lower'); n=len(power); ax[1,j].set_xlim(n/2-20,n/2+20); ax[1,j].set_ylim(n/2-20,n/2+20); ax[1,j].set_xticks([]); ax[1,j].set_yticks([])
    ax[0,0].set_ylabel('Composition'); ax[1,0].set_ylabel('log Fourier power'); fig.colorbar(im,ax=ax[0,:].tolist(),label='c'); save(fig,'01_microstructures_fft.png')
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for i in ix: ax[0].plot(q,S[i],label=f't={meta[i,4]:g}'); ax[1].plot(q,S[i]/max(S[i].max(),1e-30),label=f't={meta[i,4]:g}')
    for a in ax: a.set(xlabel='q (inverse model length)',xlim=(0,min(3,q[-1]))); a.legend()
    ax[0].set(ylabel='Mean Fourier power / mode',title='Absolute model intensity'); ax[1].set(ylabel='Peak-normalized intensity',title='Peak shift / shape'); save(fig,'02_scattering_evolution.png')
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for i in np.unique(meta[:,0]):
        mask=meta[:,0]==i; ax[0].plot(meta[mask,4],dg[mask,1]-meta[mask,1]); ax[1].plot(meta[mask,4],dg[mask,0]);
    ax[0].set(xlabel='Model time',ylabel='Mean concentration drift',title='Mass conservation'); ax[1].set(xlabel='Model time',ylabel='Free energy density',title='Free-energy evolution'); save(fig,'03_solver_checks.png')
    print(f'{len(Y)} spectra from {len(np.unique(meta[:,0]))} trajectories; elapsed {time.perf_counter()-t0:.1f} s')

def transform(S): return np.log10(np.maximum(S,1e-14))
def train():
    init(); z=load(); S=z['spectra']; Y=z['targets']; meta=z['meta']; counts=z['counts']; groups=meta[:,0]; X=transform(S)
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=C.SEED).split(X,Y,groups)); model=RandomForestRegressor(n_estimators=180,min_samples_leaf=2,random_state=C.SEED,n_jobs=2).fit(X[tr],Y[tr]); pred=model.predict(X[te]);
    # Non-ML baseline: fitted geometry factor times wavelength, and exact Parseval variance.
    wave=2*np.pi/meta[:,5]; factor=float(np.sum(wave[tr]*Y[tr,0])/np.sum(wave[tr]**2)); baseline=np.c_[factor*wave[te],np.sqrt(S[te]@counts)]
    metrics={}; fig,ax=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    for j,name in enumerate(['chord_width','composition_std']):
        mae=mean_absolute_error(Y[te,j],pred[:,j]); rmse=np.sqrt(mean_squared_error(Y[te,j],pred[:,j])); bmae=mean_absolute_error(Y[te,j],baseline[:,j]); metrics[name]=dict(ML_MAE=mae,ML_RMSE=rmse,baseline_MAE=bmae); low=min(Y[te,j].min(),pred[:,j].min(),baseline[:,j].min()); high=max(Y[te,j].max(),pred[:,j].max(),baseline[:,j].max()); ax[j].plot([low,high],[low,high],'k--',lw=1); ax[j].scatter(Y[te,j],baseline[:,j],marker='x',alpha=.5,label='Physics baseline'); ax[j].scatter(Y[te,j],pred[:,j],s=18,alpha=.7,label='ML'); ax[j].set(xlabel='Real-space label',ylabel='Predicted',title=f'{name}\nML MAE={mae:.3g}, baseline MAE={bmae:.3g}'); ax[j].legend(fontsize=8)
    save(fig,'04_heldout_parity.png'); metrics['train_trajectories']=sorted(set(groups[tr].astype(int).tolist())); metrics['test_trajectories']=sorted(set(groups[te].astype(int).tolist())); (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)); writecsv(OUT/'heldout_predictions.csv',['trajectory','time','width_true','std_true','width_ML','std_ML','width_baseline','std_Parseval'],[list(m[[0,4]])+list(y)+list(p)+list(b) for m,y,p,b in zip(meta[te],Y[te],pred,baseline)]); print(json.dumps(metrics,indent=2));
    # Refitting only after holdout evaluation; independent unknowns remain unseen.
    model.fit(X,Y); factor=float(np.sum(wave*Y[:,0])/np.sum(wave**2)); joblib.dump(dict(model=model,factor=factor),OUT/'model.joblib')
def unknown():
    init(); z=load(); s=json.loads(str(z['settings']));
    if not (OUT/'model.joblib').exists(): raise SystemExit('Run 02_train_scattering_model.py first.')
    pack=joblib.load(OUT/'model.joblib'); cases=C.UNKNOWN_CASES; times=C.UNKNOWN_TIMES
    if len(cases)!=len(times): raise SystemExit('Supply one UNKNOWN_TIME per UNKNOWN_CASE.')
    rows=[]; fields=[]; spectra=[]; q=z['q'];
    for (mean,k,seed),t in zip(cases,times):
        if np.any(np.all(np.isclose(z['meta'][:,1:4],[mean,k,seed]),axis=1)): raise SystemExit('Unknown must be an independent trajectory.')
        if not (0<t<=s['T']): raise SystemExit('Unknown time must be within saved dataset simulation duration.')
        if not (z['meta'][:,1].min()<=mean<=z['meta'][:,1].max() and z['meta'][:,2].min()<=k<=z['meta'][:,2].max()): print('WARNING: unknown outside training parameter ranges.')
        ts,fs,_,_=simulate(mean,k,seed,**s,times=[t]); c=fs[0]; _,sp,counts,_,width,sigma,peak=features(c,s['domain']); pred=pack['model'].predict(transform(sp[None,:]))[0]; base=[pack['factor']*2*np.pi/peak,np.sqrt(sp@counts)]; rows.append([mean,k,seed,ts[0],*pred,*base,width,sigma]); fields.append(c); spectra.append(sp); print(f'Unknown {len(rows)}: ML width={pred[0]:.3f}, std={pred[1]:.3f}; predictions saved before reveal.')
    writecsv(OUT/'unknown_predictions.csv',['mean_c','kappa','seed','time','width_ML','std_ML','width_baseline','std_Parseval','width_true','std_true'],rows)
    n=len(rows); fig,ax=plt.subplots(1,n,figsize=(4*n,3.6),squeeze=False,layout='constrained')
    for j,sp in enumerate(spectra): ax[0,j].plot(q,sp); ax[0,j].set(title=f'Unknown {j+1}',xlabel='q',ylabel='Power / mode',xlim=(0,min(3,q[-1])))
    save(fig,'05_unknown_spectra.png'); fig,ax=plt.subplots(1,n,figsize=(4*n,4.3),squeeze=False,layout='constrained')
    for j,(c,r) in enumerate(zip(fields,rows)):
        ax[0,j].imshow(c.T,origin='lower',vmin=0,vmax=1,cmap='coolwarm'); ax[0,j].set_xticks([]); ax[0,j].set_yticks([]); ax[0,j].set_title(f'Unknown {j+1} — revealed'); ax[0,j].set_xlabel(f'Width: ML {r[4]:.2f}, actual {r[8]:.2f}\nStd: ML {r[5]:.3f}, actual {r[9]:.3f}')
    save(fig,'06_unknown_reveal.png')

def experiment():
    init(); z=load(); m=z['meta']; ids=np.where(m[:,0]==C.EXPERIMENT_TRAJECTORY)[0];
    if len(ids)<2: raise SystemExit('Select a valid EXPERIMENT_TRAJECTORY index.')
    ex=np.genfromtxt(BASE/'experimental_data'/'Fe35Cr_SANS.csv',delimiter=',',names=True); t=m[ids,4]; wave=2*np.pi/m[ids,5]; tx=ex['aging_hours']; wx=ex['wavelength_nm']; err=ex['reported_uncertainty_nm']; fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    ax[0].errorbar(tx,wx,yerr=err,fmt='o-',capsize=3); ax[0].set(xscale='log',xlabel='Aging time (h)',ylabel='SANS wavelength (nm)',title='Fe–35Cr at 773 K (experiment)'); ax[1].plot(t,wave,'o-'); ax[1].set(xscale='log',xlabel='Model time',ylabel='PF wavelength (model length)',title='Uncalibrated 2D simulation'); ax[2].plot(tx/tx[0],wx/wx[0],'o-',label='Experiment'); ax[2].plot(t/t[0],wave/wave[0],'s-',label='Phase field'); ax[2].set(xscale='log',xlabel='Time / first saved time',ylabel='Wavelength / first value',title='Relative trends only'); ax[2].legend(); fig.suptitle('Xu et al. (2016), Table II — no fit of physical length or time scales'); save(fig,'07_experimental_comparison.png'); writecsv(OUT/'experiment_peak_positions.csv',['aging_hours','wavelength_nm','q_peak_nm_inverse'],[[a,b,2*np.pi/b] for a,b in zip(tx,wx)]); print('Experimental comparison is a trend comparison, not an experimental ML inference.')
