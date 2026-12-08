"""Finished classroom scripts. All paths relative to this file."""
from pathlib import Path
import csv,json,shutil,itertools,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix,accuracy_score
import joblib
import config as C
from phase_field import run,local_energy
BASE=Path(__file__).resolve().parent; OUT=BASE/'results'; P=OUT/'plots'; REF=BASE/'reference_data'
def init(): P.mkdir(parents=True,exist_ok=True)
def writecsv(path,header,rows):
    with path.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)
def save(fig,name): fig.savefig(P/name,dpi=150,bbox_inches='tight'); plt.close(fig)
def settings(): return dict(N=C.GRID_SIZE,domain=C.DOMAIN_SIZE,T=C.FINAL_TIME,W=C.W,M=C.MOBILITY,tol=C.GROWTH_TOL)
def load():
    if not (OUT/'training_data.npz').exists(): raise SystemExit('Run 01_generate_training_data.py first.')
    return np.load(OUT/'training_data.npz',allow_pickle=False)
def generate(reference=False):
    init(); start=time.perf_counter()
    if reference:
        shutil.copyfile(REF/'training_data.npz',OUT/'training_data.npz'); print('Using genuine precomputed default PF dataset; sweep settings ignored.')
    else:
        X=np.array(list(itertools.product(C.INITIAL_RADII,C.DRIVING_FORCES,C.KAPPA_VALUES)),float)
        if X.ndim!=2 or X.shape[1]!=3 or any(len(np.unique(X[:,i]))<2 for i in range(3)): raise ValueError('Use at least two distinct radii, driving forces and kappa values.')
        if len(np.unique(X,axis=0))!=len(X): raise ValueError('Duplicate cases.')
        fields=[]; hist=[]; rates=[]; labels=[]; dt=[]; times=np.linspace(0,C.FINAL_TIME,101)
        for i,(r,d,k) in enumerate(X):
            a,b,h,v,l,t=run(r,d,k,**settings()); fields.append([a,b]); hist.append(np.column_stack([times]+[np.interp(times,h[:,0],h[:,j]) for j in range(1,5)])); rates.append(v); labels.append(l); dt.append(t)
            print(f'{i+1:3}/{len(X)} R={r:g} drive={d:g} kappa={k:g}: {l}, v={v:+.4f}',flush=True)
        np.savez_compressed(OUT/'training_data.npz',X=X,fields=np.array(fields,dtype=np.float32),history=hist,rates=rates,labels=labels,dt=dt,settings=json.dumps(settings()))
    # Remove previous model so a new dataset cannot silently use an old model.
    (OUT/'classifier.joblib').unlink(missing_ok=True)
    z=load(); X=z['X']; y=z['labels']; h=z['history']; meta=json.loads(str(z['settings'])); domain=meta['domain']
    writecsv(OUT/'training_data.csv',['R0','drive','kappa','growth_rate','outcome','dt'],[list(x)+[v,l,t] for x,v,l,t in zip(X,z['rates'],y,z['dt'])])
    ds=np.unique(X[:,1]); ks=np.unique(X[:,2]); ids=np.where((X[:,1]==ds[max(0,len(ds)//2-1)])&(X[:,2]==ks[len(ks)//2]))[0]; ids=ids[np.argsort(X[ids,0])]
    fig,ax=plt.subplots(2,len(ids),figsize=(2.3*len(ids),4.5),squeeze=False,layout='constrained')
    for j,i in enumerate(ids):
        for a,f in zip(ax[:,j],z['fields'][i]): im=a.imshow(f.T,origin='lower',extent=[0,domain,0,domain],vmin=0,vmax=1,cmap='viridis'); a.set_xticks([]); a.set_yticks([])
        ax[0,j].set_title(f'R0={X[i,0]:g}'); ax[1,j].set_xlabel(y[i])
    ax[0,0].set_ylabel('Initial'); ax[1,0].set_ylabel('Final'); fig.colorbar(im,ax=ax.ravel().tolist(),label='Phase field'); fig.suptitle(f'Drive={X[ids[0],1]:g}, kappa={X[ids[0],2]:g}'); save(fig,'01_initial_final.png')
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for i in ids: ax[0].plot(h[i,:,0],h[i,:,1],label=f'R0={X[i,0]:g}'); ax[1].plot(h[i,:,0],h[i,:,3])
    ax[0].set(xlabel='Model time',ylabel='Effective radius'); ax[1].set(xlabel='Model time',ylabel='Total free energy'); ax[0].legend(); save(fig,'02_growth_energy.png')
    print('Dataset:',dict(zip(*np.unique(y,return_counts=True))),f'Elapsed {time.perf_counter()-start:.1f} s')
def train():
    init(); z=load(); X=z['X']; y=z['labels']; keep=y!='stationary'; X=X[keep]; y=(y[keep]=='grow').astype(int)
    groups=np.array([f'{d:g}/{k:g}' for r,d,k in X]); splitter=GroupShuffleSplit(n_splits=30,test_size=.25,random_state=C.SEED)
    for tr,te in splitter.split(X,y,groups):
        if len(set(y[tr]))==2 and len(set(y[te]))==2: break
    else: raise SystemExit('Need growth and shrinkage in both training and test groups; broaden your sweep.')
    def new(): return make_pipeline(StandardScaler(),LogisticRegression(C=10,max_iter=1000,random_state=C.SEED))
    m=new().fit(np.log(X[tr]),y[tr]); pred=m.predict(np.log(X[te])); trainacc=m.score(np.log(X[tr]),y[tr]); acc=accuracy_score(y[te],pred); cm=confusion_matrix(y[te],pred,labels=[0,1]); fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained'); ax[0].imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2): ax[0].text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax[0].set(xticks=[0,1],yticks=[0,1],xticklabels=['Shrink','Grow'],yticklabels=['Shrink','Grow'],xlabel='Predicted',ylabel='Actual',title=f'Group-held-out accuracy {acc:.1%}'); ax[1].bar(['log radius','log drive','log kappa'],m[-1].coef_[0]); ax[1].axhline(0,color='k',lw=.8); ax[1].set(ylabel='Standardized logistic coefficient',title='Learned parameter effects'); save(fig,'03_classifier.png')
    writecsv(OUT/'heldout_predictions.csv',['R0','drive','kappa','actual','predicted','p_grow'],[list(x)+[a,b,p] for x,a,b,p in zip(X[te],y[te],pred,m.predict_proba(np.log(X[te]))[:,1])]); (OUT/'metrics.json').write_text(json.dumps(dict(train_accuracy=trainacc,test_accuracy=acc,n_train=len(tr),n_test=len(te),test_groups=sorted(set(groups[te])),confusion_matrix=cm.tolist()),indent=2))
    joblib.dump(new().fit(np.log(X),y),OUT/'classifier.joblib'); print(f'Train {trainacc:.1%}; held-out {acc:.1%}; refit on {len(X)} nonstationary cases.')
def model():
    if not (OUT/'classifier.joblib').exists(): raise SystemExit('Run 02_train_classifier.py first.')
    return joblib.load(OUT/'classifier.joblib')
def prob(m,X): return m.predict_proba(np.log(np.atleast_2d(X)))[:,1]
def boundary(m,d,k,lo,hi):
    a=m.decision_function(np.log([[lo,d,k],[hi,d,k]]));
    if a[0]*a[1]>0 or abs(a[1]-a[0])<1e-12: return np.nan
    return float(np.exp(np.log(lo)-a[0]*(np.log(hi)-np.log(lo))/(a[1]-a[0])))
def diagram():
    init(); z=load(); m=model(); X=z['X']; y=z['labels']; lo,hi=X[:,0].min(),X[:,0].max(); ds=np.linspace(X[:,1].min(),X[:,1].max(),140); rs=np.linspace(lo,hi,160); ks=np.unique(X[:,2]); D,R=np.meshgrid(ds,rs); fig,axes=plt.subplots(1,len(ks),figsize=(4.5*len(ks),4.3),squeeze=False,layout='constrained'); rows=[]
    for k,ax in zip(ks,axes.flat):
        pp=prob(m,np.c_[R.ravel(),D.ravel(),np.full(R.size,k)]).reshape(R.shape); im=ax.contourf(D,R,pp,levels=np.linspace(0,1,21),cmap='RdBu',vmin=0,vmax=1); bc=[boundary(m,d,k,lo,hi) for d in ds]; ax.plot(ds,bc,'k--',label='ML p=0.5')
        for l,marker in [('grow','o'),('shrink','x'),('stationary','D')]:
            mask=(X[:,2]==k)&(y==l); ax.scatter(X[mask,1],X[mask,0],marker=marker,s=30,c='black',label=l)
        ax.set(xlabel='Driving force',ylabel='Initial radius',title=f'kappa={k:g}'); rows.extend([[d,k,b] for d,b in zip(ds,bc)])
    axes.flat[0].legend(fontsize=8); fig.colorbar(im,ax=axes.ravel().tolist(),label='Model probability of growth'); save(fig,'04_nucleation_diagram.png'); writecsv(OUT/'ml_boundary.csv',['drive','kappa','critical_radius'],rows)
def validate():
    init(); z=load(); m=model(); X=z['X']; s=json.loads(str(z['settings'])); lo=X.min(0); hi=X.max(0)
    if C.VALIDATION_CASES is None:
        rng=np.random.default_rng(C.SEED+1); cand=rng.uniform(lo,hi,size=(6000,3)); pp=prob(m,cand); ids=[]
        for target in [.95,.85,.05,.15,.48,.52]:
            for i in np.argsort(abs(pp-target)):
                if i not in ids and all(np.linalg.norm((cand[i]-cand[j])/(hi-lo+1e-12))>.10 for j in ids): ids.append(i); break
        cases=cand[ids]
    else: cases=np.asarray(C.VALIDATION_CASES,float)
    if cases.ndim!=2 or cases.shape[1]!=3 or len(cases)<1 or np.any(cases<lo) or np.any(cases>hi): raise SystemExit('Validation triples must be within sampled ranges.')
    if any(np.any(np.all(np.isclose(X,v),axis=1)) for v in cases): raise SystemExit('Choose new cases, not training cases.')
    predictions=prob(m,cases); rows=[]; fields=[]
    for (r,d,k),p in zip(cases,predictions):
        label='grow' if p>=.5 else 'shrink'; print(f'R={r:.3f} drive={d:.4f} kappa={k:.3f}: ML {label} (p={p:.3f})',flush=True); a,b,h,v,l,dt=run(r,d,k,**s); rows.append([r,d,k,p,label,v,l,'ambiguous' if l=='stationary' else str(l==label)]); fields.append([a,b]); print('  PF:',l)
    writecsv(OUT/'validation.csv',['R0','drive','kappa','p_grow','ML','growth_rate','PF','agreement'],rows)
    n=len(rows); fig,ax=plt.subplots(2,n,figsize=(2.5*n,5),squeeze=False,layout='constrained')
    for j,row in enumerate(rows):
        for a,f in zip(ax[:,j],fields[j]): a.imshow(f.T,vmin=0,vmax=1,cmap='viridis',origin='lower'); a.set_xticks([]); a.set_yticks([])
        ax[0,j].set_title(f'R={row[0]:.2f}\nd={row[1]:.3f}, k={row[2]:.2f}',fontsize=9); ax[0,j].set_xlabel(f'ML: {row[4]} ({row[3]:.2f})'); ax[1,j].set_xlabel(f'PF: {row[6]}')
    ax[0,0].set_ylabel('Initial'); ax[1,0].set_ylabel('Final'); save(fig,'05_validation.png')
def theory():
    init(); z=load(); X=z['X']; s=json.loads(str(z['settings'])); m=model(); lo,hi=X[:,0].min(),X[:,0].max(); ds=np.linspace(X[:,1].min(),X[:,1].max(),120); ks=np.unique(X[:,2]); rows=[]; fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for k in ks:
        line,=ax[0].plot(ds,[boundary(m,d,k,lo,hi) for d in ds],label=f'ML k={k:g}'); ax[0].plot(ds,np.sqrt(2*k*s['W'])/(6*ds),'--',color=line.get_color(),label=f'CNT k={k:g}')
    for d,k in C.THEORY_CASES:
        if not (ds[0]<=d<=ds[-1] and ks[0]<=k<=ks[-1]): print(f'Skipping out-of-range theory case {d,k}'); continue
        a,b=float(lo),float(hi); la=run(a,d,k,**s)[4]; lb=run(b,d,k,**s)[4]; pf=np.nan; half=np.nan
        if la=='shrink' and lb=='grow':
            for j in range(7):
                mid=(a+b)/2; l=run(mid,d,k,**s)[4]
                if l=='stationary': break
                if l=='grow': b=mid
                else: a=mid
            pf=(a+b)/2; half=(b-a)/2; ax[0].errorbar(d,pf,yerr=half,fmt='ko',capsize=3,label='PF bracket' if not rows else None)
        rows.append([d,k,boundary(m,d,k,lo,hi),np.sqrt(2*k*s['W'])/(6*d),pf,half,la,lb]); print('Theory check:',rows[-1],flush=True)
    ax[0].set(xlabel='Driving force',ylabel='Critical initial radius',title='ML, CNT and direct PF brackets'); ax[0].legend(fontsize=7,ncol=2)
    phi=np.linspace(0,1,300)
    for d in np.unique(X[:,1]): ax[1].plot(phi,local_energy(phi,s['W'],d),label=f'drive={d:g}')
    ax[1].set(xlabel='Phase field',ylabel='Local free energy',title='Thermodynamic driving force'); ax[1].legend(); save(fig,'06_theory_comparison.png'); writecsv(OUT/'theory_comparison.csv',['drive','kappa','ML_Rc','CNT_Rc','PF_Rc_midpoint','PF_bracket_halfwidth','low_outcome','high_outcome'],rows)
