"""Nested hyperparameter tuning of the SVM (Section IV-D of the paper).

Split 1 is the reference split of the paper. Splits 2-10 are new splits drawn with NumPy.
Needs data/Danger_Audio_Features.mat from matlab/extract_features.m.
"""
import numpy as np, time, json, re
from load_features import load
from make_splits import recordings, test_keys
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import wilcoxon
X,y,fn=load()
keys=np.array([f"{l}|"+re.split(r'[\\/]',f)[-1].rsplit('.',1)[0].split('_')[0].strip() for f,l in zip(fn,y)])
ref=np.array([('Child','Normal','Women')[int(k[0])-1]+k[1:] for k in keys])
isorig=np.array([len(re.split(r'[\\/]',f)[-1].rsplit('.',1)[0].split('_'))==2 for f in fn])
def split(seed):
    if seed==1:
        te=np.isin(ref,list(test_keys(1,recordings()))); return ~te,te
    rng=np.random.default_rng(1000+seed); te=np.zeros(len(y),bool)
    for c in (1,2,3):
        u=np.unique(keys[y==c]); rng.shuffle(u); t=u[:int(round(0.2*len(u)))]
        te|=(y==c)&np.isin(keys,t)
    return ~te,te
def gfolds(k,yy,K,seed):
    rng=np.random.default_rng(seed); f=np.zeros(len(k),int)
    for c in (1,2,3):
        u=np.unique(k[yy==c]); rng.shuffle(u); m={kk:i%K for i,kk in enumerate(u)}
        idx=np.where(yy==c)[0]; f[idx]=[m[kk] for kk in k[idx]]
    return f
def zs(a,b):
    mu=a.mean(0); s=a.std(0,ddof=1); s[s==0]=1; return (a-mu)/s,(b-mu)/s
def rank(Z,yy,k,seed):
    f=gfolds(k,yy,5,seed); sc=np.zeros(Z.shape[1])
    for j in range(Z.shape[1]):
        a1=a2=0
        for q in range(5):
            tr,te=f!=q,f==q; x=Z[:,[j]]
            a1+=np.sum(KNeighborsClassifier(1).fit(x[tr],yy[tr]).predict(x[te])==yy[te])
            a2+=np.sum(DecisionTreeClassifier(max_leaf_nodes=101,random_state=0).fit(x[tr],yy[tr]).predict(x[te])==yy[te])
        sc[j]=(a1+a2)/2/len(yy)
    return np.argsort(-sc,kind='stable')
def svm(ks,C): return SVC(C=C,gamma=1/ks**2,decision_function_shape='ovo',cache_size=2000)
KS=[2,4,6,9,12]; BC=[1,3,10,30,100]
out=[]
for s in range(1,11):
    t0=time.time(); tr,te=split(s)
    Ztr,Zte=zs(X[tr],X[te]); ytr,yte=y[tr],y[te]; ktr=keys[tr]
    sel=rank(Ztr,ytr,ktr,s)[:40]
    A,B=zs(Ztr[:,sel],Zte[:,sel])
    fixed=100*np.mean(svm(11.955,458.714).fit(A,ytr).predict(B)==yte)
    f=gfolds(ktr,ytr,3,500+s); cv=np.zeros((len(KS),len(BC)))
    for i,ks in enumerate(KS):
        for j,C in enumerate(BC):
            ok=0
            for q in range(3):
                a,b=zs(Ztr[f!=q][:,sel],Ztr[f==q][:,sel])
                ok+=np.sum(svm(ks,C).fit(a,ytr[f!=q]).predict(b)==ytr[f==q])
            cv[i,j]=100*ok/len(ytr)
    i,j=np.unravel_index(np.argmax(cv),cv.shape)
    yp=svm(KS[i],BC[j]).fit(A,ytr).predict(B)
    nested=100*np.mean(yp==yte)
    out.append(dict(seed=s,fixed=fixed,nested=nested,ks=KS[i],C=BC[j],cv=cv.tolist(),nTest=int(te.sum()),nRecTest=len(np.unique(keys[te]))))
    print(f"seed {s:2d} | fixed {fixed:.2f} | nested {nested:.2f} (KS {KS[i]}, C {BC[j]}) | test {te.sum()} clips | {time.time()-t0:.0f}s",flush=True)
    json.dump(out,open('nested_tuning_results.json','w'),indent=1)
fx=np.array([o['fixed'] for o in out]); ns=np.array([o['nested'] for o in out])
print(f"FIXED  {fx.mean():.2f} +/- {fx.std(ddof=1):.2f}\nNESTED {ns.mean():.2f} +/- {ns.std(ddof=1):.2f}\nmean diff {np.mean(ns-fx):+.2f}, Wilcoxon p={wilcoxon(ns,fx).pvalue:.3f}")
