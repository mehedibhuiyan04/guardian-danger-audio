"""Real-background robustness test for the Guardian features (Section IV-E, Table V of the paper).

Features: the deployed 40-feature subset, computed by the app's own C engine (./feat).
Splits: the ten recording-disjoint splits of the paper. SVM: the paper's fixed settings.
Noise, speakers, cities and rooms used in training are different from those used in testing.
"""
import sys,os,json,time;sys.path.insert(0,'/tmp')
from lib import *
from scipy.signal import fftconvolve
from sklearn.svm import SVC
D=sys.argv[1]; Z={}
for a in 'abc':
    z=np.load(f'{D}/noise_{a}.npz')
    for k in z.files: Z[k]=z[k].astype(np.float32)/32767
def hash_(k,s):
    import zlib; return zlib.crc32(f'{k}{s}'.encode())
def pink(r,n):
    s=np.fft.rfft(r.randn(n));f=np.arange(len(s));f[0]=1;return np.fft.irfft(s/np.sqrt(f),n)
def noise(r,kind,n,pool):
    if kind=='white': return r.randn(n)
    if kind=='pink': return pink(r,n)
    P=Z[f'{kind}_{pool}']; i=r.randint(len(P)); a=r.randint(P.shape[1]-n+1); return P[i,a:a+n]
def add(x,v,snr):
    x=x-x.mean(); v=v-v.mean(); return x+v*np.sqrt(np.mean(x**2)/(np.mean(v**2)+1e-12)/10**(snr/10))
def rev(r,x,pool):
    P=Z[f'rir_{pool}']; return fftconvolve(x-x.mean(),P[r.randint(len(P))])[:len(x)]
def scale(x):
    m=np.abs(x).max(); return x/m*20000 if m>0 else x
conds=[('babble',10),('traffic',10),('reverb',None),('trA',None),('trB',None),('babble',0),('traffic',0),('white',10)]
T=time.time();Bk=1935;limit=float(sys.argv[2])
q=np.load('/tmp/clean.npz');nT=len(q['I']);todo=[(k,s,b) for k,s in conds for b in range(0,nT,Bk) if not os.path.exists(f'/tmp/n/{k}_{s}_{b}.npy')]
if todo:
    X,_=load(); print('loaded',round(time.time()-T),flush=True)
    for k,s,b in todo:
        if time.time()-T>limit: print('left',sum(not os.path.exists(f'/tmp/n/{a}_{c}_{d}.npy') for a,c,d in todo));sys.exit()
        Y=[]
        for i in range(b,min(b+Bk,nT)):
            x=X[i];n=len(x);r=np.random.RandomState((hash_(k,s)+i)%2**31)
            if k=='reverb': y=rev(r,x,'te')
            elif k=='trA': y=add(x,noise(r,('white','pink')[r.randint(2)],n,None),r.uniform(0,20))
            elif k=='trB':
                y=rev(r,x,'tr') if r.rand()<.5 else x
                y=add(y,noise(r,('babble','traffic','white','pink')[r.randint(4)],n,'tr'),r.uniform(0,20))
            else: y=add(x,noise(r,k,n,'te'),s)
            Y.append(scale(y).astype(np.float32))
        np.save(f'/tmp/n/{k}_{s}_{b}.npy',feats(Y,'q'))
q=np.load('/tmp/clean.npz');F,I=q['F'],q['I'];y,key,_=meta(I)
N={f'{k}_{s}':np.concatenate([np.load(f'/tmp/n/{k}_{s}_{b}.npy') for b in range(0,nT,Bk)]) for k,s in conds}
R=json.load(open('/tmp/nr.json')) if os.path.exists('/tmp/nr.json') else {}
def met(t,p):
    rec=[np.mean(p[t==c]==c) for c in range(3)]; return [100*np.mean(t==p),100*np.mean(rec)]+[100*v for v in rec]
for seed in range(1+len(R.get('clean',{}).get('clean',[])),11):
    if time.time()-T>limit: sys.exit(print('svm next seed',seed))
    tr,te=split(y,key,seed)
    for name,ex in(('clean',None),('white_pink','trA_None'),('real_noise','trB_None')):
        A=F[tr] if ex is None else np.vstack([F[tr],N[ex][tr]]); b=y[tr] if ex is None else np.r_[y[tr],y[tr]]
        ok=~np.isnan(A).any(1);A,b=A[ok],b[ok]
        m,sd=A.mean(0),A.std(0,ddof=1);sd[sd==0]=1
        clf=SVC(C=458.714,gamma=1/11.955**2,cache_size=800).fit((A-m)/sd,b)
        for cond,G in {'clean':F,**{k:v for k,v in N.items() if k[:3] not in ('trA','trB')}}.items():
            g=G[te];bad=np.isnan(g).any(1);p=clf.predict((np.nan_to_num(g)-m)/sd);p[bad]=-1
            R.setdefault(name,{}).setdefault(cond,[]).append(met(y[te],p))
    json.dump(R,open('/tmp/nr.json','w'))
print('nan',{k:int(np.isnan(v).any(1).sum()) for k,v in N.items()})
json.dump(R,open('/tmp/noise_results.json','w'))
for n,d in R.items():
    print('==',n)
    for c,v in d.items():
        v=np.array(v);print(f"{c:12s} acc {v[:,0].mean():.2f} ± {v[:,0].std(ddof=1):.2f} | seed1 {v[0,0]:.2f} | recall C/N/W {v[:,2].mean():.1f} {v[:,3].mean():.1f} {v[:,4].mean():.1f}")
