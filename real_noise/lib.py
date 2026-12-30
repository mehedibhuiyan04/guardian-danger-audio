import numpy as np,pickle,json,subprocess,os
from collections import defaultdict
fs=json.load(open('/tmp/fs.json'))
def feats(X,tag):
    ch=np.array_split(np.arange(len(X)),4);ps=[]
    for k,ix in enumerate(ch):
        with open(f'/tmp/{tag}{k}.in','wb') as f:
            for i in ix: f.write(np.int32(len(X[i])).tobytes()+np.asarray(X[i],np.float32).tobytes())
        ps.append(subprocess.Popen(['/tmp/e/feat',f'/tmp/{tag}{k}.out',f'/tmp/{tag}{k}.in']))
    [p.wait() for p in ps]
    r=np.concatenate([np.fromfile(f'/tmp/{tag}{k}.out').reshape(-1,40) for k in range(4)])
    for k in range(4): os.remove(f'/tmp/{tag}{k}.in');os.remove(f'/tmp/{tag}{k}.out')
    return r
def load():
    X=[];I=[]
    for i in range(0,len(fs),500):
        for j,(r,x) in enumerate(pickle.load(open(f'/tmp/ch/{i}.pkl','rb'))):
            if r: X.append(x);I.append(i+j)
    return X,np.array(I)
def meta(I):
    y=np.array([dict(Child=0,Normal=1,Women=2)[fs[i][0]] for i in I]); st=[os.path.splitext(os.path.basename(fs[i][1]))[0].split('_') for i in I]
    k=np.array([f'{a}|{s[0].strip()}' for a,s in zip(y,st)]); return y,k,np.array([len(s)==2 for s in st])
def split(y,k,seed):
    te=np.zeros(len(y),bool)
    for c in range(3):
        u=np.array(sorted(set(k[y==c]))); p=np.random.RandomState(seed*100+c+1).rand(len(u)).argsort(kind='stable')
        te|=np.isin(k,u[p[:int(len(u)*.2+.5)]])
    return ~te,te
