"""Read the dataset clips, resample them from 40 to 16 kHz, and cache them in /tmp/ch."""
import os,numpy as np,time,json,pickle
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import resample_poly
from scipy.io import wavfile
T=time.time(); os.makedirs('/tmp/ch',exist_ok=True)
if not os.path.exists('/tmp/fs.json'):
    root=os.environ['DANGER_AUDIO_WAV']   # folder with the unzipped dataset
    fs=sorted((os.path.basename(d),os.path.join(d,x)) for d,_,n in os.walk(root) for x in n if x.lower().endswith('.wav'))
    json.dump(fs,open('/tmp/fs.json','w'))
fs=json.load(open('/tmp/fs.json')); print(len(fs),'list',time.time()-T)
def rd(a):
    if os.path.getsize(a[1])<100: return 0,None
    r,x=wavfile.read(a[1])
    if len(x)==0: return 0,None
    x=x.astype(float); x=x.mean(1) if x.ndim>1 else x
    return r,resample_poly(x,2,5).astype(np.float32) if r==40000 else x.astype(np.float32)
B=500;n=0
with ThreadPoolExecutor(12) as p:
    for i in range(0,len(fs),B):
        f=f'/tmp/ch/{i}.pkl'
        if os.path.exists(f): continue
        if time.time()-T>140: break
        r=list(p.map(rd,fs[i:i+B])); pickle.dump(r,open(f,'wb')); n+=B
print('read',n,'in',time.time()-T,'chunks',len(os.listdir('/tmp/ch')),'/',-(-len(fs)//B))
