import os, sys; BASE=os.path.dirname(os.path.abspath(__file__)).replace(chr(92),'/')+'/'; sys.path.insert(0,BASE)
import sys, time
import numpy as np, pandas as pd
from gensim.models import Word2Vec
from lib import t, split_last, NU, NI
CA=BASE+os.environ.get('CACHE','cache')+'/'
nz=lambda a: a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-9)
for m in sys.argv[1].split(','):
    t0=time.time()
    seed=None if m=='full' else (42 if m=='val' else int(m[3:]))
    tr=t if seed is None else split_last(t.sample(frac=1,random_state=seed))[0]
    s=tr.sort_values(['user_id','timestamp'])
    seqs=[list(map(str,g)) for g in s.groupby('user_id').item_id.apply(list).values]
    w2v=Word2Vec(seqs,vector_size=64,window=8,min_count=1,sg=1,negative=10,epochs=25,workers=os.cpu_count(),seed=0)
    V=np.zeros((NI,64),np.float32)
    for k in w2v.wv.index_to_key: V[int(k)]=w2v.wv[k]
    Vn=nz(V)
    hist=s.groupby('user_id').item_id.apply(np.array).reindex(range(NU))
    P=np.zeros((NU,64),np.float32)
    for u,h in hist.items():
        if isinstance(h,np.ndarray): P[u]=Vn[h].mean(0)
    Pn=nz(P)
    UI=np.load(CA+f'ui_{m}.npy'); cu=UI[:,0].astype(np.int64); ci=UI[:,1].astype(np.int64)
    out=np.zeros((len(UI),3),np.float32)
    out[:,0]=(Pn[cu]*Vn[ci]).sum(1)
    ucs=np.r_[0,np.flatnonzero(np.diff(cu))+1,len(cu)]
    for a0,a1 in zip(ucs[:-1],ucs[1:]):
        h=hist.iloc[cu[a0]]
        if isinstance(h,np.ndarray):
            S=Vn[h]@Vn[ci[a0:a1]].T; out[a0:a1,1]=S.max(0); out[a0:a1,2]=np.sort(S,0)[-3:].mean(0) if len(h)>=3 else S.mean(0)
    np.save(CA+f'i2v8_{m}.npy',out); print(m,round(time.time()-t0),flush=True)
