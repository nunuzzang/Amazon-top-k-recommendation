import os, sys; BASE=os.path.dirname(os.path.abspath(__file__)).replace(chr(92),'/')+'/'; sys.path.insert(0,BASE)
import sys, time; pass
import numpy as np, pandas as pd, scipy.sparse as sp, scipy.linalg as sl
from lib import t, split_last, NU, NI
SS=BASE+''
CA=SS+os.environ.get('CACHE','cache')+'/'
order=pd.unique(np.load(SS+'ord_u.npy')); inv=np.empty(NU,int); inv[order]=np.arange(NU)
def ease(X,lam):
    G=(X.T@X).toarray().astype(np.float32); G[np.diag_indices(NI)]+=lam
    P=sl.inv(G,overwrite_a=True,check_finite=False); del G
    d=np.diag(P).copy(); P/=-d[None,:]; P[np.diag_indices(NI)]=0
    return P
def z(S): return (S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)
for m in sys.argv[1].split(','):
    t0=time.time()
    seed=42 if m=='val' else (int(m[3:]) if m.startswith('val') else None)
    tr=t if seed is None else split_last(t.sample(frac=1,random_state=seed))[0]
    X=sp.csr_matrix((np.ones(len(tr),dtype=np.float32),(tr.user_id,tr.item_id)),shape=(NU,NI))
    rows,cols,vals=[],[],[]
    for d in range(1,11):
        r=np.arange(NU-d); rows+=[r,r+d]; cols+=[r+d,r]; vals+=[np.full(NU-d,1/d)]*2
    B=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(NU,NU))
    N=(B@X[order]).tocsr()[inv].astype(np.float32)
    UI=np.load(CA+f'ui_{m}.npy'); K=len(UI)//NU; I=UI[:,1].reshape(NU,K)
    out=np.zeros((NU,K,3),dtype=np.float32)
    P=ease(X,500.0)
    for st in range(0,NU,2000):
        e=min(st+2000,NU); Xb=X[st:e]
        c=np.take_along_axis(z(np.asarray(N[st:e]@P)),I[st:e],1); out[st:e,:,0]=c
        for k in range(e-st):
            it=Xb[k].indices
            out[st+k,:,1]=P[it][:,I[st+k]].max(0) if len(it) else 0
    del P
    P=ease(X,3000.0)
    for st in range(0,NU,2000):
        e=min(st+2000,NU)
        out[st:e,:,2]=np.take_along_axis(z(np.asarray(X[st:e]@P)),I[st:e],1)
    del P
    np.save(CA+f'ease2_{m}.npy',out.reshape(-1,3)); print(m,'done',round(time.time()-t0),flush=True)
