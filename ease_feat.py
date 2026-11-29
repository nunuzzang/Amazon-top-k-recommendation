import os, sys; BASE=os.path.dirname(os.path.abspath(__file__)).replace(chr(92),'/')+'/'; sys.path.insert(0,BASE)
import sys, time; pass
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
from lib import t, split_last, NU, NI
CA=BASE+os.environ.get('CACHE','cache')+'/'
lam=float(sys.argv[2])
for m in sys.argv[1].split(','):
    t0=time.time()
    seed=42 if m=='val' else (int(m[3:]) if m.startswith('val') else None)
    tr=t if seed is None else split_last(t.sample(frac=1,random_state=seed))[0]
    X=sp.csr_matrix((np.ones(len(tr),dtype=np.float32),(tr.user_id,tr.item_id)),shape=(NU,NI))
    G=(X.T@X).toarray().astype(np.float32); G[np.diag_indices(NI)]+=lam
    P=sl.inv(G,overwrite_a=True,check_finite=False); del G
    d=np.diag(P).copy(); P/=-d[None,:]; P[np.diag_indices(NI)]=0
    UI=np.load(CA+f'ui_{m}.npy'); K=len(UI)//NU; I=UI[:,1].reshape(NU,K)
    out=np.zeros((NU,K,3),dtype=np.float32)
    for st in range(0,NU,2000):
        S=(X[st:st+2000]@P).astype(np.float32)
        mu=S.mean(1,keepdims=True); sd=S.std(1,keepdims=True)+1e-9
        c=np.take_along_axis(S,I[st:st+2000],1)
        out[st:st+2000,:,0]=c; out[st:st+2000,:,1]=(c-mu)/sd
        out[st:st+2000,:,2]=(-c).argsort(1).argsort(1)/K
    np.save(CA+f'ease_{m}.npy',out.reshape(-1,3))
    print(m,'done',round(time.time()-t0),flush=True)
