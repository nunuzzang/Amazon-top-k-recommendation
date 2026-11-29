import os, sys; BASE=os.path.dirname(os.path.abspath(__file__)).replace(chr(92),'/')+'/'; sys.path.insert(0,BASE)
import sys, time
import numpy as np, pandas as pd, scipy.sparse as sp
from lib import t, split_last, NU, NI
CA=BASE+os.environ.get('CACHE','cache')+'/'
for m in sys.argv[1].split(','):
    t0=time.time()
    seed=None if m=='full' else (42 if m=='val' else int(m[3:]))
    tr=t if seed is None else split_last(t.sample(frac=1,random_state=seed))[0]
    s=tr.sort_values(['user_id','timestamp']); u=s.user_id.values; it=s.item_id.values
    rows,cols,vals=[],[],[]
    for d in [1,2,3]:
        ok=u[d:]==u[:-d]; a=it[:-d][ok]; b=it[d:][ok]
        rows+=[a,b]; cols+=[b,a]; vals+=[np.full(ok.sum(),1.0/d,np.float32)]*2
    A=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(NI,NI)); A.setdiag(0); A.eliminate_zeros()
    deg=np.asarray((A>0).sum(0)).ravel(); D=sp.diags(1/np.sqrt(np.maximum(deg,1)))
    An=(D@A@D).tocsr()
    X=sp.csr_matrix((np.ones(len(tr),dtype=np.float32),(tr.user_id,tr.item_id)),shape=(NU,NI))
    UI=np.load(CA+f'ui_{m}.npy'); cu=UI[:,0].astype(np.int64); ci=UI[:,1].astype(np.int64)
    out=np.zeros((len(UI),4),np.float32)
    cs=np.searchsorted(cu,np.arange(0,NU+2000,2000).clip(max=NU))
    for k in range(len(cs)-1):
        a0,a1=cs[k],cs[k+1]
        if a0==a1: continue
        st=k*2000; Xb=X[st:st+2000]
        S1=(Xb@An).toarray(); S2=(Xb@A).toarray()
        r=cu[a0:a1]-st; c=ci[a0:a1]
        out[a0:a1,0]=S1[r,c]; out[a0:a1,1]=S2[r,c]
    lt=s.groupby('user_id').tail(3); L=sp.csr_matrix((np.ones(len(lt),np.float32),(lt.user_id,lt.item_id)),shape=(NU,NI))
    for k in range(len(cs)-1):
        a0,a1=cs[k],cs[k+1]
        if a0==a1: continue
        st=k*2000; S3=(L[st:st+2000]@An).toarray(); out[a0:a1,2]=S3[cu[a0:a1]-st,ci[a0:a1]]
    nh=np.asarray(X.sum(1)).ravel()[cu]; out[:,0]/=np.maximum(nh,1); out[:,1]/=np.maximum(nh,1)
    f=pd.Series(out[:,0]); g=f.groupby(cu); out[:,3]=((f-g.transform('mean'))/(g.transform('std')+1e-9)).values
    np.save(CA+f'seqn_{m}.npy',out); print(m,'nnz',A.nnz,round(time.time()-t0),flush=True)
