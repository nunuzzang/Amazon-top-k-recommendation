import os, sys; BASE=os.path.dirname(os.path.abspath(__file__)).replace(chr(92),'/')+'/'; sys.path.insert(0,BASE)
import sys, time; pass
from lib import *
MODE=sys.argv[1]
SEED=int(MODE[3:]) if MODE.startswith('val') and len(MODE)>3 else 42
MODE_BASE='val' if MODE.startswith('val') else 'full'
if MODE_BASE=='val': tr,va=split_last(t.sample(frac=1,random_state=SEED))
else: tr=t
X=sp.csr_matrix((np.ones(len(tr),dtype=np.float32),(tr.user_id,tr.item_id)),shape=(NU,NI)).tocsr()
deg=np.asarray(X.sum(0)).ravel()
trt=tr.copy(); trt['day']=trt.timestamp//86400000
grp=trt.groupby(['user_id','day']).ngroup().values
Xs=sp.csr_matrix((np.ones(len(trt),dtype=np.float32),(grp,trt.item_id.values)),shape=(grp.max()+1,NI))
Cs=(Xs.T@Xs).tocsr(); Cs.setdiag(0); Cs.eliminate_zeros()
C=(X.T@X).tocsr(); C.setdiag(0); C.eliminate_zeros()
order=pd.unique(np.load(SS+'ord_u.npy')); inv=np.empty(NU,int); inv[order]=np.arange(NU); Xo=X[order]
NBL={}
for W in [3,10]:
    rows,cols=[],[]
    for d_ in range(1,W+1):
        r=np.arange(NU-d_); rows+=[r,r+d_]; cols+=[r+d_,r]
    B=sp.csr_matrix((np.ones(sum(len(x) for x in rows),dtype=np.float32),(np.concatenate(rows),np.concatenate(cols))),shape=(NU,NU))
    NBL[W]=(B@Xo).tocsr()[inv].tocsr()
d=np.load(CA+f'rr3_{MODE}.npz'); Uid,Iid=d['U'],d['I']; del d
starts=np.r_[0,np.flatnonzero(np.diff(Uid))+1,len(Uid)]
out=np.zeros((len(Uid),6),dtype=np.float32)
for a,b in zip(starts[:-1],starts[1:]):
    u=Uid[a]; cand=Iid[a:b]; hist=X.indices[X.indptr[u]:X.indptr[u+1]]
    if len(hist)==0: continue
    sc=Cs[hist][:,cand].toarray(); out[a:b,0]=sc.max(0); out[a:b,1]=sc.sum(0)
    cc=C[hist][:,cand].toarray(); out[a:b,2]=cc.max(0); out[a:b,3]=(cc>0).sum(0)/len(hist)
    for k,W in enumerate([3,10]):
        out[a:b,4+k]=np.asarray(NBL[W][u,cand].todense()).ravel()/np.maximum(deg[cand]/NU*2*W,1e-6)
np.save(CA+f'rr6add_{MODE}.npy', out); print('done',flush=True)
