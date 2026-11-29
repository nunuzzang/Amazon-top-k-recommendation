import os, sys; BASE=os.path.dirname(os.path.abspath(__file__)).replace(chr(92),'/')+'/'; sys.path.insert(0,BASE)
import sys, time; pass
from lib import *
MODE=sys.argv[1]
SEED=int(MODE[3:]) if MODE.startswith('val') and len(MODE)>3 else 42
MODE_BASE='val' if MODE.startswith('val') else 'full'
if MODE_BASE=='val': tr,va=split_last(t.sample(frac=1,random_state=SEED))
else: tr=t
X=sp.csr_matrix((np.ones(len(tr),dtype=np.float32),(tr.user_id,tr.item_id)),shape=(NU,NI)).tocsr()
deg=np.asarray(X.sum(0)).ravel(); du=np.asarray(X.sum(1)).ravel()
Ci=(X.T@(sp.diags(1/np.sqrt(np.maximum(du,1)))@X)).tocsr(); D2=sp.diags(1/np.power(np.maximum(deg,1),0.2)); Siuf=(D2@Ci@D2).tocsr()
Tn=normalize(sp.load_npz(SS+'T.npz')).tocsr()
EI=np.load(SS+'emb/img_emb.npy',allow_pickle=False).astype(np.float32); ET=np.load(SS+'emb/txt_emb.npy',allow_pickle=False).astype(np.float32)
d=np.load(CA+f'rr3_{MODE}.npz'); Uid,Iid=d['U'],d['I']
starts=np.r_[0,np.flatnonzero(np.diff(Uid))+1,len(Uid)]
out=np.zeros((len(Uid),6),dtype=np.float32); t0=time.time()
for a,b in zip(starts[:-1],starts[1:]):
    u=Uid[a]; cand=Iid[a:b]; hist=X.indices[X.indptr[u]:X.indptr[u+1]]
    if len(hist)==0: continue
    S_=Siuf[hist][:,cand].toarray(); out[a:b,0]=S_.max(0)
    Tc=(Tn[hist]@Tn[cand].T).toarray(); out[a:b,1]=Tc.max(0); out[a:b,2]=Tc.mean(0)
    Ic=EI[hist]@EI[cand].T; out[a:b,3]=Ic.max(0); out[a:b,4]=Ic.mean(0)
    out[a:b,5]=(ET[hist]@ET[cand].T).max(0)
print('done', round(time.time()-t0), flush=True)
np.save(CA+f'rr4add_{MODE}.npy', out)
