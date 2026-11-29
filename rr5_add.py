import os, sys; BASE=os.path.dirname(os.path.abspath(__file__)).replace(chr(92),'/')+'/'; sys.path.insert(0,BASE)
import sys, time; pass
from lib import *
MODE=sys.argv[1]
SEED=int(MODE[3:]) if MODE.startswith('val') and len(MODE)>3 else 42
MODE_BASE='val' if MODE.startswith('val') else 'full'
if MODE_BASE=='val': tr,va=split_last(t.sample(frac=1,random_state=SEED))
else: tr=t
X=sp.csr_matrix((np.ones(len(tr),dtype=np.float32),(tr.user_id,tr.item_id)),shape=(NU,NI)).tocsr()
L=np.load(SS+os.environ.get('GPUOUT','gpuout')+f'/lgcn_{MODE}.npz',allow_pickle=False); LI=normalize(L['I'].astype(np.float32))
MI=normalize(np.load(CA+f'mf_{MODE}.npz')['I0'])
Tn=normalize(sp.load_npz(SS+'T.npz')).tocsr()
EI=np.load(SS+'emb/img_emb.npy',allow_pickle=False).astype(np.float32); ET=np.load(SS+'emb/txt_emb.npy',allow_pickle=False).astype(np.float32)
meta=pd.read_json(BASE+'data/item_meta.jsonl', lines=True).sort_values('item_id').reset_index(drop=True)
store=pd.factorize(meta['store'].fillna('').astype(str).str.lower().str.strip())[0]
leaf=pd.factorize(meta['categories'].apply(lambda c: ' > '.join(c[-2:]) if isinstance(c,list) and len(c) else ''))[0]
g2=pd.factorize(meta['categories'].apply(lambda c: c[1] if isinstance(c,list) and len(c)>1 else ''))[0]
del meta
d=np.load(CA+f'rr3_{MODE}.npz'); Uid,Iid=d['U'],d['I']
starts=np.r_[0,np.flatnonzero(np.diff(Uid))+1,len(Uid)]
out=np.zeros((len(Uid),9),dtype=np.float32)
def top2(M): 
    s=np.sort(M,0); return s[-2] if M.shape[0]>1 else s[-1]
for a,b in zip(starts[:-1],starts[1:]):
    u=Uid[a]; cand=Iid[a:b]; hist=X.indices[X.indptr[u]:X.indptr[u+1]]
    if len(hist)==0: continue
    out[a:b,0]=(LI[hist]@LI[cand].T).max(0); out[a:b,1]=(MI[hist]@MI[cand].T).max(0)
    out[a:b,2]=top2((Tn[hist]@Tn[cand].T).toarray()); out[a:b,3]=top2(ET[hist]@ET[cand].T); out[a:b,4]=top2(EI[hist]@EI[cand].T)
    out[a:b,5]=np.isin(store[cand],store[hist]); out[a:b,6]=np.isin(leaf[cand],leaf[hist])
    out[a:b,7]=(g2[cand][:,None]==g2[hist][None,:]).mean(1); out[a:b,8]=len(np.unique(leaf[hist]))/len(hist)
np.save(CA+f'rr5add_{MODE}.npy', out); print('done',flush=True)
