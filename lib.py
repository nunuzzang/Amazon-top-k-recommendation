import os, sys; BASE=os.path.dirname(os.path.abspath(__file__)).replace(chr(92),'/')+'/'; sys.path.insert(0,BASE)
import numpy as np, pandas as pd, scipy.sparse as sp, os, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.preprocessing import normalize
SS=BASE+''
CA=SS+os.environ.get('CACHE','cache')+'/'
t=pd.read_csv(BASE+'data/train.csv'); test=pd.read_csv(BASE+'data/test.csv')
NU=t.user_id.max()+1; NI=t.item_id.max()+1
def split_last(df, ratio=0.2):
    rank=df.groupby('user_id').cumcount(ascending=False); n=df.groupby('user_id')['item_id'].transform('size')
    k=(n*ratio).round().clip(lower=1); return df[rank>=k], df[rank<k]
if os.environ.get('NEST'): t=split_last(t.sample(frac=1,random_state=42))[0]
def recall_at_20(recs, va):
    gt=va.groupby('user_id')['item_id'].apply(set); h=tot=0
    for u,it in gt.items(): h+=len(set(recs[u])&it); tot+=min(len(it),20)
    return h/tot
z=lambda a:(a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+1e-8)
def setup(mode, seed=42):
    g={}
    if mode=='val': tr,va=split_last(t.sample(frac=1,random_state=seed)); g['va']=va
    else: tr=t
    g['tr']=tr
    X=sp.csr_matrix((np.ones(len(tr),dtype=np.float32),(tr.user_id,tr.item_id)),shape=(NU,NI)).tocsr(); g['X']=X
    deg=np.asarray(X.sum(0)).ravel(); g['deg']=deg
    du=np.asarray(X.sum(1)).ravel(); g['du']=du
    Ci=(X.T@(sp.diags(1/np.sqrt(np.maximum(du,1)))@X)).tocsr(); D2=sp.diags(1/np.power(np.maximum(deg,1),0.2))
    g['Siuf']=(D2@Ci@D2).tocsr()
    T=sp.load_npz(SS+'T.npz'); g['T']=T; g['P']=normalize(X@T)
    order=pd.unique(np.load(SS+'ord_u.npy')); inv=np.empty(NU,int); inv[order]=np.arange(NU); g['order']=order; g['inv']=inv
    W=10; Xo=X[order]; rows,cols=[],[]
    for d in range(1,W+1):
        r=np.arange(NU-d); rows+=[r,r+d]; cols+=[r+d,r]
    B=sp.csr_matrix((np.ones(sum(len(x) for x in rows)),(np.concatenate(rows),np.concatenate(cols))),shape=(NU,NU))
    Cn=(B@Xo).tocsr()[inv].tocoo(); lift=Cn.data/np.maximum(deg[Cn.col]/NU*2*W,1e-9); m=(Cn.data>=3)&(lift>=3)
    g['SD']=sp.csr_matrix((np.log(lift[m]),(Cn.row[m],Cn.col[m])),shape=(NU,NI))
    meta=pd.read_json(BASE+'data/item_meta.jsonl', lines=True).sort_values('item_id').reset_index(drop=True)
    store=meta['store'].fillna('').astype(str).str.lower().str.strip()
    leaf=meta['categories'].apply(lambda c: ' > '.join(c[-2:]) if isinstance(c,list) and len(c) else '')
    del meta
    def onehot(s):
        codes,uniq=pd.factorize(s); m=(s!='').values
        return sp.csr_matrix((np.ones(m.sum(),dtype=np.float32),(np.flatnonzero(m),codes[m])),shape=(NI,len(uniq)))
    Bs=onehot(store); Bc=onehot(leaf)
    g['Bs']=Bs; g['Bc']=Bc
    g['Ws']=sp.diags(1/np.sqrt(np.maximum(np.asarray(Bs.sum(0)).ravel(),1))); g['Wc']=sp.diags(1/np.sqrt(np.maximum(np.asarray(Bc.sum(0)).ravel(),1)))
    f=CA+(f'mf_{mode}.npz' if seed==42 else f'mf_{mode}{seed}.npz')
    if os.path.exists(f):
        d=np.load(f); g['Us']=[d[f'U{k}'] for k in range(3)]; g['Is']=[d[f'I{k}'] for k in range(3)]
    else:
        torch.set_num_threads(12); us=torch.tensor(tr.user_id.values); its=torch.tensor(tr.item_id.values); Us=[];Is=[]
        OFF=int(os.environ.get('SEED_OFF','0'))
        for seed in [42+OFF,1+OFF,2+OFF]:
            torch.manual_seed(seed)
            Ue=nn.Embedding(NU,64); Ie=nn.Embedding(NI,64); nn.init.normal_(Ue.weight,std=0.1); nn.init.normal_(Ie.weight,std=0.1)
            op=torch.optim.Adam(list(Ue.parameters())+list(Ie.parameters()),lr=0.005)
            for ep in range(40):
                perm=torch.randperm(len(us))
                for st in range(0,len(us),4096):
                    idx=perm[st:st+4096]; u,i=us[idx],its[idx]; j=torch.randint(0,NI,(len(idx),))
                    qu,pi,pj=Ue(u),Ie(i),Ie(j)
                    loss=-F.logsigmoid((qu*pi).sum(1)-(qu*pj).sum(1)).mean()+0.03*(qu.pow(2).sum()+pi.pow(2).sum()+pj.pow(2).sum())/len(idx)
                    op.zero_grad(); loss.backward(); op.step()
            Us.append(Ue.weight.detach().numpy()); Is.append(Ie.weight.detach().numpy())
        np.savez(f,**{f'U{k}':Us[k] for k in range(3)},**{f'I{k}':Is[k] for k in range(3)}); g['Us']=Us; g['Is']=Is
    return g
def comps(g, st, e):
    X=g['X']; Xb=X[st:e]
    c={}
    c['cf']=z((Xb@g['Siuf']).toarray())
    c['mf']=z(np.mean([z(g['Us'][k][st:e]@g['Is'][k].T) for k in range(3)],axis=0))
    c['mt']=z((g['P'][st:e]@g['T'].T).toarray())
    Bs,Bc=g['Bs'],g['Bc']
    c['bc']=0.5*(z((((Xb@Bs)@g['Ws'])@Bs.T).toarray())+z((((Xb@Bc)@g['Wc'])@Bc.T).toarray()))
    c['sd']=g['SD'][st:e].toarray()
    return c
def base_score(c): return 0.4*c['cf']+0.3*c['mf']+0.15*c['mt']+0.1*c['bc']+10*c['sd']
def topk(s, Xb, k=20):
    r,cc=Xb.nonzero(); s[r,cc]=-np.inf
    top=np.argpartition(-s,k,axis=1)[:,:k]
    return [tk[np.argsort(-s[i,tk])].tolist() for i,tk in enumerate(top)]
