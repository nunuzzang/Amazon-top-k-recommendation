import os, sys; BASE=os.path.dirname(os.path.abspath(__file__)).replace(chr(92),'/')+'/'; sys.path.insert(0,BASE)
import sys, time; pass
from lib import *
import lightgbm as lgb
MODE=sys.argv[1]
SEED=int(MODE[3:]) if MODE.startswith('val') and len(MODE)>3 else 42
MODE_BASE='val' if MODE.startswith('val') else 'full'
G=SS+os.environ.get('GPUOUT','gpuout')+'/'
class VAE(nn.Module):
    def __init__(s):
        super().__init__(); s.e1=nn.Linear(NI,600); s.e2=nn.Linear(600,400); s.d1=nn.Linear(200,600); s.d2=nn.Linear(600,NI)
    def forward(s,x):
        h=s.e2(torch.tanh(s.e1(F.normalize(x,dim=1)))); return s.d2(torch.tanh(s.d1(h[:,:200])))
torch.set_num_threads(12)
g=setup(MODE_BASE,SEED); X=g['X']; deg=g['deg']; du=g['du']
L=np.load(G+f'lgcn_{MODE}.npz',allow_pickle=False); LU=L['U'].astype(np.float32); LI=L['I'].astype(np.float32)
vm=VAE(); vm.load_state_dict({k:v.float() for k,v in torch.load(G+f'vae_{MODE}.pt',weights_only=True).items()}); vm.eval()
order,inv=g['order'],g['inv']; Xo=X[order]
NB={}
for W in [1,3,10,30]:
    rows,cols=[],[]
    for d in range(1,W+1):
        r=np.arange(NU-d); rows+=[r,r+d]; cols+=[r+d,r]
    B=sp.csr_matrix((np.ones(sum(len(x) for x in rows),dtype=np.float32),(np.concatenate(rows),np.concatenate(cols))),shape=(NU,NU))
    NB[W]=(B@Xo).tocsr()[inv].tocsr()
Bs,Bc=g['Bs'],g['Bc']
lpop=np.log1p(deg).astype(np.float32); lact=np.log1p(du).astype(np.float32); defi=np.maximum(15-deg,0).astype(np.float32)
K=int(sys.argv[2]) if len(sys.argv)>2 else 150; Fs=[];Us_=[];Is_=[]
tr_=g['tr'].copy(); tr_['day']=tr_.timestamp/86400000.0
Q=np.zeros((NI,11),dtype=np.float32)
for i,gr in tr_.groupby('item_id')['day']: Q[i]=np.quantile(gr.values,np.linspace(0,1,11))
ust=tr_.groupby('user_id')['day'].agg(['min','median','max']).reindex(range(NU)).values.astype(np.float32)
irat=tr_.groupby('item_id')['rating'].mean().reindex(range(NI)).fillna(4).values.astype(np.float32)
urat=tr_.groupby('user_id')['rating'].mean().reindex(range(NU)).fillna(4).values.astype(np.float32)
meta_=pd.read_json(BASE+'data/item_meta.jsonl', lines=True).sort_values('item_id')
price=np.log1p(meta_['price'].astype(float).fillna(meta_['price'].astype(float).median()).values).astype(np.float32); del meta_
Xp=X.multiply(price[None,:]).tocsr(); uprice=(np.asarray(Xp.sum(1)).ravel()/np.maximum(du,1)).astype(np.float32)
t0=time.time()
for st in range(0,NU,2000):
    e=min(NU,st+2000); c=comps(g,st,e); Xb=X[st:e]; r,cc=Xb.nonzero()
    gc_=z(LU[st:e]@LI.T)
    with torch.no_grad(): va_=z(vm(torch.tensor(Xb.toarray())).numpy())
    base=0.3*c['cf']+0.15*c['mf']+0.15*c['mt']+0.1*c['bc']+0.15*gc_+0.15*va_+10*c['sd']
    base[r,cc]=-np.inf
    top=np.argpartition(-base,K,axis=1)[:,:K]
    nb={W:NB[W][st:e] for W in NB}
    bsc=(Xb@Bs)@Bs.T; bcc=(Xb@Bc)@Bc.T
    rr=np.repeat(np.arange(e-st),K); ii=top.ravel()
    rank=np.argsort(np.argsort(-base[np.arange(e-st)[:,None],top],axis=1),axis=1).ravel()
    feats=[c['cf'][rr,ii],c['mf'][rr,ii],c['mt'][rr,ii],c['bc'][rr,ii],gc_[rr,ii],va_[rr,ii],c['sd'][rr,ii],base[rr,ii],rank.astype(np.float32)]
    feats+=[np.asarray(nb[W][rr,ii]).ravel() for W in NB]
    feats+=[np.asarray(bsc[rr,ii]).ravel(),np.asarray(bcc[rr,ii]).ravel(),lpop[ii],lact[st+rr],defi[ii]]
    uu=st+rr; umin,umed,umax=ust[uu,0],ust[uu,1],ust[uu,2]; q=Q[ii]
    cov=((q<=umax[:,None]).sum(1)-(q<umin[:,None]).sum(1))/11.0
    feats+=[(q[:,5]-umed)/365,(q[:,0]-umax)/365,(umin-q[:,10])/365,cov.astype(np.float32),irat[ii],urat[uu],price[ii]-uprice[uu],price[ii]]
    for key_ in ['cf','mf','mt','bc']:
        sub_=c[key_][np.arange(e-st)[:,None],top]; feats.append(np.argsort(np.argsort(-sub_,axis=1),axis=1).ravel().astype(np.float32))
    for M_ in [gc_,va_]:
        sub_=M_[np.arange(e-st)[:,None],top]; feats.append(np.argsort(np.argsort(-sub_,axis=1),axis=1).ravel().astype(np.float32))
    Fs.append(np.stack(feats,1).astype(np.float32)); Us_.append(st+rr); Is_.append(ii)
F_=np.concatenate(Fs); Uid=np.concatenate(Us_); Iid=np.concatenate(Is_)
names=['cf','mf','mt','bc','lgcn','vae','seed','base','rank','nb1','nb3','nb10','nb30','brandcnt','catcnt','lpop','lact','deficit']
print('features', F_.shape, round(time.time()-t0), flush=True)
np.savez(CA+f'rr3_{MODE}.npz',F=F_,U=Uid,I=Iid)
