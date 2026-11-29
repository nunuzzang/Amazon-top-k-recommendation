import os, sys; BASE=os.path.dirname(os.path.abspath(__file__)).replace(chr(92),'/')+'/'; sys.path.insert(0,BASE)
import sys, gc, time; pass
import numpy as np, pandas as pd, lightgbm as lgb
from lib import t, split_last, NU
CA=BASE+os.environ.get('CACHE','cache')+'/'
fold=np.random.default_rng(1).integers(0,2,NU)
modes=sys.argv[1].split(','); cfgs=sys.argv[2].split(';'); R=int(sys.argv[3])
extra=sys.argv[4].split(',') if len(sys.argv)>4 and sys.argv[4] else []
def load(m, keep):
    ui=np.load(CA+f'ui_{m}.npy'); msk=keep(ui[:,0])
    F=np.asarray(np.load(CA+f'all_{m}.npy',mmap_mode='r')[msk],dtype=np.float32)
    if extra: F=np.concatenate([F]+[np.load(CA+f'{e}_{m}.npy',mmap_mode='r')[msk].reshape(int(msk.sum()),-1).astype(np.float32) for e in extra],1)
    return F, np.load(CA+f'y_{m}.npy')[msk], ui[msk]
Fe,Ye,UIe=load('val',lambda u: fold[u]==0)
_,va=split_last(t.sample(frac=1,random_state=42)); va=va[fold[va.user_id.values]==0]
gt=va.groupby('user_id')['item_id'].apply(set).to_dict(); den=sum(min(len(s),20) for s in gt.values())
def ev(sc):
    df=pd.DataFrame({'u':UIe[:,0],'i':UIe[:,1],'s':sc}).sort_values(['u','s'],ascending=[True,False]).groupby('u').head(20)
    h=sum(len(set(g)&gt.get(u,set())) for u,g in df.groupby('u')['i'])
    return h/den
Fs=[];Ys=[]
for m in modes:
    F,Y,_=load(m,lambda u: fold[u]!=0); Fs.append(F); Ys.append(Y)
X=np.concatenate(Fs); Y=np.concatenate(Ys); del Fs; gc.collect()
print('train',X.shape,'eval',Fe.shape,flush=True)
ds=lgb.Dataset(X,Y,params={'max_bin':255},free_raw_data=True); ds.construct(); del X; gc.collect()
for c in cfgs:
    P=dict(objective='binary',learning_rate=0.05,num_leaves=31,min_data_in_leaf=500,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=10,verbose=-1,num_threads=12,seed=0)
    for kv in c.split(','):
        if kv: k,v=kv.split('='); P[k]=type(P[k])(v) if k in P else float(v)
    t0=time.time(); b=lgb.train(P,ds,num_boost_round=R)
    out=[(r,round(ev(b.predict(Fe,num_iteration=r)),5)) for r in range(R//3,R+1,R//3)]
    print(c or 'base',out,round(time.time()-t0),flush=True)
