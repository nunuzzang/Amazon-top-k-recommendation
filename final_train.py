import os, sys; BASE=os.path.dirname(os.path.abspath(__file__)).replace(chr(92),'/')+'/'; sys.path.insert(0,BASE)
import sys, gc, time; pass
import numpy as np, pandas as pd, lightgbm as lgb
from lib import test, NU
CA=BASE+os.environ.get('CACHE','cache')+'/'
SS=BASE+''
modes=sys.argv[1].split(','); R=int(sys.argv[2]); seeds=[int(x) for x in sys.argv[3].split(',')]; out=sys.argv[4]; LIM=int(sys.argv[5]) if len(sys.argv)>5 else 0
EX=os.environ.get('EX','ease,ease2').split(','); SC={int(k):float(v) for k,v in (x.split(':') for x in os.environ.get('SCALE','').split(',') if x)}
class Seq(lgb.Sequence):
    def __init__(self, arr, ex): self.arr=arr; self.ex=ex; self.batch_size=500000
    def __getitem__(self, idx):
        if isinstance(idx,(int,np.integer)): return np.concatenate([np.asarray(self.arr[idx],dtype=np.float64)]+[np.asarray(e[idx],dtype=np.float64) for e in self.ex])
        return np.concatenate([np.asarray(self.arr[idx],dtype=np.float64)]+[np.asarray(e[idx],dtype=np.float64) for e in self.ex],1)
    def __len__(self): return len(self.arr)
seqs=[];ys=[]
for m in modes:
    a=np.load(CA+f'all_{m}.npy',mmap_mode='r'); y=np.load(CA+f'y_{m}.npy')
    if LIM: a=a[:LIM]; y=y[:LIM]
    ex=[np.load(CA+f'{e}_{m}.npy',mmap_mode='r') for e in EX]
    if LIM: ex=[e[:LIM] for e in ex]
    seqs.append(Seq(a,ex)); ys.append(y)
Y=np.concatenate(ys).astype(np.float32); print('rows',len(Y),'pos',int(Y.sum()),flush=True)
P=dict(objective='binary',learning_rate=0.05,num_leaves=31,min_data_in_leaf=500,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=10,verbose=-1,num_threads=12)
t0=time.time(); ds=lgb.Dataset(seqs,label=Y,params={'max_bin':255}); ds.construct(); print('constructed',round(time.time()-t0),flush=True)
ms=[]
for s in seeds:
    P['seed']=s; ms.append(lgb.train(P,ds,num_boost_round=R)); print('model',s,round(time.time()-t0),flush=True)
del ds; gc.collect()
for k,m in enumerate(ms): m.save_model(SS+out.replace('.csv',f'_m{k}.txt'))
G=np.load(CA+'all_full.npy',mmap_mode='r'); EF=[np.load(CA+f'{e}_full.npy',mmap_mode='r') for e in EX]; UI=np.load(CA+'ui_full.npy')
sc=np.zeros(len(UI),dtype=np.float64)
for st in range(0,len(UI),1000000):
    g=np.array(G[st:st+1000000],dtype=np.float32)
    c_full=np.expm1(g[:,15]).copy()
    pass
    g[:,15]=np.log1p(np.expm1(g[:,15])*0.8); g[:,16]=np.log1p(np.expm1(g[:,16])*0.8); g[:,17]=np.maximum(15-0.8*c_full,0)
    g=np.concatenate([g]+[np.array(e[st:st+1000000],dtype=np.float32) for e in EF],1); g[:,53]*=0.77; g[:,57]*=0.82
    for k_,v_ in SC.items(): g[:,k_]*=v_
    sc[st:st+1000000]=np.mean([m.predict(g) for m in ms],axis=0)
df=pd.DataFrame({'u':UI[:,0],'i':UI[:,1],'s':sc}).sort_values(['u','s'],ascending=[True,False]).groupby('u').head(20)
recs=df.groupby('u')['i'].apply(list).to_dict()
sub=pd.DataFrame({'user_id':test.user_id,'item_id':[' '.join(map(str,recs[u])) for u in test.user_id]})
assert sub.item_id.str.split().str.len().eq(20).all() and len(sub)==36043
sub.to_csv(SS+out,index=False); np.save(SS+out.replace('.csv','_scores.npy'),sc.astype(np.float32))
print('saved',out,flush=True)
