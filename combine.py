import os, sys; BASE=os.path.dirname(os.path.abspath(__file__)).replace(chr(92),'/')+'/'; sys.path.insert(0,BASE)
import sys, gc; pass
import numpy as np
from lib import t, split_last
CA=BASE+os.environ.get('CACHE','cache')+'/'
for mode in sys.argv[1:]:
    d=np.load(CA+f'rr3_{mode}.npz'); U=d['U']; I=d['I']
    out=np.lib.format.open_memmap(CA+f'all_{mode}.npy',mode='w+',dtype=np.float32,shape=(len(U),53))
    out[:,:32]=d['F']; del d; gc.collect()
    out[:,32:38]=np.load(CA+f'rr4add_{mode}.npy'); out[:,38:47]=np.load(CA+f'rr5add_{mode}.npy'); out[:,47:53]=np.load(CA+f'rr6add_{mode}.npy')
    out.flush(); del out
    np.save(CA+f'ui_{mode}.npy', np.stack([U,I],1))
    if mode!='full':
        seed=int(mode[3:]) if len(mode)>3 else 42
        tr,va=split_last(t.sample(frac=1,random_state=seed)); key=set(zip(va.user_id.values,va.item_id.values))
        Y=np.fromiter(((u,i) in key for u,i in zip(U,I)),dtype=np.int8,count=len(U)); np.save(CA+f'y_{mode}.npy',Y)
    print('combined',mode,flush=True)
