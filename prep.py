import os, json
import numpy as np
BASE = os.path.dirname(os.path.abspath(__file__))
for d in ['cache', 'gpuout']:
    os.makedirs(os.path.join(BASE, d), exist_ok=True)
for f in ['train.csv', 'test.csv', 'item_meta.jsonl', 'train_reviews.jsonl']:
    assert os.path.exists(os.path.join(BASE, 'data', f)), f'data 폴더에 {f} 가 없습니다'
us, its = [], []
with open(os.path.join(BASE, 'data', 'train_reviews.jsonl'), encoding='utf-8') as fp:
    for line in fp:
        r = json.loads(line)
        us.append(r['user_id']); its.append(r['item_id'])
np.save(os.path.join(BASE, 'ord_u.npy'), np.array(us))
np.save(os.path.join(BASE, 'ord_i.npy'), np.array(its))
for f in ['T.npz', 'emb/img_emb.npy', 'emb/txt_emb.npy']:
    assert os.path.exists(os.path.join(BASE, f)), f'{f} 가 없습니다'
print('prep ok', len(us))
