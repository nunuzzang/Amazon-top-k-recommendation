import os, sys
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[1]
M = None
for k, pair in enumerate(sys.argv[2:]):
    ui_path, sc_path = pair.split(':')
    ui = np.load(os.path.join(BASE, ui_path)); s = np.load(os.path.join(BASE, sc_path)).astype(np.float64)
    p = np.clip(s, 1e-7, 1 - 1e-7)
    d = pd.DataFrame({'u': ui[:, 0].astype(np.int64), 'i': ui[:, 1].astype(np.int64), f's{k}': np.log(p / (1 - p))})
    M = d if M is None else M.merge(d, on=['u', 'i'], how='outer')
cols = [c for c in M.columns if c.startswith('s')]
for c in cols:
    M[c] = M[c].fillna(M.groupby('u')[c].transform('min') - 1)
M['s'] = M[cols].mean(axis=1)
test = pd.read_csv(os.path.join(BASE, 'data', 'test.csv'))
top = M.sort_values(['u', 's'], ascending=[True, False]).groupby('u').head(20)
recs = top.groupby('u')['i'].apply(list).to_dict()
sub = pd.DataFrame({'user_id': test.user_id, 'item_id': [' '.join(map(str, recs[u])) for u in test.user_id]})
assert sub.item_id.str.split().str.len().eq(20).all() and len(sub) == 36043
sub.to_csv(os.path.join(BASE, out), index=False)
print('saved', out, 'models:', len(cols))
