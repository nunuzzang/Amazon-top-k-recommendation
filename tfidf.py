import os
import pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
BASE = os.path.dirname(os.path.abspath(__file__))
meta = pd.read_json(os.path.join(BASE, 'data', 'item_meta.jsonl'), lines=True).sort_values('item_id').reset_index(drop=True)
texts = [' '.join([str(r['title'] or ''), str(r['main_category'] or ''), ' '.join(r['categories'] or []), str(r['store'] or '')]) for _, r in meta.iterrows()]
T = TfidfVectorizer(min_df=2, sublinear_tf=True, stop_words='english').fit_transform(texts)
sp.save_npz(os.path.join(BASE, 'T.npz'), T.tocsr())
print('saved T.npz', T.shape)
