import os, io
import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from transformers import CLIPModel, CLIPProcessor

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data') + '/'
os.makedirs(os.path.join(BASE, 'emb'), exist_ok=True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(DATA, device)

meta = pd.read_json(DATA + 'item_meta.jsonl', lines=True).sort_values('item_id').reset_index(drop=True)

def main_url(imgs):
    if not isinstance(imgs, list) or len(imgs) == 0:
        return None
    for im in imgs:
        if im.get('variant') == 'MAIN':
            return im.get('large') or im.get('hi_res') or im.get('thumb')
    return imgs[0].get('large') or imgs[0].get('thumb')

def fetch(url):
    if url is None:
        return None
    for _ in range(3):
        try:
            r = requests.get(url, timeout=10)
            if r.status_code == 200:
                return Image.open(io.BytesIO(r.content)).convert('RGB').resize((224, 224))
        except Exception:
            pass
    return None

urls = [main_url(x) for x in meta['images']]
with ThreadPoolExecutor(32) as ex:
    imgs = list(ex.map(fetch, urls))
print('images:', len(imgs), 'failed:', sum(x is None for x in imgs))

model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(device).eval()
proc = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')

def as_tensor(out):
    return out if torch.is_tensor(out) else out.pooler_output

img_emb = np.zeros((len(meta), 512), dtype=np.float32)
ok = [k for k, x in enumerate(imgs) if x is not None]
with torch.no_grad():
    for s in range(0, len(ok), 256):
        b = ok[s:s + 256]
        inp = proc(images=[imgs[k] for k in b], return_tensors='pt').to(device)
        e = as_tensor(model.get_image_features(**inp))
        img_emb[b] = (e / e.norm(dim=1, keepdim=True)).cpu().numpy()

titles = [str(x or '') for x in meta['title']]
txt_emb = np.zeros((len(meta), 512), dtype=np.float32)
with torch.no_grad():
    for s in range(0, len(titles), 512):
        inp = proc(text=titles[s:s + 512], return_tensors='pt', padding=True, truncation=True, max_length=77).to(device)
        e = as_tensor(model.get_text_features(**inp))
        txt_emb[s:s + 512] = (e / e.norm(dim=1, keepdim=True)).cpu().numpy()

np.save(os.path.join(BASE, 'emb', 'img_emb.npy'), img_emb.astype(np.float16))
np.save(os.path.join(BASE, 'emb', 'txt_emb.npy'), txt_emb.astype(np.float16))
print('saved', img_emb.shape, txt_emb.shape)
