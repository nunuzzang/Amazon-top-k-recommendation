import os, glob, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data') + os.sep
OUT = os.path.join(BASE, os.environ.get('GPUOUT', 'gpuout')) + os.sep
OFF = int(os.environ.get('SEED_OFF', '0'))
os.makedirs(OUT, exist_ok=True)
print('gpu output folder:', OUT, ' seed offset:', OFF, flush=True)
os.makedirs(OUT, exist_ok=True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(DATA, device)
if device == 'cpu':
    print('GPU를 찾지 못했습니다. PyTorch CUDA 설치를 확인하세요.')

LGCN_EPOCHS, VAE_EPOCHS = 45, 200

train = pd.read_csv(DATA + 'train.csv')
NU = train['user_id'].max() + 1
NI = train['item_id'].max() + 1

def split_last(df, ratio=0.2):
    rank = df.groupby('user_id').cumcount(ascending=False)
    n = df.groupby('user_id')['item_id'].transform('size')
    k = (n * ratio).round().clip(lower=1)
    return df[rank >= k], df[rank < k]

def train_lgcn(tr, dim=128, layers=4, reg=3e-3, epochs=LGCN_EPOCHS):
    X = sp.csr_matrix((np.ones(len(tr), dtype=np.float32), (tr['user_id'], tr['item_id'])), shape=(NU, NI))
    A = sp.bmat([[None, X], [X.T, None]]).tocoo()
    dg = np.asarray(A.sum(axis=1)).ravel()
    dd = 1 / np.sqrt(np.maximum(dg, 1))
    vals = dd[A.row] * A.data * dd[A.col]
    graph = torch.sparse_coo_tensor(torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long),
                                    torch.tensor(vals, dtype=torch.float32), A.shape).coalesce().to(device)
    torch.manual_seed(42 + OFF)
    emb = nn.Embedding(NU + NI, dim).to(device)
    nn.init.normal_(emb.weight, std=0.1)
    opt = torch.optim.Adam(emb.parameters(), lr=0.005)

    def propagate():
        e = emb.weight
        out = [e]
        for _ in range(layers):
            e = torch.sparse.mm(graph, e)
            out.append(e)
        e = torch.stack(out).mean(0)
        return e[:NU], e[NU:]

    users = torch.tensor(tr['user_id'].values, device=device)
    items = torch.tensor(tr['item_id'].values, device=device)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(users), device=device)
        for start in range(0, len(users), 4096):
            idx = perm[start:start + 4096]
            u, i = users[idx], items[idx]
            j = torch.randint(0, NI, (len(idx),), device=device)
            U, I = propagate()
            x = (U[u] * I[i]).sum(1) - (U[u] * I[j]).sum(1)
            e0 = emb.weight
            loss = -F.logsigmoid(x).mean() + reg * (e0[u].pow(2).sum() + e0[NU + i].pow(2).sum() + e0[NU + j].pow(2).sum()) / len(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % 5 == 0:
            print('  lgcn epoch', ep, '/', epochs, round(loss.item(), 4), flush=True)
    with torch.no_grad():
        U, I = propagate()
    return U.cpu().numpy().astype(np.float16), I.cpu().numpy().astype(np.float16)

class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = nn.Linear(NI, 600)
        self.e2 = nn.Linear(600, 400)
        self.d1 = nn.Linear(200, 600)
        self.d2 = nn.Linear(600, NI)
        self.drop = nn.Dropout(0.5)

    def forward(self, x):
        h = self.drop(F.normalize(x, dim=1))
        h = self.e2(torch.tanh(self.e1(h)))
        mu, lv = h[:, :200], h[:, 200:]
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training else mu
        return self.d2(torch.tanh(self.d1(z))), mu, lv

def train_vae(tr, epochs=VAE_EPOCHS):
    X = sp.csr_matrix((np.ones(len(tr), dtype=np.float32), (tr['user_id'], tr['item_id'])), shape=(NU, NI))
    torch.manual_seed(0 + OFF)
    np.random.seed(OFF)
    m = VAE().to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    total = epochs * ((NU + 499) // 500)
    step = 0
    for ep in range(1, epochs + 1):
        perm = np.random.permutation(NU)
        for start in range(0, NU, 500):
            xb = torch.tensor(X[perm[start:start + 500]].toarray(), device=device)
            lo, mu, lv = m(xb)
            nll = -(F.log_softmax(lo, 1) * xb).sum(1).mean()
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            beta = min(0.2, 0.2 * step / (0.8 * total))
            step += 1
            loss = nll + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % 20 == 0:
            print('  vae epoch', ep, '/', epochs, round(loss.item(), 2), flush=True)
    return {k: v.half().cpu() for k, v in m.state_dict().items()}

import sys
modes = sys.argv[1].split(',') if len(sys.argv) > 1 else ['val', 'val7', 'val123', 'full']
for name in modes:
    if name == 'full':
        tr = train
    else:
        seed = int(name[3:]) if len(name) > 3 else 42
        tr, _ = split_last(train.sample(frac=1, random_state=seed))
    if os.path.exists(OUT + f'vae_{name}.pt'):
        print(name, 'already done'); continue
    t0 = time.time()
    U, I = train_lgcn(tr)
    np.savez(OUT + f'lgcn_{name}.npz', U=U, I=I)
    print(name, 'lgcn saved', round(time.time() - t0), flush=True)
    t0 = time.time()
    torch.save(train_vae(tr), OUT + f'vae_{name}.pt')
    print(name, 'vae saved', round(time.time() - t0), flush=True)
print('done')
