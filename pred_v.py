import os, sys
import numpy as np, pandas as pd, lightgbm as lgb
BASE = os.path.dirname(os.path.abspath(__file__)).replace(chr(92), '/') + '/'
CA = BASE + os.environ.get('CACHE', 'cache') + '/'
SS = BASE
NT = os.cpu_count()
tag = sys.argv[1]; modes = sys.argv[2].split(','); EX = sys.argv[3].split(',')
SC = {int(k): float(v) for k, v in (x.split(':') for x in sys.argv[4].split(',') if x)}
kinds = sys.argv[5].split(',')
ms = [lgb.Booster(model_file=SS + f'{tag}_m{k}.txt') for k in (0, 1)]

def block(m, a, b):
    g = np.array(np.load(CA + f'all_{m}.npy', mmap_mode='r')[a:b], dtype=np.float32)
    if m == 'full':
        c = np.expm1(g[:, 15]).copy()
        g[:, 15] = np.log1p(np.expm1(g[:, 15]) * 0.8); g[:, 16] = np.log1p(np.expm1(g[:, 16]) * 0.8); g[:, 17] = np.maximum(15 - 0.8 * c, 0)
    g = np.concatenate([g] + [np.array(np.load(CA + f'{e}_{m}.npy', mmap_mode='r')[a:b], dtype=np.float32) for e in EX], 1)
    if m == 'full':
        g[:, 53] *= 0.77; g[:, 57] *= 0.82
        for k_, v_ in SC.items(): g[:, k_] *= v_
    return g

def stats(m):
    n = np.load(CA + f'all_{m}.npy', mmap_mode='r').shape[0]
    parts = []
    for st in range(0, n, 1000000):
        parts.append(block(m, st, min(st + 1000000, n))[::7])
    g = np.concatenate(parts)
    return np.nanmean(g, 0), np.nanstd(g, 0)

mf, sf = stats('full')
mt = []; stt = []
for m in modes:
    a, b = stats(m); mt.append(a); stt.append(b)
mt = np.mean(mt, 0); stt = np.mean(stt, 0)
D = len(mf); i2v_cols = list(range(D - 6, D))
UI = np.load(CA + 'ui_full.npy')
for kind in kinds:
    if kind == 'z': cols = i2v_cols
    elif kind == 'zco': cols = i2v_cols + [47, 48, 49, 50]
    elif kind == 'zall':
        d = np.abs(mf - mt) / (stt + 1e-9); r = np.abs(np.log((sf + 1e-9) / (stt + 1e-9)))
        cols = [j for j in range(D) if (d[j] > 0.2 or r[j] > 0.15) and stt[j] > 0]
    print(kind, cols, flush=True)
    sc = np.zeros(len(UI))
    for st in range(0, len(UI), 1000000):
        g = block('full', st, st + 1000000)
        for j in cols: g[:, j] = (g[:, j] - mf[j]) / (sf[j] + 1e-9) * stt[j] + mt[j]
        sc[st:st + 1000000] = np.mean([m.predict(g, num_threads=NT) for m in ms], axis=0)
    np.save(SS + f'{tag}_{kind}_scores.npy', sc.astype(np.float32)); print('saved', tag, kind, flush=True)
