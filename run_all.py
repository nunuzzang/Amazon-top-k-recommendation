import os, sys, subprocess, time
BASE = os.path.dirname(os.path.abspath(__file__))
modes = sys.argv[1].split(',') if len(sys.argv) > 1 else ['val', 'val7', 'val123', 'full']
K = sys.argv[2] if len(sys.argv) > 2 else '150'
CACHE = os.environ.get('CACHE', 'cache')
os.makedirs(os.path.join(BASE, CACHE), exist_ok=True)
print('cache folder:', CACHE, ' K:', K, flush=True)
def run(*args):
    t0 = time.time()
    print('>>', ' '.join(args), flush=True)
    subprocess.run([sys.executable, os.path.join(BASE, args[0])] + list(args[1:]), check=True)
    print('   ok', round(time.time() - t0), 's', flush=True)
for m in modes:
    if os.path.exists(os.path.join(BASE, CACHE, f'ease2_{m}.npy')):
        print(m, 'already done'); continue
    run('rr3.py', m, K)
    for s in ['rr4_add.py', 'rr5_add.py', 'rr6_add.py']:
        run(s, m)
    run('combine.py', m)
    run('ease_feat.py', m, '500')
    run('ease_feat2.py', m)
print('all features done')
