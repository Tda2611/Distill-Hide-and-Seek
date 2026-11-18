"""Post-run audit of real_x_pilot results: where does `distill` help, hurt, or rely on selecting more?

Usage: python audit_real_x.py path/to/real_x_v2/metrics.jsonl [method=distill]
Reads only the raw per-seed metrics, so every number in the audit section of the report can be re-derived.
Caveat: the 10 seeds of a cell share one pool of rows, so the t-tests / bootstrap CIs below are optimistic.
"""
import collections
import json
import math
import random
import statistics as st
import sys

path = sys.argv[1]
method = sys.argv[2] if len(sys.argv) > 2 else 'distill'
R = [json.loads(l) for l in open(path) if l.strip()]
by = collections.defaultdict(dict)
for r in R:
    by[(r['key'], r['syn'], r['method'])][r['seed']] = r
cells = sorted({(k, s) for k, s, _ in by})


def pair(c, m, f='f1'):
    a, b = by[c + ('fixed',)], by[c + (m,)]
    return [b[s][f] - a[s][f] for s in sorted(a)]


def tstat(d):
    sd = st.stdev(d)
    return st.mean(d) / (sd / math.sqrt(len(d))) if sd > 0 else 0.0


def spearman(x, y):
    rk = lambda v: [sorted(v).index(a) for a in v]
    a, b = rk(x), rk(y)
    ma, mb = st.mean(a), st.mean(b)
    return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / math.sqrt(
        sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))


print(f'== 1. {method} - fixed per cell (paired t, df=9: |t|>2.26 ~ p<.05; Bonferroni over {len(cells)} cells: |t|>3.69)')
rows = []
for c in cells:
    d = pair(c, method)
    rows.append((c, st.mean(d), tstat(d), sum(x > 0 for x in d)))
    print(f'{c[0]:20s}{c[1]} d={rows[-1][1]:+6.2f} t={rows[-1][2]:+5.1f} wins={rows[-1][3]}')
print('sig positive:', sum(m > 0 and t > 2.26 for _, m, t, _ in rows), ' sig negative:', sum(m < 0 and t < -2.26 for _, m, t, _ in rows),
      ' | Bonferroni positive:', sum(t > 3.69 for *_, t, _ in [(0, 0, r[2], 0) for r in rows]),
      ' negative:', sum(r[2] < -3.69 for r in rows))

print('\n== 2. selected fraction and TPR/FDR change (does the gain come from selecting more?)')
dF, dS = [], []
for c in cells:
    f, g = by[c + ('fixed',)], by[c + (method,)]
    sf, sg = st.mean(f[s]['selected'] for s in f), st.mean(g[s]['selected'] for s in g)
    dF.append(st.mean(pair(c, method)))
    dS.append(sg - sf)
    print(f'{c[0]:20s}{c[1]} sel fixed={sf:.3f} {method}={sg:.3f} dTPR={st.mean(g[s]["tpr"] - f[s]["tpr"] for s in f):+.1f} '
          f'dFDR={st.mean(g[s]["fdr"] - f[s]["fdr"] for s in f):+.1f}')
print('Spearman(dSel, dF1) over cells:', round(spearman(dS, dF), 2))

print('\n== 3. switch accuracy of X11 (superconduct__high)')
for s in ('Syn5', 'Syn6'):
    for m in ('fixed', method, 'indep'):
        if ('superconduct__high', s, m) in by:
            b = by[('superconduct__high', s, m)]
            print(s, m, 'switch', round(st.mean(b[k]['switch_acc'] for k in b), 3), 'f1', round(st.mean(b[k]['f1'] for k in b), 1))

print('\n== 4. cells with at least one seed >5 F1 worse than fixed')
print(sum(any(x < -5 for x in pair(c, method)) for c in cells), 'of', len(cells))

print('\n== 5. bootstrap 95% CI (resampling the 10 seeds) for the four severe sets')
random.seed(0)
for c in cells:
    if c[0] in ('superconduct__high', 'house_sales__high', 'elevators__high', 'Ailerons__high'):
        d = pair(c, method)
        bs = sorted(st.mean(random.choices(d, k=len(d))) for _ in range(4000))
        print(c, f'mean={st.mean(d):+.1f} CI=[{bs[100]:+.1f},{bs[3900]:+.1f}]')

print('\n== 6. pooled mean dF1')
means = {c: st.mean(pair(c, method)) for c in cells}
f1fixed = {c: st.mean(r['f1'] for r in by[c + ('fixed',)].values()) for c in cells}
print('all cells', round(st.mean(means.values()), 2))
print('without superconduct__high', round(st.mean(v for c, v in means.items() if c[0] != 'superconduct__high'), 2))
ok = [v for c, v in means.items() if f1fixed[c] >= 88]
print(f'cells where fixed already >= 88 F1 (n={len(ok)}):', round(st.mean(ok), 2))
