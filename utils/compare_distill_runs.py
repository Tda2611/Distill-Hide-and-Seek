"""Paired comparison of two real_x_pilot runs: distill (new) vs distill (old) vs fixed.

    python compare_distill_runs.py --old real_x_v2 --new real_x_ep1000

Rows are matched by (dataset key, Syn, seed).  `fixed` is read from --old.  The two
development keys used to pick the configuration are flagged DEV; everything else is a
held-out check.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DEV = {'superconduct__high', 'house_sales__high'}


def load(d):
    out = defaultdict(dict)
    for line in open(Path(d) / 'metrics.jsonl', encoding='utf-8'):
        r = json.loads(line)
        out[(r['key'], r['syn'], r['method'])][r['seed']] = r['f1']
    return out


p = argparse.ArgumentParser()
p.add_argument('--old', required=True)
p.add_argument('--new', required=True)
a = p.parse_args()
old, new = load(a.old), load(a.new)
print(f"{'key':20s} {'syn':5s} {'set':4s} | {'fixed':>6s} {'old':>6s} {'new':>6s} | new-old (wins)   new-fixed (wins)")
tot = defaultdict(list)
for (key, syn, m), nv in sorted(new.items()):
    if m != 'distill' or (key, syn, 'distill') not in old:
        continue
    ov, fx = old[(key, syn, 'distill')], old.get((key, syn, 'fixed'), {})
    seeds = sorted(set(nv) & set(ov) & set(fx))
    if not seeds:
        continue
    d_old = np.array([nv[s] - ov[s] for s in seeds]); d_fx = np.array([nv[s] - fx[s] for s in seeds])
    tag = 'DEV' if key in DEV else 'held'
    print(f"{key:20s} {syn:5s} {tag:4s} | {np.mean([fx[s] for s in seeds]):6.1f} {np.mean([ov[s] for s in seeds]):6.1f} "
          f"{np.mean([nv[s] for s in seeds]):6.1f} | {d_old.mean():+6.2f} ({int((d_old>0).sum())}/{len(seeds)})   "
          f"{d_fx.mean():+6.2f} ({int((d_fx>0).sum())}/{len(seeds)})")
    tot[tag].append((d_old.mean(), d_fx.mean()))
print()
for tag, v in tot.items():
    v = np.array(v)
    print(f"{tag}: {len(v)} cells | mean(new-old) = {v[:,0].mean():+.2f} | mean(new-fixed) = {v[:,1].mean():+.2f} "
          f"| cells with new>old: {int((v[:,0]>0).sum())}/{len(v)}")
