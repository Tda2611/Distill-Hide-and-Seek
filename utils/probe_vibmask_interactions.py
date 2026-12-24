"""Inspect univariate versus conditional binned MI on training-only synthetic data.

This diagnostic does not train a model, establish causality, or prove why any
method fails. Discretization follows the pinned VIBMask reference code.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths  # noqa: E402,F401
import numpy as np
from sklearn.metrics import mutual_info_score
from Data_Generation import generate_data


def conditional_mi(x, y, z):
    result = 0.
    for level in np.unique(z):
        subset = z == level
        result += subset.mean() * mutual_info_score(x[subset], y[subset])
    return float(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vibmask-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', choices=['Syn1', 'Syn4', 'Syn5'],
                   default=['Syn1', 'Syn4', 'Syn5'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--n', type=int, default=10000)
    p.add_argument('--permutations', type=int, default=20)
    args = p.parse_args()
    if args.n < 100 or args.permutations < 1:
        p.error('n must be at least 100; permutations must be positive')
    vib = args.vibmask_dir.resolve()
    sys.path.insert(0, str(vib))
    from vibmask.loss import _discretise

    args.output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update(output=str(args.output), vibmask_dir=str(vib),
                  split='training only', data_seed_base=95000,
                  units='nats', conditioning='5-bin discretized X2',
                  null='independent label permutation; diagnostic only')
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    rows = []
    for dataset in args.datasets:
        for seed in args.seeds:
            x, onehot, _ = generate_data(n=args.n, data_type=dataset, seed=95000 + 2 * seed)
            y = onehot.argmax(axis=1)
            # In Syn4/5 the first branch is governed by X1*X2.
            branch = x[:, 10] < 0 if dataset in ('Syn4', 'Syn5') else np.ones(len(x), dtype=bool)
            x, y = x[branch], y[branch]
            b0, b1 = _discretise(x[:, 0]), _discretise(x[:, 1])
            observed_0 = float(mutual_info_score(b0, y))
            observed_1 = float(mutual_info_score(b1, y))
            conditional_0 = conditional_mi(b0, y, b1)
            rng = np.random.RandomState(25000 + seed)
            null_uni, null_cond = [], []
            for _ in range(args.permutations):
                shuffled = rng.permutation(y)
                null_uni.append(float(mutual_info_score(b0, shuffled)))
                null_cond.append(conditional_mi(b0, shuffled, b1))
            row = dict(dataset=dataset, seed=seed, branch_n=len(y),
                mi_x1_y_nats=observed_0, mi_x2_y_nats=observed_1,
                cmi_x1_y_given_x2_bins_nats=conditional_0,
                null_mi_x1_y_mean_nats=float(np.mean(null_uni)),
                null_cmi_x1_y_given_x2_bins_mean_nats=float(np.mean(null_cond)))
            rows.append(row)
            print(json.dumps(row), flush=True)
    (args.output / 'metrics.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
