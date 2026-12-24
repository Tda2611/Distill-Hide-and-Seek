"""Real-label superconductivity regression: paired Fixed / teacher distillation."""
import argparse
import json
import sys
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hide_and_seek.model import hide_and_seek


def read_data(path):
    path = Path(path)
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if Path(n).name == 'train.csv']
            if len(names) != 1:
                raise ValueError('Expected exactly one train.csv in the archive')
            with z.open(names[0]) as f:
                return pd.read_csv(f)
    return pd.read_csv(path)


def pick_columns(train, n):
    numeric = train.select_dtypes(include=[np.number]).drop(columns=['critical_temp'])
    numeric = numeric.loc[:, numeric.nunique() > 20]
    corr = numeric.corr(method='spearman').abs().fillna(0)
    if len(corr) < n:
        raise ValueError('Not enough numeric features')
    # Greedy group with high mean absolute rank correlation; avoid nearly identical columns.
    a = corr.to_numpy().copy()
    np.fill_diagonal(a, 0)
    i, j = np.unravel_index(np.argmax(np.where(a < .98, a, 0)), a.shape)
    chosen = [i, j]
    while len(chosen) < n:
        candidates = [i for i in range(len(corr)) if i not in chosen and all(a[i, j] < .98 for j in chosen)]
        if not candidates:
            raise ValueError('Cannot select enough non-duplicate features')
        chosen.append(max(candidates, key=lambda i: float(np.mean(a[i, chosen]))))
    return corr.index[chosen].tolist()


def pair_jaccard(masks):
    values = []
    for a, b in combinations(masks, 2):
        union = np.logical_or(a, b).sum(axis=1)
        inter = np.logical_and(a, b).sum(axis=1)
        values.append(np.divide(inter, union, out=np.ones_like(union, dtype=float), where=union != 0).mean())
    return float(np.mean(values)) if values else None


def marginal_draw(pool, n):
    """Sample each feature independently from the real training bootstrap."""
    indices = torch.randint(len(pool), (n, pool.shape[1]))
    columns = torch.arange(pool.shape[1]).expand(n, -1)
    return pool[indices, columns]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--stage', choices=['validation', 'test'], default='validation')
    p.add_argument('--split-seed', type=int, default=123)
    p.add_argument('--replicates', type=int, default=3)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--teacher-epochs', type=int, default=100)
    p.add_argument('--train-n', type=int, default=8000)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lmbda', type=float, default=.1)
    p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if args.replicates < 2 or args.epochs < 1 or args.teacher_epochs < 1 or not 1 <= args.top_k <= 11:
        p.error('replicates >= 2, epochs >= 1, teacher-epochs >= 1, top-k in [1,11] required')
    torch.set_num_threads(args.threads)
    df = read_data(args.data)
    if 'critical_temp' not in df:
        raise ValueError('Missing critical_temp label')
    train_val, test = train_test_split(df, test_size=.2, random_state=args.split_seed)
    train, val = train_test_split(train_val, test_size=.25, random_state=args.split_seed)
    evaluation = val if args.stage == 'validation' else test
    columns = pick_columns(train, 11)
    if train[columns + ['critical_temp']].isna().any().any() or evaluation[columns + ['critical_temp']].isna().any().any():
        raise ValueError('Missing data in selected columns or target')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    correlations = train[columns].corr(method='spearman').abs().to_numpy()
    pairs = correlations[np.triu_indices(11, 1)]
    config = vars(args) | {'selected_features': columns, 'rows': {'train': len(train), 'validation': len(val), 'test': len(test)},
                           'train_abs_spearman_mean': float(pairs.mean()), 'train_abs_spearman_min': float(pairs.min()),
                           'train_fraction_pairs_abs_spearman_ge_0_7': float((pairs >= .7).mean()),
                           'note': 'Feature selection and scaling use training only; validation/test are never used for training. Both methods draw each replacement feature independently from the same real bootstrap training pool.',
                           'replacement_pool': 'real_bootstrap_training_data_independent_marginals_with_replacement'}
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(json.dumps(config, ensure_ascii=False), flush=True)
    X = train[columns].to_numpy(dtype=np.float32)
    Y = train['critical_temp'].to_numpy(dtype=np.float32)
    Xe = evaluation[columns].to_numpy(dtype=np.float32)
    Ye = evaluation['critical_temp'].to_numpy(dtype=np.float32)
    masks = {'fixed': [], 'distill': []}
    records = []
    for rep in range(args.replicates):
        rng = np.random.default_rng(args.split_seed * 1000 + rep)
        ids = rng.integers(len(X), size=args.train_n)
        sx, sy = StandardScaler(), StandardScaler()
        x = sx.fit_transform(X[ids]).astype(np.float32)
        y = sy.fit_transform(Y[ids, None]).astype(np.float32)
        xe = sx.transform(Xe).astype(np.float32)
        tx, ty = torch.from_numpy(x), torch.from_numpy(y)
        torch.manual_seed(10000 + rep)
        teacher = torch.nn.Sequential(torch.nn.Linear(11, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(teacher.parameters(), lr=.001)
        for _ in range(args.teacher_epochs):
            ind = torch.randint(len(tx), (args.batch_size,))
            loss = ((teacher(tx[ind]) - ty[ind]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        teacher.eval()
        cov = np.cov(x, rowvar=False)
        cov = (cov + cov.T) / 2
        xs = []
        for beta in (0., .33, .66):
            c = (1-beta)*np.eye(11) + beta*cov
            xs.append(rng.multivariate_normal(np.zeros(11), c + 1e-6*np.eye(11), size=(args.train_n + 2)//3).astype(np.float32))
        syn = np.concatenate(xs)[:args.train_n]
        outside = float(((syn < x.min(axis=0)) | (syn > x.max(axis=0))).any(axis=1).mean())
        with torch.no_grad():
            synth_y = teacher(torch.from_numpy(syn)).numpy()
        for method in ('fixed', 'distill'):
            torch.manual_seed(20000 + rep)
            model = hide_and_seek(11, 32, 32, 2, 2, args.lmbda, task='regression')
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            xx = tx if method == 'fixed' else torch.from_numpy(np.concatenate([x, syn]))
            yy = ty if method == 'fixed' else torch.from_numpy(np.concatenate([y, synth_y]))
            for step in range(args.epochs):
                ind = torch.randint(len(xx), (args.batch_size,))
                # Both methods share the real bootstrap pool; sample each column separately.
                perturb = marginal_draw(tx, args.batch_size)
                pred, mask = model(xx[ind], perturb)
                loss = ((pred - yy[ind]) ** 2).mean() + args.lmbda * ((step + 1) / args.epochs) ** 2 * mask.mean()
                opt.zero_grad(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                ex = torch.from_numpy(xe)
                # Common real reference pool and RNG for paired evaluation.
                torch.manual_seed(30000 + rep)
                predictions = [model(ex, marginal_draw(tx, len(ex)))[0].numpy() for _ in range(5)]
                mask = model.net_hide(ex).numpy()
            pred = sy.inverse_transform(np.mean(predictions, axis=0)).ravel()
            top = np.zeros_like(mask, dtype=bool)
            np.put_along_axis(top, np.argsort(mask, axis=1)[:, -args.top_k:], True, axis=1)
            masks[method].append((mask >= .5, top))
            row = {'bootstrap': rep, 'method': method, 'mae': mean_absolute_error(Ye, pred),
                   'rmse': float(np.sqrt(mean_squared_error(Ye, pred))), 'r2': r2_score(Ye, pred),
                   'selected_mean': float((mask >= .5).sum(axis=1).mean()),
                   'synthetic_any_outside_train_range': outside}
            records.append(row)
            print(json.dumps(row), flush=True)
            pd.DataFrame(records).to_csv(out / 'metrics.csv', index=False)
    summary = {}
    for method, entries in masks.items():
        dfm = pd.DataFrame(records).query('method == @method')
        summary[method] = {key: float(dfm[key].mean()) for key in ('mae', 'rmse', 'r2', 'selected_mean')}
        summary[method]['jaccard_threshold'] = pair_jaccard([e[0] for e in entries])
        summary[method]['jaccard_top_k'] = pair_jaccard([e[1] for e in entries])
        np.savez_compressed(out / (method + '_masks.npz'), threshold=np.stack([e[0] for e in entries]), top_k=np.stack([e[1] for e in entries]))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
