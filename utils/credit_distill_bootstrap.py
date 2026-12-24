"""Credit bootstrap pilot: teacher distillation with marginal resampling.

Synthetic values come from bootstrap training rows, so every feature retains
its empirical support. Per-feature random replacement weakens dependence but
may create implausible joint combinations. Not Gaussian covariance shrinkage.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hide_and_seek.model import hide_and_seek


def load_data(name, path):
    if name == 'credit':
        df = pd.read_excel(path, header=1)
        y = df.pop('default payment next month').to_numpy()
        df = df.drop(columns=['ID'])
        groups = np.arange(len(df)).astype(str)
    else:
        df = pd.read_csv(path, index_col=0)
        groups = df.index.astype(str).to_numpy()
        y = df.iloc[:, -1].to_numpy()
        df = df.iloc[:, :-1]
    x = df.to_numpy(dtype=np.float64)
    if not np.isfinite(x).all() or pd.isna(y).any():
        raise ValueError('Data contains missing or non-finite values')
    return x, LabelEncoder().fit_transform(y), groups, list(df.columns)


def split_groups(y, groups, seed):
    unique, inverse = np.unique(groups, return_inverse=True)
    first = np.full(len(unique), len(y), dtype=int)
    np.minimum.at(first, inverse, np.arange(len(y)))
    labels = y[first]
    if np.any(y != labels[inverse]):
        raise ValueError('A patient has conflicting labels')
    train, test = train_test_split(np.arange(len(unique)), test_size=.2, random_state=seed, stratify=labels)
    return unique[train], unique[test], labels[train]


def three_way_split(y, groups, seed):
    development, test, dev_labels = split_groups(y, groups, seed)
    train, validation = train_test_split(development, test_size=.25, random_state=seed + 1, stratify=dev_labels)
    return train, validation, test


def fit(x, y, method, seed, args, classes, device):
    torch.manual_seed(seed)
    tx = torch.tensor(x, dtype=torch.float32, device=device)
    ty = torch.tensor(y, dtype=torch.long, device=device)
    targets = F.one_hot(ty, classes).float()
    sizes = [len(x)]
    if method == 'distill':
        teacher = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.ReLU(),
                                      torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, classes)).to(device)
        opt = torch.optim.Adam(teacher.parameters(), lr=.001)
        for _ in range(args.teacher_epochs):
            opt.zero_grad(); loss = F.cross_entropy(teacher(tx), ty); loss.backward(); opt.step()
        rng = np.random.default_rng(seed + 40000)
        chunks = []
        for beta in (0., .33, .66):
            # Start from real rows; retain each coordinate with probability beta,
            # otherwise resample it independently from the training marginal.
            n = len(x) // 3
            base = x[rng.integers(len(x), size=n)].copy()
            indices = rng.integers(len(x), size=(n, x.shape[1]))
            replacements = x[indices, np.arange(x.shape[1])]
            keep = rng.random(base.shape) < beta
            chunks.append(np.where(keep, base, replacements))
        syn = torch.tensor(np.concatenate(chunks), dtype=torch.float32, device=device)
        with torch.no_grad():
            soft = torch.softmax(teacher(syn), dim=1)
        targets = torch.cat([targets, soft]); tx = torch.cat([tx, syn]); sizes += [len(c) for c in chunks]
    torch.manual_seed(seed)
    model = hide_and_seek(x.shape[1], 32, 32, 2, 2, args.lmbda, task='classification', num_classes=classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    generator = torch.Generator(device=device)
    bounds = np.cumsum([0] + sizes)
    for epoch in range(args.epochs):
        generator.manual_seed(seed * 100003 + epoch)
        repl = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            chunk = tx[a:b]
            ix = torch.randint(len(chunk), chunk.shape, generator=generator, device=device)
            repl.append(chunk.gather(0, ix))
        optimizer.zero_grad()
        logits, mask = model(tx, torch.cat(repl))
        loss = -(targets * F.log_softmax(logits, 1)).sum(1).mean() + args.lmbda * (epoch / args.epochs) ** 2 * mask.mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite loss')
        loss.backward(); optimizer.step()
    return model.eval(), tx[:len(x)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['credit', 'tcga'], required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--methods', nargs='+', choices=['fixed', 'distill'], default=['fixed'])
    p.add_argument('--bootstraps', type=int, default=20)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--teacher-epochs', type=int, default=300)
    p.add_argument('--lmbda', type=float, default=.1)
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--stage', choices=['validation', 'test'], default='validation', help='Evaluate only on validation or the untouched test split')
    p.add_argument('--variation', choices=['combined', 'bootstrap_only', 'seed_only'], default='combined', help='Vary both sources, bootstrap data only, or model seed only (full training data)')
    args = p.parse_args()
    if args.dataset != 'credit':
        p.error('This pilot is specifically for Credit Default')
    if args.bootstraps < 2 or args.epochs < 1 or args.teacher_epochs < 1 or not 0 < args.threshold < 1:
        p.error('Require bootstraps >= 2, positive epochs, and threshold between 0 and 1')
    x, y, groups, names = load_data(args.dataset, args.data)
    if not 1 <= args.top_k <= x.shape[1]:
        p.error('top-k must be between 1 and the number of features')
    train_groups, val_groups, test_groups = three_way_split(y, groups, args.seed)
    eval_groups = val_groups if args.stage == 'validation' else test_groups
    test_idx = np.flatnonzero(np.isin(groups, eval_groups))
    train_idx = np.flatnonzero(np.isin(groups, train_groups))
    assert not (set(train_groups) & set(val_groups) or set(train_groups) & set(test_groups) or set(val_groups) & set(test_groups))
    label_by_group = pd.Series(y, index=groups).groupby(level=0).first()
    train_labels = label_by_group.loc[train_groups].to_numpy()
    lookup = {g: [] for g in train_groups}
    for i in train_idx:
        lookup[groups[i]].append(i)
    args.output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy(); config['data'] = str(args.data); config['output'] = str(args.output)
    config.update(train_rows=len(train_idx), evaluation_rows=len(test_idx), train_groups=len(train_groups), validation_groups=len(val_groups), test_groups=len(test_groups), features=names, synthetic_method='empirical_marginal_resampling', retention_probabilities=[0., .33, .66])
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    masks = {m: [] for m in args.methods}; records = []
    for b in range(args.bootstraps):
        rng = np.random.default_rng(args.seed + b * 1009)
        # Stratified group bootstrap preserves class presence and class counts.
        if args.variation == 'seed_only':
            ix = train_idx
        else:
            sampled = np.concatenate([rng.choice(train_groups[train_labels == c], size=sum(train_labels == c), replace=True) for c in np.unique(train_labels)])
            ix = np.concatenate([lookup[g] for g in sampled])
        scaler = StandardScaler().fit(x[ix]); xb = scaler.transform(x[ix]); xt = scaler.transform(x[test_idx])
        for method in args.methods:
            seed = args.seed if args.variation == 'bootstrap_only' else args.seed + b * 1009
            model, pool = fit(xb, y[ix], method, seed, args, len(np.unique(y)), args.device)
            test = torch.tensor(xt, dtype=torch.float32, device=args.device)
            gen = torch.Generator(device=args.device); gen.manual_seed(seed + 900000)
            with torch.no_grad():
                probs = []
                for _ in range(5):
                    ids = torch.randint(len(pool), test.shape, generator=gen, device=args.device)
                    logits, mask = model(test, pool.gather(0, ids))
                    probs.append(torch.softmax(logits, 1).cpu().numpy())
                prob = np.mean(probs, axis=0); scores = mask.cpu().numpy()
            pred = prob.argmax(1); truth = y[test_idx]
            rec = dict(bootstrap=b, method=method, accuracy=accuracy_score(truth, pred), balanced_accuracy=balanced_accuracy_score(truth, pred), macro_f1=f1_score(truth, pred, average='macro'), selected_mean=float((scores > args.threshold).sum(1).mean()))
            if prob.shape[1] == 2:
                rec.update(auc=roc_auc_score(truth, prob[:, 1]), pr_auc=average_precision_score(truth, prob[:, 1]))
            records.append(rec); masks[method].append(scores)
            print(json.dumps(rec), flush=True)
    pd.DataFrame(records).to_csv(args.output / 'metrics.csv', index=False)
    summaries = {}
    for method, values in masks.items():
        scores = np.stack(values); binary = scores > args.threshold
        top = np.zeros_like(binary)
        np.put_along_axis(top, np.argsort(scores, axis=2)[:, :, -args.top_k:], True, axis=2)
        def jaccard(a, b):
            union = (a | b).sum(1); inter = (a & b).sum(1)
            return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union != 0).mean()
        pairs = list(itertools.combinations(range(len(values)), 2))
        summaries[method] = dict(jaccard_threshold=float(np.mean([jaccard(binary[i], binary[j]) for i, j in pairs])), jaccard_top_k=float(np.mean([jaccard(top[i], top[j]) for i, j in pairs])), empty_mask_rate=float((binary.sum(2) == 0).mean()), selected_mean=float(binary.sum(2).mean()))
        pd.DataFrame({'feature': names, 'selection_frequency': binary.mean(axis=(0, 1)), 'mean_mask': scores.mean(axis=(0, 1))}).sort_values('selection_frequency', ascending=False).to_csv(args.output / f'{method}_feature_frequency.csv', index=False)
        np.savez_compressed(args.output / f'{method}_masks.npz', masks=scores, test_row_indices=test_idx)
    (args.output / 'summary.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
