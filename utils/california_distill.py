"""California semi-synthetic benchmark: fixed vs Gaussian teacher distillation.

Replicates the repository's longitude-only input, filtering, split and soft-label
mechanism. Distill inputs may be out of distribution. Ground truth is used only
for evaluation; it is never used to train or select hyperparameters.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hide_and_seek.model import hide_and_seek


def prepare(path, split_seed):
    df = pd.read_csv(path)
    df = df[df.houseage < 50].copy()
    def filter_quantile(frame, low, high, ignored):
        cols = [c for c in frame.select_dtypes(include='number') if c not in ignored]
        return frame[((frame[cols] >= frame[cols].quantile(low)) & (frame[cols] <= frame[cols].quantile(high))).all(axis=1)]
    df = filter_quantile(df, .01, 1, ['latitude', 'longitude'])
    df = filter_quantile(df, 0, .97, ['houseage', 'latitude', 'longitude'])
    loc = np.select([df.longitude < -121.5, df.longitude < -118.5], [0, 1], default=2)
    df = df.copy(); df['location'] = loc
    train, rest = train_test_split(df, test_size=.2, random_state=split_seed)
    val, test = train_test_split(rest, test_size=.5, random_state=split_seed)
    cols = ['medinc', 'houseage', 'averooms', 'avebedrms', 'population', 'aveoccup', 'longitude']
    # Feature scaling matches the benchmark: StandardScaler fitted on train only.
    scale_cols = [c for c in df.columns if c != 'location']
    scaler = StandardScaler().fit(train[scale_cols])
    def convert(part):
        scaled = pd.DataFrame(scaler.transform(part[scale_cols]), columns=scale_cols)
        region = part.location.to_numpy()
        logit = np.select([region == 0, region == 1],
                          [scaled.averooms - scaled.avebedrms, scaled.population / scaled.aveoccup],
                          default=5 * scaled.medinc - 2 * scaled.houseage ** 2)
        p = 1 / (1 + np.exp(-np.clip(logit, -50, 50)))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        truth = np.zeros((len(part), len(cols)), dtype=bool)
        for j, features in enumerate([['averooms', 'avebedrms', 'longitude'], ['population', 'aveoccup', 'longitude'], ['medinc', 'houseage', 'longitude']]):
            for feature in features:
                truth[region == j, cols.index(feature)] = True
        return scaled[cols].to_numpy(dtype=np.float32), np.stack([1 - p, p], 1).astype(np.float32), truth, region
    return convert(train), convert(val), convert(test), cols


def soft_ce(logits, targets):
    return -(targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def train(x, targets, method, seed, args):
    device = args.device
    tx = torch.as_tensor(x, device=device); ty = torch.as_tensor(targets, device=device)
    chunks = [tx]; ychunks = [ty]
    if method != 'fixed':
        torch.manual_seed(seed + 999)
        teacher = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2)).to(device)
        opt = torch.optim.Adam(teacher.parameters(), lr=.001)
        for _ in range(args.teacher_epochs):
            opt.zero_grad(); loss = soft_ce(teacher(tx), ty); loss.backward(); opt.step()
        cov = np.cov(x, rowvar=False)
        rng = np.random.default_rng(seed + 20000)
        betas = [1.] if method == 'same_corr' else [0., .33, .66]
        counts = [len(x) // len(betas)] * len(betas); counts[-1] += len(x) - sum(counts)
        for beta, n in zip(betas, counts):
            covariance = (1 - beta) * np.eye(x.shape[1]) + beta * cov + 1e-6 * np.eye(x.shape[1])
            sample = torch.as_tensor(rng.multivariate_normal(np.zeros(x.shape[1]), covariance, n).astype(np.float32), device=device)
            with torch.no_grad():
                labels = torch.softmax(teacher(sample), 1)
            chunks.append(sample); ychunks.append(labels)
    torch.manual_seed(seed)
    model = hide_and_seek(x.shape[1], 32, 32, 2, 2, args.lmbda, task='classification', num_classes=2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    gen = torch.Generator(device=device)
    for epoch in range(args.epochs):
        gen.manual_seed(seed * 100003 + epoch)
        replacement = [c.gather(0, torch.randint(len(c), c.shape, generator=gen, device=device)) for c in chunks]
        opt.zero_grad(); logits, mask = model(torch.cat(chunks), torch.cat(replacement))
        loss = soft_ce(logits, torch.cat(ychunks)) + args.lmbda * (epoch / args.epochs) ** 2 * mask.mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        loss.backward(); opt.step()
    return model.eval(), tx


def evaluate(model, pool, data, seed, args):
    x, y, truth, region = data
    t = torch.as_tensor(x, device=args.device); gen = torch.Generator(device=args.device); gen.manual_seed(seed + 900000)
    with torch.no_grad():
        probabilities = []
        for _ in range(args.draws):
            idx = torch.randint(len(pool), t.shape, generator=gen, device=args.device)
            logits, mask = model(t, pool.gather(0, idx)); probabilities.append(torch.softmax(logits, 1).cpu().numpy())
        scores = mask.cpu().numpy()
    prob = np.clip(np.mean(probabilities, axis=0), 1e-7, 1)
    binary = scores > .5
    tp = (binary & truth).sum(1); fp = (binary & ~truth).sum(1); fn = (~binary & truth).sum(1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    out = dict(feature_f1=float(100*f1.mean()), tpr=float(100*np.mean(tp / np.maximum(tp + fn, 1))), fdr=float(100*np.mean(fp / np.maximum(tp + fp, 1))), selected_mean=float(binary.sum(1).mean()), soft_log_loss=float(-(y*np.log(prob)).sum(1).mean()), region_f1={str(i): float(100*f1[region == i].mean()) for i in np.unique(region)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=['fixed', 'distill', 'same_corr'], default=['fixed', 'distill', 'same_corr'])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--split-seed', type=int, default=42); parser.add_argument('--stage', choices=['validation', 'test'], default='validation')
    parser.add_argument('--epochs', type=int, default=500); parser.add_argument('--teacher-epochs', type=int, default=300)
    parser.add_argument('--lmbda', type=float, default=.06); parser.add_argument('--draws', type=int, default=5)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    if min(args.epochs, args.teacher_epochs, args.draws) < 1 or args.lmbda < 0 or min(args.seeds) < 0:
        parser.error('epochs and draws must be positive; lambda and seeds must be nonnegative')
    train_data, val, test, cols = prepare(args.data, args.split_seed)
    data = val if args.stage == 'validation' else test
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = vars(args).copy(); cfg.update(data=str(args.data), output=str(args.output), features=cols, train_n=len(train_data[0]), eval_n=len(data[0]))
    (args.output / 'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    rows = []
    for seed in args.seeds:
        for method in args.methods:
            model, pool = train(train_data[0], train_data[1], method, seed, args)
            row = {'seed': seed, 'method': method, **evaluate(model, pool, data, seed, args)}
            rows.append(row); print(json.dumps(row), flush=True)
    (args.output / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    summary = {}
    for method in args.methods:
        sub = [r for r in rows if r['method'] == method]
        summary[method] = {k: float(np.mean([r[k] for r in sub])) for k in ('feature_f1', 'tpr', 'fdr', 'selected_mean', 'soft_log_loss')}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
