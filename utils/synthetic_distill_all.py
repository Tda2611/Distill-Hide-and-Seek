"""Correlation-robust training pilot for Hide&Seek (Syn4-Syn6).

Question: is the collapse of Hide&Seek when TRAINED at high correlation (rho=.9)
caused by the training signal (data seen by the selector) rather than by model
capacity?  Prior rho-shift runs showed train rho=0 -> test rho=.9 works, while
train rho=.9 collapses.  This pilot compares, inside ONE identical training loop
(same nets, same loss, same optimiser; only the training data differs):

  fixed  : train only at --fixed-rho            (the failure mode / baseline)
  rho0   : train only at rho=0                  (known-good reference)
  mixed  : train on a pool of --mix-rhos, same TOTAL n as the others
           (marginal replacement is drawn inside each rho-domain)

and evaluates every trained model at each --eval-rhos on fresh validation data.

Self-contained: needs only numpy, torch, scikit-learn and Data_Generation.py
(placed in the same folder as this file).  Prints a summary table at the end
(mean +- std, worst seed, paired wins vs `fixed`) and writes metrics.jsonl,
summary.json.

Example (Kaggle / Colab cell):
    !python corr_robust_pilot.py --datasets Syn5 Syn6 --seeds 0 1 2 3 4 5 6 7 8 9

NOTE: `mixed` is an oracle-style protocol (the generator lets us vary rho and
regenerate labels).  It tests the mechanism; it is not directly deployable on
real data where rho cannot be chosen.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from Data_Generation import generate_data, Label_Generation

SWITCH_IDX = 10  # X11 in Syn4-Syn6


# ----------------------------------------------------------------- model ----
def mlp(i, h, o, layers):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, h), nn.ReLU()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


def zca(x, eps=1e-3):
    """Symmetric (ZCA) whitening matrix W so that cov(x @ W) ~ I.  Label-free: estimated
    from the training rows only.  eps keeps near-singular directions from exploding."""
    x = x - x.mean(0, keepdim=True)
    S = x.T @ x / max(len(x) - 1, 1)
    evals, evecs = torch.linalg.eigh(S)
    return evecs @ torch.diag((evals.clamp_min(0) + eps) ** -0.5) @ evecs.T


class HideSeek(nn.Module):
    """Same structure as hide_and_seek.model (hidden=32, 2 hidden layers).

    Optional fixed linear whitening W (default off, then bit-identical to the plain
    model): whiten_sel feeds the selector x @ W, whiten_pred feeds the predictor
    (m*x + (1-m)*repl) @ W.  The mask itself stays one value per ORIGINAL feature."""

    def __init__(self, d, hidden=32, layers=2, W=None, whiten_sel=False, whiten_pred=False):
        super().__init__()
        self.hide = mlp(d, hidden, d, layers)
        self.seek = mlp(d, hidden, 2, layers)
        self.register_buffer('W', W)
        self.ws, self.wp = whiten_sel, whiten_pred

    def mask(self, x):
        z = x @ self.W if (self.ws and self.W is not None) else x
        return torch.sigmoid(self.hide(z))

    def forward(self, x, repl):
        m = self.mask(x)
        mixed = m * x + (1 - m) * repl
        if self.wp and self.W is not None:
            mixed = mixed @ self.W
        return self.seek(mixed), m


# --------------------------------------------------------------- metrics ----
def tpr_fdr(binary, truth):
    """Row-wise TPR/FDR in %, identical to utils/tools.performance_metric."""
    tpr = 100 * (binary * truth).sum(1) / (truth.sum(1) + 1e-8)
    fdr = 100 * (binary * (1 - truth)).sum(1) / (binary.sum(1) + 1e-8)
    return tpr.mean(), fdr.mean()


def f1_pct(binary, truth):
    """Row-wise F1 in %, identical to utils/tools.compute_f1."""
    tp = ((binary == 1) & (truth == 1)).sum(1)
    fp = ((binary == 1) & (truth == 0)).sum(1)
    fn = ((binary == 0) & (truth == 1)).sum(1)
    return 100 * np.mean(2 * tp / (2 * tp + fp + fn + 1e-10))


# ------------------------------------------------------------- utilities ----
def marginal_draw(x, gen):
    """Replace every column by an independent with-replacement draw of itself."""
    n, d = x.shape
    idx = torch.randint(n, (n, d), device=x.device, generator=gen)
    return x.gather(0, idx)


def domains_for(method, args):
    if method in ('fixed', 'wh_sel', 'wh_pred', 'wh_both'):
        return [(args.fixed_rho, args.train_n)]
    if method == 'rho0':
        return [(0.0, args.train_n)]
    if method == 'rho0_small':  # control: same number of rho=0 rows as inside `mixed`
        return [(0.0, args.train_n // len(args.mix_rhos))]
    if method in ('reweight', 'distill'):  # real rows identical to `fixed`
        return [(args.fixed_rho, args.train_n)]
    if method == 'mixed':
        k = len(args.mix_rhos)
        w = args.mix_weights or [1.0] * k
        if len(w) != k:
            raise ValueError('--mix-weights must have one entry per --mix-rhos')
        return [(r, max(100, int(round(args.train_n * wi / sum(w))))) for r, wi in zip(args.mix_rhos, w)]
    raise ValueError(method)


def reweight_weights(x_std, beta):
    """Self-normalised importance weights moving rows toward a LESS correlated
    Gaussian: w = N(x; 0, S_t) / N(x; 0, S), S = empirical covariance of the
    training rows (no knowledge of rho), S_t = (1-beta) I + beta S.
    beta=0 targets independence.  Returns (weights with mean 1, ESS fraction)."""
    S = np.cov(x_std, rowvar=False)
    St = (1 - beta) * np.eye(S.shape[0]) + beta * S

    def logpdf(M):
        L = np.linalg.cholesky(M)
        z = np.linalg.solve(L, x_std.T)
        return -0.5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum()

    lw = logpdf(St) - logpdf(S)
    w = np.exp(lw - lw.max())
    ess = float(w.sum() ** 2 / (w ** 2).sum() / len(w))
    return w / w.mean(), ess


def train_one(method, dataset, seed, ds_i, args, device):
    doms = domains_for(method, args)
    xs, ys, sizes = [], [], []
    for j, (rho, n) in enumerate(doms):
        dseed = args.data_seed_base + 100000 * ds_i + 100 * seed + j
        x, y, _ = generate_data(n, dataset, dseed, rho=rho)
        xs.append(x); ys.append(y.argmax(1)); sizes.append(n)
    x_all = np.concatenate(xs); y_all = np.concatenate(ys)
    scaler = StandardScaler().fit(x_all)
    tx = torch.as_tensor(scaler.transform(x_all), dtype=torch.float32, device=device)
    ty = torch.as_tensor(y_all, dtype=torch.long, device=device)
    row_w, info, soft_t = None, {}, None
    pool = tx  # replacement / evaluation pool = REAL rows only
    if method == 'reweight':
        w, ess = reweight_weights(scaler.transform(x_all), args.reweight_beta)
        row_w = torch.as_tensor(w, dtype=torch.float32, device=device)
        info['ess_fraction'] = ess
    if method == 'distill':
        # Deployable augmentation: a teacher fitted on the real rows labels synthetic
        # Gaussian inputs whose covariance is shrunk toward I.  No generator knowledge used.
        d = tx.shape[1]
        K = max(1, args.teacher_ensemble)
        teachers = []
        for k in range(K):  # k=0 reproduces the single-teacher runs exactly
            torch.manual_seed(seed + 999 + 1000 * k)
            teacher = mlp(d, 64, 2, 2).to(device)
            topt = torch.optim.Adam(teacher.parameters(), lr=1e-3)
            for _ in range(args.teacher_epochs):
                topt.zero_grad(); F.cross_entropy(teacher(tx), ty).backward(); topt.step()
            teachers.append(teacher)
        S = np.cov(scaler.transform(x_all), rowvar=False)
        per = args.distill_n // len(args.distill_betas)
        syn = []
        for j, b in enumerate(args.distill_betas):
            L = np.linalg.cholesky((1 - b) * np.eye(d) + b * S)
            z = np.random.RandomState(args.data_seed_base + 777 + 100 * seed + j).randn(per, d) @ L.T
            syn.append(z)
        syn_t = torch.as_tensor(np.concatenate(syn), dtype=torch.float32, device=device)
        with torch.no_grad():
            probs = torch.stack([torch.softmax(t(syn_t), 1) for t in teachers])  # K x N x 2
        p_syn = probs.mean(0)
        # Teacher disagreement (std of P(y=1) across the ensemble); label-free, deployable.
        dis = probs[:, :, 1].std(0, unbiased=False).cpu().numpy() if K > 1 else np.zeros(len(syn_t))

        def _rank(a):
            return np.argsort(np.argsort(a)).astype(float)

        # Oracle-only diagnostics (NEVER used in training): teacher error vs the true P(y=1|x)
        true_chunks, keep_chunks = [], []
        for j, b in enumerate(args.distill_betas):
            sl = slice(j * per, (j + 1) * per)
            raw = scaler.inverse_transform(syn[j])
            true_p1 = Label_Generation(raw, dataset)[1][:, 1]
            true_chunks.append(true_p1)
            err = np.abs(p_syn[sl, 1].cpu().numpy() - true_p1)
            info[f'teacher_mae_beta{b}'] = float(err.mean())
            if K > 1:
                info[f'dis_err_spearman_beta{b}'] = float(np.corrcoef(_rank(dis[sl]), _rank(err))[0, 1])
            if K > 1 and args.filter_keep < 1:  # keep the rows the ensemble agrees on most (per beta chunk)
                keep = dis[sl] <= np.quantile(dis[sl], args.filter_keep)
                info[f'kept_mae_beta{b}'] = float(err[keep].mean())
            else:
                keep = np.ones(per, dtype=bool)
            keep_chunks.append(keep)
        if args.oracle_labels:  # DIAGNOSTIC UPPER BOUND ONLY: uses the true generator, not deployable
            t1 = torch.as_tensor(np.concatenate(true_chunks), dtype=torch.float32, device=device)
            p_syn = torch.stack([1 - t1, t1], 1)
        keep_all = torch.as_tensor(np.concatenate(keep_chunks), device=device)
        syn_t, p_syn = syn_t[keep_all], p_syn[keep_all]
        soft_t = torch.cat([F.one_hot(ty, 2).float(), p_syn])
        tx = torch.cat([tx, syn_t])
        sizes = sizes + [int(k.sum()) for k in keep_chunks]
    bounds = np.cumsum([0] + sizes)

    torch.manual_seed(seed)
    if method.startswith('wh_'):  # whitening ablations: same data as `fixed`, same init seed
        W = zca(tx.double(), args.whiten_eps).float()
        model = HideSeek(tx.shape[1], W=W, whiten_sel=method in ('wh_sel', 'wh_both'),
                         whiten_pred=method in ('wh_pred', 'wh_both')).to(device)
    else:
        model = HideSeek(tx.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator(device=device)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    curve, n_real = [], sizes[0]
    for epoch in range(args.epochs):
        gen.manual_seed(seed * 100003 + epoch)
        # perturb inside each rho-domain so replacement keeps that domain's marginals
        repl = torch.cat([marginal_draw(tx[a:b], gen) for a, b in zip(bounds[:-1], bounds[1:])])
        opt.zero_grad()
        logits, mask = model(tx, repl)
        if soft_t is not None:
            ce = -(soft_t * F.log_softmax(logits, 1)).sum(1).mean()
        else:
            ce = F.cross_entropy(logits, ty, reduction='none')
            ce = ce.mean() if row_w is None else (ce * row_w).mean()
        loss = ce + args.lmbda * (epoch / args.epochs) ** 2 * mask.mean()
        if not torch.isfinite(loss):
            raise RuntimeError('non-finite loss')
        loss.backward(); opt.step()
        if args.log_curve and (epoch % 10 == 0 or epoch == args.epochs - 1):  # diagnostics only, no RNG use
            curve.append([epoch, float(ce), float(mask[:n_real].mean()), float((mask[:n_real] > .5).float().mean())])
    if args.log_curve:
        info['curve'] = curve  # rows: [epoch, cross-entropy, mean mask, share of mask>0.5] on the real training rows
    if device.type == 'cuda':
        torch.cuda.synchronize()
    return model.eval(), scaler, pool, time.perf_counter() - t0, info


@torch.no_grad()
def evaluate(model, scaler, tx, dataset, seed, ds_i, rho_eval, eval_i, args, device):
    vseed = args.data_seed_base + 5_000_000 + 100000 * ds_i + 100 * seed + eval_i
    x, y, truth = generate_data(args.validation_n, dataset, vseed, rho=rho_eval)
    vx = torch.as_tensor(scaler.transform(x), dtype=torch.float32, device=device)
    yv = y.argmax(1)
    gen = torch.Generator(device=device)
    aucs, accs = [], []
    for k in range(args.draws):
        gen.manual_seed(160000 + seed * args.draws + k + 7919 * eval_i)
        idx = torch.randint(len(tx), (len(vx), vx.shape[1]), device=device, generator=gen)
        logits, mask = model(vx, tx.gather(0, idx))
        aucs.append(roc_auc_score(yv, torch.softmax(logits, 1)[:, 1].cpu().numpy()))
        accs.append(float((logits.argmax(1).cpu().numpy() == yv).mean()) * 100)  # accuracy of the seek net on masked input (%)
    binary = (mask.cpu().numpy() > .5).astype(float)
    tpr, fdr = tpr_fdr(binary, truth)
    return dict(f1=float(f1_pct(binary, truth)), tpr=float(tpr), fdr=float(fdr),
                selected=float(binary.mean()), auc=float(np.mean(aucs)), acc=float(np.mean(accs)),
                switch_acc=float((binary[:, SWITCH_IDX] == truth[:, SWITCH_IDX]).mean()) if dataset in ('Syn4', 'Syn5', 'Syn6') else float('nan'))


# --------------------------------------------------------------- summary ----
def summarise(rows, args):
    by = defaultdict(list)
    for r in rows:
        by[(r['dataset'], r['rho_eval'], r['method'])].append(r)
    summary, lines = [], []
    hdr = f"{'dataset':7} {'rho_eval':8} {'method':6} {'n':>3} {'F1 mean±std':>14} {'worst':>6} " \
          f"{'TPR':>6} {'FDR':>6} {'sel':>6} {'switch':>6} {'AUC':>6} {'ACC':>6} | vs fixed: dF1  wins"
    lines.append(hdr)
    for (ds, re_, m), rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r['seed'])
        f1 = np.array([r['f1'] for r in rs])
        extra = ''
        d_f1 = wins = None
        if m != 'fixed' and (ds, re_, 'fixed') in by:
            base = {r['seed']: r['f1'] for r in by[(ds, re_, 'fixed')]}
            common = [r for r in rs if r['seed'] in base]
            diff = np.array([r['f1'] - base[r['seed']] for r in common])
            d_f1, wins = float(diff.mean()), f'{int((diff > 0).sum())}/{len(diff)}'
            extra = f'{d_f1:+8.2f}  {wins}'
        row = dict(dataset=ds, rho_eval=re_, method=m, n_seeds=len(rs), f1_mean=float(f1.mean()),
                   f1_std=float(f1.std()), f1_worst=float(f1.min()),
                   tpr=float(np.mean([r['tpr'] for r in rs])), fdr=float(np.mean([r['fdr'] for r in rs])),
                   selected=float(np.mean([r['selected'] for r in rs])),
                   switch_acc=float(np.mean([r['switch_acc'] for r in rs])),
                   auc=float(np.mean([r['auc'] for r in rs])), acc=float(np.mean([r['acc'] for r in rs])), delta_f1_vs_fixed=d_f1, wins_vs_fixed=wins)
        summary.append(row)
        lines.append(f"{ds:7} {re_:<8} {m:6} {len(rs):>3} {f1.mean():7.2f}±{f1.std():5.2f} {f1.min():6.2f} "
                     f"{row['tpr']:6.1f} {row['fdr']:6.1f} {row['selected']:6.3f} {row['switch_acc']:6.3f} "
                     f"{row['auc']:6.3f} {row['acc']:6.2f} | {extra}")
    return summary, '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', type=Path, default=None, help='default: corr_robust_<timestamp>')
    p.add_argument('--datasets', nargs='+', default=['Syn5', 'Syn6'], choices=['Syn1', 'Syn2', 'Syn3', 'Syn4', 'Syn5', 'Syn6'])
    p.add_argument('--seeds', nargs='+', type=int, default=list(range(10)))
    p.add_argument('--methods', nargs='+', default=['fixed', 'rho0', 'rho0_small', 'mixed'],
                   choices=['fixed', 'rho0', 'rho0_small', 'mixed', 'reweight', 'distill',
                            'wh_sel', 'wh_pred', 'wh_both'])
    p.add_argument('--log-curve', action='store_true', help='record per-10-epoch training curves in metrics.jsonl')
    p.add_argument('--whiten-eps', type=float, default=1e-3,
                   help='ridge added to the eigenvalues before whitening (wh_* methods)')
    p.add_argument('--distill-betas', nargs='+', type=float, default=[0., .33, .66],
                   help='synthetic input covariance (1-b)I + b*S per chunk; b=1 is a same-correlation control')
    p.add_argument('--distill-n', type=int, default=10000, help='total synthetic rows added by `distill`')
    p.add_argument('--cov-structure', choices=['equi', 'toeplitz', 'block'], default='equi',
                   help='correlation structure of X (labels/ground truth unchanged): equi = all pairs rho; '
                        'toeplitz = rho^|i-j|; block = rho inside {X1-4},{X5-8},{X9-11}, 0 between blocks')
    p.add_argument('--teacher-epochs', type=int, default=300)
    p.add_argument('--teacher-ensemble', type=int, default=1,
                   help='number of teachers; >1 enables disagreement diagnostics and --filter-keep')
    p.add_argument('--filter-keep', type=float, default=1.0,
                   help='fraction of synthetic rows kept per beta chunk, lowest teacher-ensemble '
                        'disagreement first (needs --teacher-ensemble > 1); 1 = keep all')
    p.add_argument('--oracle-labels', action='store_true',
                   help='DIAGNOSTIC ONLY: label the synthetic rows with the TRUE P(y|x) instead of the teacher '
                        '(upper bound of the distill pipeline; not deployable)')
    p.add_argument('--fixed-rho', type=float, default=.9)
    p.add_argument('--mix-rhos', nargs='+', type=float, default=[0., .3, .6, .9])
    p.add_argument('--mix-weights', nargs='+', type=float, default=None,
                   help='relative share of rows per --mix-rhos entry (default equal)')
    p.add_argument('--reweight-beta', type=float, default=.3,
                   help='target covariance (1-b)I + b*S for `reweight`; 0 = independence')
    p.add_argument('--eval-rhos', nargs='+', type=float, default=[0., .5, .9])
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--train-n', type=int, default=10000, help='TOTAL training rows (split across mix domains)')
    p.add_argument('--validation-n', type=int, default=10000)
    p.add_argument('--draws', type=int, default=3)
    p.add_argument('--lmbda', type=float, default=.3)
    p.add_argument('--data-seed-base', type=int, default=141000)
    args = p.parse_args()
    if any(not 0 <= r < 1 for r in args.mix_rhos + args.eval_rhos + [args.fixed_rho]):
        p.error('rho values must be in [0, 1)')
    if len(set(args.seeds)) != len(args.seeds):
        p.error('seeds must be unique')
    if args.train_n // len(args.mix_rhos) < 100:
        p.error('train-n too small for the number of mix rhos')
    if args.cov_structure != 'equi':
        import Data_Generation as DG  # generate_data looks generate_X up in this module at call time

        def _cov(d, rho):
            if args.cov_structure == 'toeplitz':
                i = np.arange(d)
                return rho ** np.abs(i[:, None] - i[None, :])
            C = np.eye(d)  # block: groups of consecutive features, correlated inside a group only
            for a, b in ((0, 4), (4, 8), (8, d)):
                C[a:b, a:b] = rho
            np.fill_diagonal(C, 1.0)
            return C

        def _gen_x(n=10000, num_features=11, rho=0.0):
            if rho == 0.0 or rho is None:
                return np.random.randn(n, num_features)
            return np.random.multivariate_normal(np.zeros(num_features), _cov(num_features, rho), size=n)

        DG.generate_X = _gen_x
    out = args.output or Path(f'corr_robust_{time.strftime("%Y%m%d_%H%M%S")}')
    out.mkdir(parents=True, exist_ok=False)
    cfg = vars(args).copy(); cfg['output'] = str(out)
    (out / 'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device={device} out={out}', flush=True)

    rows, total = [], len(args.datasets) * len(args.seeds) * len(args.methods)
    done = 0
    with (out / 'metrics.jsonl').open('x', encoding='utf-8') as fh:
        for ds_i, dataset in enumerate(args.datasets):
            for seed in args.seeds:
                for method in args.methods:
                    done += 1
                    model, scaler, tx, secs, info = train_one(method, dataset, seed, ds_i, args, device)
                    for e_i, rho_eval in enumerate(args.eval_rhos):
                        m = evaluate(model, scaler, tx, dataset, seed, ds_i, rho_eval, e_i, args, device)
                        row = dict(dataset=dataset, seed=seed, method=method, rho_eval=rho_eval,
                                   train_seconds=secs, **info, **m)
                        rows.append(row); fh.write(json.dumps(row) + '\n'); fh.flush()
                    print(f'[{done}/{total}] {dataset} seed={seed} {method} ({secs:.1f}s) '
                          + ' '.join(f"rho{r['rho_eval']}:F1={r['f1']:.1f}" for r in rows[-len(args.eval_rhos):]),
                          flush=True)
    summary, table = summarise(rows, args)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (out / 'summary.txt').write_text(table, encoding='utf-8')
    print('\n' + table)
    print(f'\nSaved to {out}/ (metrics.jsonl, summary.json, summary.txt). Zip it to download.')


if __name__ == '__main__':
    main()
