"""Semi-synthetic Hide&Seek test on REAL feature matrices (Syn4-Syn6 labels).

Question: does the high-correlation failure (and the effect of `distill`) show up
on real data, where correlation is not an artificial equicorrelated Gaussian?

Features come from real datasets (prepared by prepare_real_x.py: 11 columns per
dataset at a high and at a low correlation level, rank-normal transformed here
with a transformer fitted on the training rows only).  Labels and the ground-truth
feature mask come from the Syn mechanism applied to those features, so selection
F1/TPR/FDR are measurable on real feature structure.  Rows are subsampled without
replacement per seed (train rows and validation rows are disjoint).

Methods (same training loop, only the training data differs):
  fixed          train on the real rows                          (baseline)
  indep          train on i.i.d. N(0,I) rows with true labels    (oracle reference: what
                 is achievable without correlation; evaluated on the SAME real rows)
  distill        real rows + shrunk-Gaussian inputs labelled by a teacher (deployable)
  distill_oracle same synthetic inputs, labelled by the TRUE P(y|x)  (diagnostic only)
  group          GROUP-LEVEL Hide&Seek: columns are clustered by |corr| (label-free, from
                 the training rows); the selector emits one mask value per group, so
                 correlated substitutes are shown/hidden together, and a hidden group is
                 replaced JOINTLY by the block of another random training row (within-group
                 dependence is kept, only between-group dependence is broken).  With
                 singleton groups it reduces to the plain method.

Every row also carries GROUP-LEVEL metrics (gf1/gtpr/gfdr/gsel) for every method, using
the same groups: a group counts as selected if any of its columns is selected, and as
true if any of its columns is in the ground-truth mask.  Feature-level metrics (f1/...)
are unchanged and are the stricter ones: `group` cannot separate members of a group.

Needs: numpy, scipy, torch, scikit-learn, Data_Generation.py, corr_robust_pilot.py,
group_utils.py (same folder) and real_x_data.npz.

    python real_x_pilot.py --data real_x_data.npz --seeds 0 1 2 3 4 5 6 7 8 9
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
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from Data_Generation import Label_Generation
from corr_robust_pilot import SWITCH_IDX, HideSeek, f1_pct, marginal_draw, mlp, tpr_fdr, zca
from group_utils import make_groups

METHODS = ['fixed', 'indep', 'distill', 'distill_oracle', 'group', 'wh_sel', 'wh_pred', 'wh_both']
WHITEN = ('wh_sel', 'wh_pred', 'wh_both')


class GroupHideSeek(torch.nn.Module):
    """Hide&Seek whose selector outputs ONE mask value per feature group."""

    def __init__(self, d, groups, hidden=32, layers=2):
        super().__init__()
        self.hide = mlp(d, hidden, len(groups), layers)
        self.seek = mlp(d, hidden, 2, layers)
        M = torch.zeros(len(groups), d)
        for g, cols in enumerate(groups):
            M[g, cols] = 1.0
        self.register_buffer('M', M)

    def mask(self, x):
        return torch.sigmoid(self.hide(x)) @ self.M  # (n, G) @ (G, d) -> per-feature mask

    def forward(self, x, repl):
        m = self.mask(x)
        return self.seek(m * x + (1 - m) * repl), m


def group_draw(x, groups, gen):
    """Replace each column group JOINTLY by the same group's block from a random row of x."""
    n = x.shape[0]
    out = x.clone()
    for cols in groups:
        idx = torch.randint(n, (n,), device=x.device, generator=gen)
        out[:, cols] = x[idx][:, cols]
    return out


def make_split(x_raw, syn, seed, args):
    rng = np.random.RandomState(1000 + seed)
    idx = rng.permutation(len(x_raw))
    tr, va = idx[:args.train_n], idx[args.train_n:args.train_n + args.val_n]
    xtr, xva = x_raw[tr], x_raw[va]
    np.random.seed(seed * 7919 + 11)
    ytr = Label_Generation(xtr, syn)[0].argmax(1)
    np.random.seed(seed * 7919 + 12)
    yva, _, gva = Label_Generation(xva, syn)
    return xtr, ytr, xva, yva.argmax(1), gva


def fit(tx, soft_t, sizes, seed, args, device, row_w=None, groups=None, whiten=None):
    bounds = np.cumsum([0] + list(sizes))
    torch.manual_seed(seed)
    if whiten is not None:  # whitening ablation: W from the training rows, same init seed as `fixed`
        W = zca(tx.double(), args.whiten_eps).float()
        model = HideSeek(tx.shape[1], W=W, whiten_sel=whiten in ('wh_sel', 'wh_both'),
                         whiten_pred=whiten in ('wh_pred', 'wh_both')).to(device)
    else:
        model = (HideSeek(tx.shape[1]) if groups is None else GroupHideSeek(tx.shape[1], groups)).to(device)
    draw = marginal_draw if groups is None else (lambda x, g: group_draw(x, groups, g))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator(device=device)
    for epoch in range(args.epochs):
        gen.manual_seed(seed * 100003 + epoch)
        repl = torch.cat([draw(tx[a:b], gen) for a, b in zip(bounds[:-1], bounds[1:])])
        opt.zero_grad()
        logits, mask = model(tx, repl)
        ce = -(soft_t * F.log_softmax(logits, 1)).sum(1)
        ce = ce.mean() if row_w is None else (ce * row_w).sum() / row_w.sum()
        loss = ce + args.lmbda * (epoch / args.epochs) ** 2 * mask.mean()
        if not torch.isfinite(loss):
            raise RuntimeError('non-finite loss')
        loss.backward(); opt.step()
    return model.eval()


def train_method(method, xtr, ytr, syn, seed, args, device, groups=None):
    n, d = xtr.shape
    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    onehot = lambda y: F.one_hot(torch.as_tensor(y, dtype=torch.long, device=device), 2).float()  # noqa: E731
    info = {}
    if method == 'fixed':
        return fit(T(xtr), onehot(ytr), [n], seed, args, device), info
    if method == 'group':
        return fit(T(xtr), onehot(ytr), [n], seed, args, device, groups=groups), info
    if method in WHITEN:
        return fit(T(xtr), onehot(ytr), [n], seed, args, device, whiten=method), info
    if method == 'indep':
        rs = np.random.RandomState(args.seed_base + 5 + seed)
        z = rs.randn(n, d)
        np.random.seed(seed * 7919 + 13)
        zy = Label_Generation(z, syn)[0].argmax(1)
        return fit(T(z), onehot(zy), [n], seed, args, device), info
    # distill / distill_oracle
    tx = T(xtr)
    if args.gate_corr is not None:  # label-free rule: only decorrelate when the data is correlated
        off = np.abs(np.corrcoef(xtr, rowvar=False)[np.triu_indices(d, 1)])
        info['mean_abs_corr'] = float(off.mean())
        if off.mean() < args.gate_corr:
            info['gated_off'] = 1
            return fit(tx, onehot(ytr), [n], seed, args, device), info
    ty = torch.as_tensor(ytr, dtype=torch.long, device=device)
    teachers = []
    for k in range(max(1, args.teacher_ensemble)):  # k = 0 reproduces the single-teacher runs
        torch.manual_seed(seed + 999 + 1000 * k)
        teacher = mlp(d, 64, 2, 2).to(device)
        topt = torch.optim.Adam(teacher.parameters(), lr=1e-3)
        for _ in range(args.teacher_epochs):
            topt.zero_grad(); F.cross_entropy(teacher(tx), ty).backward(); topt.step()
        teachers.append(teacher)
    S = np.cov(xtr, rowvar=False)
    per = args.distill_n // len(args.distill_betas)
    chunks, true_p1 = [], []
    for j, b in enumerate(args.distill_betas):
        L = np.linalg.cholesky((1 - b) * np.eye(d) + b * S)
        z = np.random.RandomState(args.seed_base + 777 + 100 * seed + j).randn(per, d) @ L.T
        z = np.clip(z, -5.0, 5.0)  # exp(-X) terms of the Syn mechanism overflow beyond ~|6.5|
        chunks.append(z)
        true_p1.append(Label_Generation(z, syn)[1][:, 1])
    syn_t = T(np.concatenate(chunks))
    with torch.no_grad():
        p_teacher = torch.stack([torch.softmax(t(syn_t), 1) for t in teachers]).mean(0)
    tp1 = np.concatenate(true_p1)
    info['teacher_mae'] = float(np.abs(p_teacher[:, 1].cpu().numpy() - tp1).mean())
    if method == 'distill_oracle':
        t1 = T(tp1)
        p_syn = torch.stack([1 - t1, t1], 1)
    else:
        p_syn = p_teacher
        if args.syn_temp != 1.0:  # T > 1 softens the teacher's labels toward 0.5
            p_syn = p_syn.clamp_min(1e-6) ** (1.0 / args.syn_temp)
            p_syn = p_syn / p_syn.sum(1, keepdim=True)
    soft = torch.cat([onehot(ytr), p_syn])
    row_w = None
    if args.syn_weight != 1.0:  # down-weight the (noisy) synthetic rows in the loss
        row_w = torch.cat([torch.ones(n, device=device), torch.full((len(syn_t),), args.syn_weight, device=device)])
    return fit(torch.cat([tx, syn_t]), soft, [n] + [per] * len(args.distill_betas), seed, args, device,
               row_w=row_w), info


@torch.no_grad()
def evaluate(model, pool, xva, yva, gva, seed, args, device, groups=None, group_model=False):
    vx = torch.as_tensor(xva, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device)
    aucs, accs = [], []
    for k in range(args.draws):
        gen.manual_seed(160000 + seed * args.draws + k)
        if group_model:  # same joint replacement the model was trained with
            repl = torch.empty_like(vx)
            for cols in groups:
                gi = torch.randint(len(pool), (len(vx),), device=device, generator=gen)
                repl[:, cols] = pool[gi][:, cols]
        else:
            idx = torch.randint(len(pool), (len(vx), vx.shape[1]), device=device, generator=gen)
            repl = pool.gather(0, idx)
        logits, mask = model(vx, repl)
        accs.append(float((logits.argmax(1).cpu().numpy() == np.asarray(yva)).mean()) * 100)  # accuracy of the seek net on masked input (%)
        if len(set(yva.tolist())) == 2:
            aucs.append(roc_auc_score(yva, torch.softmax(logits, 1)[:, 1].cpu().numpy()))
    binary = (mask.cpu().numpy() > .5).astype(float)
    tpr, fdr = tpr_fdr(binary, gva)
    out = dict(f1=float(f1_pct(binary, gva)), tpr=float(tpr), fdr=float(fdr), selected=float(binary.mean()),
               auc=float(np.mean(aucs)) if aucs else float('nan'), acc=float(np.mean(accs)),
               switch_acc=float((binary[:, SWITCH_IDX] == gva[:, SWITCH_IDX]).mean()))
    if groups is not None:  # group-level view: selected / true if ANY member is
        gp = np.stack([binary[:, c].max(1) for c in groups], 1)
        gt = np.stack([gva[:, c].max(1) for c in groups], 1)
        gtpr, gfdr = tpr_fdr(gp, gt)
        out.update(gf1=float(f1_pct(gp, gt)), gtpr=float(gtpr), gfdr=float(gfdr), gsel=float(gp.mean()),
                   n_groups=len(groups))
    return out


def summarise(rows, meta):
    by = defaultdict(list)
    for r in rows:
        by[(r['key'], r['syn'], r['method'])].append(r)
    hdr = (f"{'dataset__corr':20} {'mc':>5} {'syn':5} {'method':14} {'n':>2} {'F1 mean±std':>13} {'worst':>6} "
           f"{'TPR':>5} {'FDR':>5} {'sel':>5} {'switch':>6} {'AUC':>5} {'ACC':>6} | dF1 vs fixed  wins | {'G':>2} {'gF1':>6} "
           f"dgF1 vs fixed  wins")
    lines, out = [hdr], []
    order = {m: i for i, m in enumerate(METHODS)}
    for (key, syn, m), rs in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1], order[kv[0][2]])):
        rs = sorted(rs, key=lambda r: r['seed'])
        f1 = np.array([r['f1'] for r in rs])
        extra = gextra = ''
        d = w = gd = gw = None
        gf1 = np.array([r['gf1'] for r in rs])
        if m != 'fixed' and (key, syn, 'fixed') in by:
            base = {r['seed']: r['f1'] for r in by[(key, syn, 'fixed')]}
            diff = np.array([r['f1'] - base[r['seed']] for r in rs if r['seed'] in base])
            d, w = float(diff.mean()), f'{int((diff > 0).sum())}/{len(diff)}'
            extra = f'{d:+7.2f}  {w}'
            gbase = {r['seed']: r['gf1'] for r in by[(key, syn, 'fixed')]}
            gdiff = np.array([r['gf1'] - gbase[r['seed']] for r in rs if r['seed'] in gbase])
            gd, gw = float(gdiff.mean()), f'{int((gdiff > 0).sum())}/{len(gdiff)}'
            gextra = f'{gd:+7.2f}  {gw}'
        mean = lambda k: float(np.nanmean([r[k] for r in rs]))  # noqa: E731
        row = dict(key=key, syn=syn, method=m, n_seeds=len(rs), mean_abs_corr=meta[key]['mean_abs_corr'],
                   f1_mean=float(f1.mean()), f1_std=float(f1.std()), f1_worst=float(f1.min()),
                   tpr=mean('tpr'), fdr=mean('fdr'), selected=mean('selected'), switch_acc=mean('switch_acc'),
                   auc=mean('auc'), acc=mean('acc'), delta_f1_vs_fixed=d, wins_vs_fixed=w, n_groups=mean('n_groups'),
                   gf1_mean=float(gf1.mean()), gf1_worst=float(gf1.min()), delta_gf1_vs_fixed=gd, gwins_vs_fixed=gw)
        out.append(row)
        lines.append(f"{key:20} {meta[key]['mean_abs_corr']:5.2f} {syn:5} {m:14} {len(rs):>2} "
                     f"{f1.mean():6.2f}±{f1.std():5.2f} {f1.min():6.2f} {row['tpr']:5.1f} {row['fdr']:5.1f} "
                     f"{row['selected']:5.3f} {row['switch_acc']:6.3f} {row['auc']:5.3f} {row['acc']:6.2f} | {extra:14s} | "
                     f"{row['n_groups']:2.0f} {gf1.mean():6.2f} {gextra}")
    return out, '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path(__file__).resolve().parent / 'real_x_data.npz')
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--keys', nargs='+', default=None, help='dataset__high|low entries (default: all)')
    p.add_argument('--syn', nargs='+', default=['Syn5', 'Syn6'], choices=['Syn4', 'Syn5', 'Syn6'])
    p.add_argument('--seeds', nargs='+', type=int, default=list(range(10)))
    p.add_argument('--methods', nargs='+', default=METHODS, choices=METHODS)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--train-n', type=int, default=8000)
    p.add_argument('--val-n', type=int, default=4000)
    p.add_argument('--draws', type=int, default=3)
    p.add_argument('--lmbda', type=float, default=.3)
    p.add_argument('--distill-betas', nargs='+', type=float, default=[0., .33, .66])
    p.add_argument('--distill-n', type=int, default=None, help='synthetic rows (default: train-n)')
    p.add_argument('--teacher-epochs', type=int, default=300)
    p.add_argument('--teacher-ensemble', type=int, default=1, help='teachers averaged for the labels')
    p.add_argument('--syn-weight', type=float, default=1.0, help='loss weight of synthetic rows (real rows = 1)')
    p.add_argument('--syn-temp', type=float, default=1.0, help='soften teacher labels: p^(1/T), T>1 -> softer')
    p.add_argument('--gate-corr', type=float, default=None,
                   help='distill only when mean |corr| of the training features >= this; else plain fixed')
    p.add_argument('--whiten-eps', type=float, default=1e-3, help='ridge on eigenvalues for wh_* methods')
    p.add_argument('--group-thr', type=float, default=0.7, help='|corr| level at which columns are grouped')
    p.add_argument('--min-groups', type=int, default=4, help='raise the threshold until at least this many groups')
    p.add_argument('--seed-base', type=int, default=151000)
    args = p.parse_args()
    args.distill_n = args.distill_n or args.train_n
    z = np.load(args.data, allow_pickle=False)
    meta = json.loads(str(z['__meta__']))
    keys = args.keys or sorted(meta)
    for k in keys:
        if k not in meta:
            p.error(f'unknown key {k}; available: {sorted(meta)}')
        if len(z[k]) < args.train_n + args.val_n:
            p.error(f'{k} has only {len(z[k])} rows; lower --train-n/--val-n')
    out = args.output or Path(f'real_x_{time.strftime("%Y%m%d_%H%M%S")}')
    out.mkdir(parents=True, exist_ok=False)
    cfg = vars(args).copy(); cfg.update(output=str(out), data=str(args.data), meta=meta)
    (out / 'config.json').write_text(json.dumps(cfg, indent=2, default=str), encoding='utf-8')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    total = len(keys) * len(args.syn) * len(args.seeds) * len(args.methods)
    print(f'device={device} out={out} runs={total}', flush=True)
    rows, done = [], 0
    with (out / 'metrics.jsonl').open('x', encoding='utf-8') as fh:
        for key in keys:
            x_raw = z[key].astype(np.float64)
            for syn in args.syn:
                for seed in args.seeds:
                    xtr, ytr, xva, yva, gva = make_split(x_raw, syn, seed, args)
                    pool = torch.as_tensor(xtr, dtype=torch.float32, device=device)
                    groups, thr_used = make_groups(xtr, args.group_thr, args.min_groups)  # label-free
                    for method in args.methods:
                        done += 1
                        t0 = time.perf_counter()
                        model, info = train_method(method, xtr, ytr, syn, seed, args, device, groups=groups)
                        m = evaluate(model, pool, xva, yva, gva, seed, args, device, groups=groups,
                                     group_model=(method == 'group'))
                        row = dict(key=key, syn=syn, seed=seed, method=method, class1=float(yva.mean()),
                                   truth_size=float(gva.sum(1).mean()), seconds=time.perf_counter() - t0,
                                   group_thr_used=thr_used, groups=groups, **info, **m)
                        rows.append(row); fh.write(json.dumps(row) + '\n'); fh.flush()
                        print(f'[{done}/{total}] {key} {syn} seed={seed} {method:14s} F1={m["f1"]:.1f} '
                              f'gF1={m["gf1"]:.1f} (G={m["n_groups"]}) sel={m["selected"]:.3f} '
                              f'switch={m["switch_acc"]:.2f}', flush=True)
    summary, table = summarise(rows, meta)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (out / 'summary.txt').write_text(table, encoding='utf-8')
    print('\n' + table)
    print(f'\nSaved to {out}/ (metrics.jsonl, summary.json, summary.txt).')


if __name__ == '__main__':
    main()
