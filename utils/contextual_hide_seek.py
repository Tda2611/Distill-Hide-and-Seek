"""Contextual Hide&Seek proof-of-concept for known context variables.

This is intentionally NOT an unsupervised switch-discovery method.  A user
declares context_idx (X11 for Syn4--Syn6); that context is always available to
the predictor and is excluded from the sparsity penalty.  The model selects
the remaining content variables, optionally conditioning their logits on the
declared context through a hypernetwork.  Content-mask metrics are reported
separately from context availability.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths  # noqa: E402,F401
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from Data_Generation import generate_data
from hide_and_seek.model import net_hide, net_seek
from hide_and_seek.perturbation_methods import perturb_X
from tools import compute_f1, performance_metric


class ContextualHideSeek(nn.Module):
    def __init__(self, d, method, context_idx=10, hidden=32):
        super().__init__()
        if not 0 <= context_idx < d:
            raise ValueError('context_idx out of range')
        self.d, self.method, self.context_idx = d, method, context_idx
        self.content_idx = [j for j in range(d) if j != context_idx]
        if method == 'original':
            self.hide = net_hide(d, hidden, num_hidden_layers=2)
        else:
            p = d - 1
            self.content_hide = net_hide(p, hidden, num_hidden_layers=2)
            if method == 'contextual':
                self.hyper = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, 2 * p))
                # Exact protected-context behavior at initialization.
                nn.init.zeros_(self.hyper[-1].weight); nn.init.zeros_(self.hyper[-1].bias)
        self.seek = net_seek(d, hidden, num_hidden_layers=2, lmbda=None,
                             task='classification', num_classes=2)

    def mask(self, x):
        if self.method == 'original':
            return self.hide(x)
        content = x[:, self.content_idx]
        base = self.content_hide.net[:-1](content)  # logits before sigmoid
        if self.method == 'contextual':
            scale, shift = self.hyper(x[:, self.context_idx:self.context_idx + 1]).chunk(2, dim=1)
            base = base * (1. + .5 * torch.tanh(scale)) + shift
        content_mask = torch.sigmoid(base)
        full = x.new_ones(x.shape)
        full[:, self.content_idx] = content_mask
        return full

    def forward(self, x, replacement):
        mask = self.mask(x)
        return self.seek(x, replacement, mask), mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', default=['Syn6'], choices=['Syn4', 'Syn5', 'Syn6'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--methods', nargs='+', default=['original', 'protected_context', 'contextual'],
                   choices=['original', 'protected_context', 'contextual'])
    p.add_argument('--context-idx', type=int, default=10)
    p.add_argument('--rho', type=float, default=.9)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--train-n', type=int, default=10000)
    p.add_argument('--validation-n', type=int, default=10000)
    p.add_argument('--draws', type=int, default=5)
    p.add_argument('--lambda-value', type=float, default=.3)
    p.add_argument('--instance-budget', type=float, default=None,
                   help='Maximum mean soft content-mask value allowed per sample. '
                        'Used only when --instance-budget-weight is positive.')
    p.add_argument('--instance-budget-weight', type=float, default=0.,
                   help='Weight of the one-sided per-sample mask-budget penalty.')
    p.add_argument('--budget-calibrate-contextual', action='store_true',
                   help='Calibrate a contextual hard-mask threshold on training masks to '
                        'match the Original method\'s train content-selection density. '
                        'This uses no feature ground truth and reports separate budget_* metrics.')
    p.add_argument('--data-seed-base', type=int, default=121000)
    args = p.parse_args()
    if not 0 <= args.rho < 1 or args.epochs < 1 or args.draws < 1:
        p.error('rho must be in [0,1), epochs/draws must be positive')
    if args.instance_budget_weight < 0:
        p.error('instance-budget-weight must be nonnegative')
    if args.instance_budget_weight > 0 and not 0 < args.instance_budget < 1:
        p.error('instance-budget must be in (0, 1) when its weight is positive')
    if args.budget_calibrate_contextual and 'original' not in args.methods:
        p.error('budget-calibrate-contextual requires original in --methods')
    args.output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy(); config['output'] = str(args.output)
    config.update(protocol='known declared context; content metrics exclude context; exploratory validation')
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with (args.output / 'metrics.jsonl').open('x', encoding='utf-8') as out:
        for ds_i, dataset in enumerate(args.datasets):
            for seed in args.seeds:
                data_seed = args.data_seed_base + 2 * (ds_i * len(args.seeds) + seed)
                x_train, y_train, _ = generate_data(args.train_n, dataset, data_seed, rho=args.rho)
                x_val, y_val, truth = generate_data(args.validation_n, dataset, data_seed + 1, rho=args.rho)
                scaler = StandardScaler().fit(x_train); x_train, x_val = scaler.transform(x_train), scaler.transform(x_val)
                tx = torch.as_tensor(x_train, dtype=torch.float32, device=device)
                ty = torch.as_tensor(y_train.argmax(1), dtype=torch.long, device=device)
                vx = torch.as_tensor(x_val, dtype=torch.float32, device=device); y = y_val.argmax(1)
                content_idx = [j for j in range(tx.shape[1]) if j != args.context_idx]
                # Original must run first because it supplies the train-only explanation
                # budget used to calibrate Contextual's hard decision threshold.
                methods = list(args.methods)
                if args.budget_calibrate_contextual:
                    methods = ['original'] + [m for m in methods if m != 'original']
                original_train_content_fraction = None
                for method in methods:
                    print(f'RUN dataset={dataset} seed={seed} method={method} rho={args.rho}', flush=True)
                    torch.manual_seed(seed); model = ContextualHideSeek(tx.shape[1], method, args.context_idx).to(device)
                    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                    if device.type == 'cuda': torch.cuda.synchronize()
                    start = time.perf_counter()
                    for epoch in range(args.epochs):
                        replacement = perturb_X(tx, 'draw_marginal', random_state=seed + epoch, replace=True)
                        optimizer.zero_grad(); logits, mask = model(tx, replacement)
                        content_mask = mask[:, content_idx]
                        sparsity_loss = args.lambda_value * (epoch / args.epochs) ** 2 * content_mask.mean()
                        # Unlike a larger global lambda, this acts only on samples whose
                        # content mask exceeds a declared soft budget. It therefore keeps
                        # sparse examples untouched while discouraging dense false-discovery
                        # masks in the contextual branch.
                        if args.instance_budget_weight > 0:
                            excess = torch.relu(content_mask.mean(dim=1) - args.instance_budget)
                            instance_budget_loss = args.instance_budget_weight * excess.square().mean()
                        else:
                            instance_budget_loss = torch.zeros((), device=device)
                        loss = F.cross_entropy(logits, ty) + sparsity_loss + instance_budget_loss
                        if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
                        loss.backward(); optimizer.step()
                        if epoch % max(1, args.epochs // 5) == 0 or epoch == args.epochs - 1:
                            print(f'epoch={epoch} loss={loss.item():.5f}', flush=True)
                    if device.type == 'cuda': torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start; model.eval(); draws = []
                    with torch.no_grad():
                        for draw in range(args.draws):
                            draw_seed = 160000 + seed * args.draws + draw
                            sampled = perturb_X(tx, 'draw_marginal', random_state=draw_seed, replace=False)
                            ids = np.random.RandomState(draw_seed).randint(len(tx), size=len(vx))
                            probs = torch.softmax(model(vx, sampled[ids])[0], 1).cpu().numpy()
                            draws.append(dict(draw=draw, auc=float(roc_auc_score(y, probs[:, 1])), pr_auc=float(average_precision_score(y, probs[:, 1])), ce=float(log_loss(y, probs, labels=[0, 1])), accuracy=float(accuracy_score(y, probs.argmax(axis=1)))))
                        _, mask = model(vx, sampled[ids])
                        train_mask = model.mask(tx)
                    content_soft = mask[:, content_idx]
                    binary = (mask.cpu().numpy() > .5).astype(float)
                    # Content-only is the primary explanation metric; original full F1 is
                    # retained only for transparent comparison with published protocol.
                    c_truth, c_binary = truth[:, content_idx], binary[:, content_idx]
                    c_tpr, c_fdr, _, _ = performance_metric(c_binary, c_truth)
                    full_tpr, full_fdr, _, _ = performance_metric(binary, truth)
                    if method == 'original':
                        original_train_content_fraction = float(
                            (train_mask[:, content_idx] > .5).float().mean().cpu()
                        )
                    budget_metrics = {}
                    if args.budget_calibrate_contextual and method == 'contextual':
                        if original_train_content_fraction is None:
                            raise RuntimeError('Original budget was unavailable for contextual calibration')
                        train_scores = train_mask[:, content_idx].reshape(-1)
                        # The threshold is fit on train masks only. Quantile calibration
                        # makes Contextual claim the same number of content positions as
                        # Original in expectation, without using feature truth or labels.
                        threshold = torch.quantile(
                            train_scores, 1.0 - original_train_content_fraction
                        )
                        calibrated = binary.copy()
                        calibrated[:, content_idx] = (content_soft > threshold).cpu().numpy().astype(float)
                        bc_truth, bc_binary = truth[:, content_idx], calibrated[:, content_idx]
                        bc_tpr, bc_fdr, _, _ = performance_metric(bc_binary, bc_truth)
                        bf_tpr, bf_fdr, _, _ = performance_metric(calibrated, truth)
                        budget_metrics = dict(
                            budget_reference_train_content_fraction=original_train_content_fraction,
                            budget_calibrated_threshold=float(threshold.cpu()),
                            budget_content_f1_pct=float(compute_f1(bc_binary, bc_truth)),
                            budget_content_tpr_pct=float(bc_tpr),
                            budget_content_fdr_pct=float(bc_fdr),
                            budget_content_selected_fraction=float(bc_binary.mean()),
                            budget_full_f1_pct=float(compute_f1(calibrated, truth)),
                            budget_full_tpr_pct=float(bf_tpr),
                            budget_full_fdr_pct=float(bf_fdr),
                        )
                    row = dict(dataset=dataset, seed=seed, method=method, rho=args.rho,
                        context_idx=args.context_idx, train_data_seed=data_seed, validation_data_seed=data_seed + 1,
                        parameters=sum(v.numel() for v in model.parameters()), train_seconds=elapsed,
                        content_f1_pct=float(compute_f1(c_binary, c_truth)), content_tpr_pct=float(c_tpr), content_fdr_pct=float(c_fdr),
                        content_selected_fraction=float(c_binary.mean()),
                        content_soft_mean=float(content_soft.mean().cpu()),
                        content_soft_size_std=float(content_soft.mean(dim=1).std(unbiased=False).cpu()),
                        content_soft_over_budget_fraction=(
                            None if args.instance_budget is None else
                            float((content_soft.mean(dim=1) > args.instance_budget).float().mean().cpu())
                        ),
                        instance_budget=args.instance_budget,
                        instance_budget_weight=args.instance_budget_weight,
                        full_f1_pct=float(compute_f1(binary, truth)), full_tpr_pct=float(full_tpr), full_fdr_pct=float(full_fdr),
                        context_selected_fraction=float(binary[:, args.context_idx].mean()), draws=draws,
                        **budget_metrics)
                    out.write(json.dumps(row) + '\n'); out.flush(); print('RESULT ' + json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
