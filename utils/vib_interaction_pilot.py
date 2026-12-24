"""Exploratory VIBMask ablation with pairwise conditional-information weights.

The interaction score is a proposed heuristic, not the VIBMask variational
bound. Training, weight estimation and validation are restricted to separate
roles as documented in output metadata. A VIBMask reference checkout is required.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths  # noqa: E402,F401
import numpy as np
import sklearn
import torch
from sklearn.metrics import accuracy_score, average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from Data_Generation import generate_data
import hide_and_seek.model as hs_model
from hide_and_seek.model import pred_nn, train_nn
from tools import compute_f1, performance_metric


def cmi_discrete(x, y, z):
    """Plug-in I(X;Y|Z) in nats; X/Z use five bins, Y is binary."""
    counts = np.bincount((x * 5 + z) * 2 + y, minlength=50).reshape(5, 5, 2).astype(float)
    positive = counts > 0
    nxz = counts.sum(axis=2, keepdims=True)
    nzy = counts.sum(axis=0, keepdims=True)
    nz = counts.sum(axis=(0, 2), keepdims=True)
    ratio = np.divide(counts * nz, nxz * nzy, out=np.ones_like(counts), where=(nxz * nzy) > 0)
    return float(np.sum((counts[positive] / len(y)) * np.log(ratio[positive])))


def interaction_extras(x, y, discretise, entropy, original_weights, beta, gamma, permutations, seed):
    bins = np.stack([discretise(x[:, j]) for j in range(x.shape[1])], axis=1)
    d = bins.shape[1]
    def maxima(labels):
        result = np.zeros(d)
        for i in range(d):
            result[i] = max(cmi_discrete(bins[:, i], labels, bins[:, j])
                            for j in range(d) if i != j)
        return result
    observed = maxima(y)
    rng = np.random.default_rng(seed)
    null = np.stack([maxima(rng.permutation(y)) for _ in range(permutations)])
    adjusted = np.maximum(observed - null.mean(axis=0), 0.)
    entropies = np.array([entropy(bins[:, j]) for j in range(d)])
    if gamma == 0:
        return np.zeros(d), observed, adjusted
    marginal_mi = (beta * entropies - original_weights) / gamma
    extra = np.maximum(adjusted - marginal_mi, 0.)
    return extra, observed, adjusted


def evaluate(truth, mask, y, probabilities):
    binary = (mask > .5).astype(float)
    tpr, fdr, _, _ = performance_metric(binary, truth)
    return dict(f1_pct=float(compute_f1(binary, truth)), tpr_pct=float(tpr), fdr_pct=float(fdr),
        switch_accuracy=float((binary[:, 10] == truth[:, 10]).mean()),
        selected_fraction=float(binary.mean()), auc=float(roc_auc_score(y, probabilities[:, 1])),
        pr_auc=float(average_precision_score(y, probabilities[:, 1])),
        accuracy=float(accuracy_score(y, probabilities.argmax(axis=1))),
        cross_entropy=float(log_loss(y, probabilities, labels=[0, 1])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vibmask-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', default=['Syn4', 'Syn5', 'Syn6'],
                   choices=['Syn4', 'Syn5', 'Syn6'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--train-n', type=int, default=10000)
    p.add_argument('--validation-n', type=int, default=10000)
    p.add_argument('--data-seed-base', type=int, default=115000)
    p.add_argument('--hide-epochs', type=int, default=500)
    p.add_argument('--hide-lambda', type=float, default=.3)
    p.add_argument('--vib-max-iters', type=int, default=None, help='Smoke test override')
    p.add_argument('--permutations', type=int, default=10)
    p.add_argument('--interaction-strength', type=float, default=1.)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--draws', type=int, default=5)
    p.add_argument('--methods', nargs='+',
                   choices=['hide_and_seek', 'vib_train_only', 'vib_interaction'],
                   default=['hide_and_seek', 'vib_train_only', 'vib_interaction'])
    args = p.parse_args()
    if min(args.train_n, args.validation_n) < 100 or min(args.permutations, args.draws, args.hide_epochs) < 1:
        p.error('dataset sizes must be at least 100; iterations and permutations must be positive')
    if args.interaction_strength < 0 or not np.isfinite(args.interaction_strength):
        p.error('interaction-strength must be finite and nonnegative')
    if args.vib_max_iters is not None and args.vib_max_iters < 1:
        p.error('vib-max-iters must be positive')
    if any(len(set(v)) != len(v) for v in (args.datasets, args.seeds, args.methods)):
        p.error('datasets, seeds and methods must be unique')
    # Exact, balanced XOR: I(X;Y|Z)=ln(2); an independent label has zero CMI.
    check_x = np.array([0, 0, 1, 1], dtype=int)
    check_z = np.array([0, 1, 0, 1], dtype=int)
    check_y = check_x ^ check_z
    if not np.isclose(cmi_discrete(check_x, check_y, check_z), np.log(2), atol=1e-12):
        raise AssertionError('Conditional-MI XOR check failed')
    if not np.isclose(cmi_discrete(check_x, np.zeros(4, dtype=int), check_z), 0., atol=1e-12):
        raise AssertionError('Conditional-MI constant-label check failed')
    print('Conditional-MI checks passed', flush=True)
    root = args.vibmask_dir.resolve()
    if not (root / 'vibmask' / '__init__.py').is_file():
        p.error('vibmask-dir must point to the reference checkout')
    sys.path.insert(0, str(root))
    import vibmask.train as vib_train
    from vibmask.loss import _discretise, _entropy
    from vibmask import TrainConfig, train_vibmask, predict_with_masks
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA requested but unavailable')
    hs_model.DEVICE = device
    try:
        commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    args.output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update(output=str(args.output), vibmask_dir=str(root), vibmask_commit=commit,
        python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
        torch=torch.__version__, eval_role='exploratory external validation, not final test',
        weight_fit='train-only VIB internal split for both VIB variants; scaling fitted on full training inputs',
        interaction='max pairwise binned conditional MI minus mean permutation-null max, '
                    'relative to marginal MI; heuristic, no VIB theoretical guarantee')
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    original_weights_fn = vib_train.compute_feature_weights
    with (args.output / 'metrics.jsonl').open('x', encoding='utf-8') as out:
        for dataset in args.datasets:
            saved = json.loads((root / 'configs' / (dataset.lower() + '.json')).read_text(encoding='utf-8'))
            for seed in args.seeds:
                data_seed = args.data_seed_base + 2 * seed
                train_x, train_y, _ = generate_data(n=args.train_n, data_type=dataset, seed=data_seed)
                val_x, val_y, truth = generate_data(n=args.validation_n, data_type=dataset, seed=data_seed + 1)
                train_y, val_y = train_y.argmax(axis=1), val_y.argmax(axis=1)
                scaler = StandardScaler().fit(train_x)
                train_x = scaler.transform(train_x).astype(np.float32)
                val_x = scaler.transform(val_x).astype(np.float32)
                tc = dict(saved['train_config'])
                tc.update(seed=seed, device=args.device)
                tc['sel_hidden'], tc['pred_hidden'] = tuple(tc['sel_hidden']), tuple(tc['pred_hidden'])
                if args.vib_max_iters is not None:
                    tc['max_iters'] = args.vib_max_iters
                if tc.get('gamma_anneal_to') is not None:
                    raise ValueError('gamma_anneal_to is not supported in this controlled pilot')
                n_val = max(1, int(round(len(train_x) * tc['val_fraction'])))
                inner_train = np.random.default_rng(seed).permutation(len(train_x))[n_val:]
                if len(inner_train) < 100:
                    raise ValueError('inner VIB training split must have at least 100 samples')
                for method in args.methods:
                    print(f'RUN dataset={dataset} seed={seed} method={method}', flush=True)
                    probe = {}
                    def controlled_weights(x, y, beta=1., gamma=1., n_bins=5):
                        fit_x, fit_y = x[inner_train], y[inner_train]
                        weights = original_weights_fn(fit_x, fit_y, beta=beta, gamma=gamma, n_bins=n_bins)
                        if method == 'vib_interaction':
                            extra, observed, adjusted = interaction_extras(
                                fit_x, fit_y, _discretise, _entropy, weights, beta, gamma,
                                args.permutations, 30000 + seed)
                            probe.update(extra=extra.tolist(), observed_max_cmi=observed.tolist(),
                                         null_corrected_max_cmi=adjusted.tolist())
                            weights = weights - args.interaction_strength * gamma * extra
                        probe['weight_fit_n'] = int(len(fit_y))
                        probe['weights'] = weights.tolist()
                        return weights
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    if method == 'hide_and_seek':
                        model = train_nn(train_x, train_y, lmbda=args.hide_lambda, n_epochs=args.hide_epochs,
                            seed=seed, hide_hidden_dim=32, seek_hidden_dim=32,
                            hide_num_hidden_layers=2, seek_num_hidden_layers=2)['model']
                    else:
                        vib_train.compute_feature_weights = controlled_weights
                        try:
                            model, _, history = train_vibmask(train_x, train_y, output_dim=2, config=TrainConfig(**tc))
                        finally:
                            vib_train.compute_feature_weights = original_weights_fn
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    seconds = time.perf_counter() - start
                    if method == 'hide_and_seek':
                        per_draw = []
                        for draw in range(args.draws):
                            probs, mask = pred_nn(model, val_x, train_x, seed=99000 + seed * args.draws + draw)
                            per_draw.append(evaluate(truth, mask, val_y, probs))
                        metrics = {k: float(np.mean([v[k] for v in per_draw])) for k in per_draw[0]}
                        extras = {'prediction_mask': 'soft', 'selection_mask': 'soft > 0.5', 'draws': per_draw}
                    else:
                        hard = not saved.get('soft_inference', False)
                        pred = predict_with_masks(model, val_x, device=device, hard=hard)
                        logits = pred['logits'] - pred['logits'].max(axis=1, keepdims=True)
                        probs = np.exp(logits)
                        probs /= probs.sum(axis=1, keepdims=True)
                        metrics = evaluate(truth, pred['hard_mask'], val_y, probs)
                        extras = {'prediction_mask': 'majority hard' if hard else 'soft',
                            'selection_mask': 'majority hard', 'iterations_logged': history.iters,
                            'weight_probe': probe, 'author_config': tc}
                    row = dict(dataset=dataset, seed=seed, method=method, train_data_seed=data_seed,
                        validation_data_seed=data_seed + 1, train_seconds=seconds,
                        parameters=sum(q.numel() for q in model.parameters()), **metrics, **extras)
                    out.write(json.dumps(row) + '\n')
                    out.flush()
                    print('RESULT ' + json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
