"""Exploratory paired validation: original VIBMask and Hide&Seek on same data.

External VIBMask reference source and its config are used unchanged. The saved
VIBMask configs were tuned on that project's own synthetic distributions; this
is a transfer pilot, not a reproduction of their paper or a fully tuned contest.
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


def commit_for(path):
    try:
        return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def evaluate(truth, predicted_mask, labels, probs):
    mask = (predicted_mask > .5).astype(float)
    tpr, fdr, _, _ = performance_metric(mask, truth)
    return dict(f1_pct=float(compute_f1(mask, truth)), tpr_pct=float(tpr),
                fdr_pct=float(fdr), selected_fraction=float(mask.mean()),
                switch_accuracy=float((mask[:, 10] == truth[:, 10]).mean()),
                auc=float(roc_auc_score(labels, probs[:, 1])),
                pr_auc=float(average_precision_score(labels, probs[:, 1])),
                accuracy=float(accuracy_score(labels, probs.argmax(axis=1))),
                cross_entropy=float(log_loss(labels, probs, labels=[0, 1])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vibmask-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', default=['Syn4', 'Syn5', 'Syn6'],
                   choices=['Syn4', 'Syn5', 'Syn6'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--train-n', type=int, default=10000)
    p.add_argument('--validation-n', type=int, default=10000)
    p.add_argument('--data-seed-base', type=int, default=95000)
    p.add_argument('--hide-epochs', type=int, default=500)
    p.add_argument('--hide-lambda', type=float, default=.3)
    p.add_argument('--vib-max-iters', type=int, default=None,
                   help='Override author configuration for smoke tests only.')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--hide-draws', type=int, default=5)
    p.add_argument('--methods', nargs='+', choices=['hide_and_seek', 'vibmask'],
                   default=['hide_and_seek', 'vibmask'])
    p.add_argument('--vib-weight-scale', type=float, default=1.0,
                   help='Multiply author beta and gamma by this positive scale.')
    args = p.parse_args()
    if args.train_n < 20 or args.validation_n < 20 or args.hide_epochs < 1 or args.hide_draws < 1:
        p.error('dataset sizes must be at least 20; epochs and draws must be positive')
    if args.vib_max_iters is not None and args.vib_max_iters < 1:
        p.error('vib-max-iters must be positive')
    if not np.isfinite(args.vib_weight_scale) or args.vib_weight_scale <= 0:
        p.error('vib-weight-scale must be finite and positive')
    if any(len(set(xs)) != len(xs) for xs in (args.datasets, args.seeds, args.methods)):
        p.error('datasets, seeds and methods must be unique')
    vib_path = args.vibmask_dir.resolve()
    if not (vib_path / 'vibmask' / '__init__.py').is_file():
        p.error('vibmask-dir must point to the VIBMask repository root')
    sys.path.insert(0, str(vib_path))
    from vibmask import TrainConfig, predict_with_masks, train_vibmask

    device = torch.device(args.device)
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA requested but unavailable')
    # Hide&Seek otherwise chooses CUDA at import time, ignoring --device.
    hs_model.DEVICE = device
    args.output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update(output=str(args.output), vibmask_dir=str(vib_path),
                  vibmask_commit=commit_for(vib_path), python=platform.python_version(),
                  numpy=np.__version__, sklearn=sklearn.__version__, torch=torch.__version__,
                  data='Hide&Seek generator, rho=0, 11 features; validation not test',
                  note='VIBMask author configs are not retuned to this distribution; '
                       'VIBMask internally holds out 10% and computes feature weights '
                       'on the supplied train data before its internal split.')
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    with (args.output / 'metrics.jsonl').open('x', encoding='utf-8') as out:
        for dataset in args.datasets:
            saved = json.loads((vib_path / 'configs' / (dataset.lower() + '.json')).read_text(encoding='utf-8'))
            for seed in args.seeds:
                train_seed = args.data_seed_base + 2 * seed
                x_train, y_train, _ = generate_data(n=args.train_n, data_type=dataset, seed=train_seed)
                x_val, y_val, truth = generate_data(n=args.validation_n, data_type=dataset, seed=train_seed + 1)
                y_train, y_val = y_train.argmax(axis=1), y_val.argmax(axis=1)
                scaler = StandardScaler().fit(x_train)
                x_train = scaler.transform(x_train).astype(np.float32)
                x_val = scaler.transform(x_val).astype(np.float32)
                for method in args.methods:
                    print(f'RUN dataset={dataset} seed={seed} method={method}', flush=True)
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    if method == 'hide_and_seek':
                        model = train_nn(x_train, y_train, lmbda=args.hide_lambda,
                            n_epochs=args.hide_epochs, seed=seed, hide_hidden_dim=32,
                            seek_hidden_dim=32, hide_num_hidden_layers=2,
                            seek_num_hidden_layers=2)['model']
                    else:
                        tc = dict(saved['train_config'])
                        tc.update(seed=seed, device=args.device)
                        tc['beta'] *= args.vib_weight_scale
                        tc['gamma'] *= args.vib_weight_scale
                        tc['sel_hidden'], tc['pred_hidden'] = tuple(tc['sel_hidden']), tuple(tc['pred_hidden'])
                        if args.vib_max_iters is not None:
                            tc['max_iters'] = args.vib_max_iters
                        model, _, history = train_vibmask(x_train, y_train, output_dim=2, config=TrainConfig(**tc))
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    if method == 'hide_and_seek':
                        draws = []
                        for draw in range(args.hide_draws):
                            probs, soft_mask = pred_nn(model, x_val, x_train, seed=99000 + seed * args.hide_draws + draw)
                            draws.append(evaluate(truth, soft_mask, y_val, probs))
                        metrics = {key: float(np.mean([d[key] for d in draws])) for key in draws[0]}
                        extras = {'prediction_mask': 'soft', 'selection_mask': 'soft > 0.5',
                                  'draws': draws}
                    else:
                        hard_prediction = not saved.get('soft_inference', False)
                        pred = predict_with_masks(model, x_val, device=device, hard=hard_prediction)
                        logits = pred['logits'] - pred['logits'].max(axis=1, keepdims=True)
                        probs = np.exp(logits)
                        probs /= probs.sum(axis=1, keepdims=True)
                        metrics = evaluate(truth, pred['hard_mask'], y_val, probs)
                        metrics_soft = evaluate(truth, pred['soft_mask'], y_val, probs)
                        extras = {'prediction_mask': 'majority hard' if hard_prediction else 'soft',
                                  'selection_mask': 'majority hard',
                                  'soft_threshold_f1_pct': metrics_soft['f1_pct'],
                                  'iterations_logged': history.iters, 'author_config': tc,
                                  'author_data_alpha_not_used': saved.get('data_alpha')}
                    row = dict(dataset=dataset, seed=seed, method=method,
                               train_data_seed=train_seed, validation_data_seed=train_seed + 1,
                               train_seconds=elapsed, parameters=sum(q.numel() for q in model.parameters()),
                               **metrics, **extras)
                    out.write(json.dumps(row) + '\n')
                    out.flush()
                    print('RESULT ' + json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
