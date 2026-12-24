"""Evaluate Hide&Seek feature selection under correlation distribution shift.

Each trained model sees one fixed training correlation rho_train and is then
evaluated on independent validation draws at every rho_eval.  Feature-label
mechanisms and dimensionality stay unchanged, so differences measure the
effect of covariance shift rather than a different ground-truth task.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths  # noqa: E402,F401
import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from Data_Generation import generate_data
from hide_and_seek.model import pred_nn, train_nn
from tools import compute_f1, performance_metric


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', default=['Syn5', 'Syn6'],
                   choices=['Syn1', 'Syn2', 'Syn3', 'Syn4', 'Syn5', 'Syn6'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--train-rhos', nargs='+', type=float, default=[0., .9])
    p.add_argument('--eval-rhos', nargs='+', type=float, default=[0., .9])
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--train-n', type=int, default=10000)
    p.add_argument('--validation-n', type=int, default=10000)
    p.add_argument('--lmbda', type=float, default=.3)
    p.add_argument('--perturbation-method', default='draw_marginal',
                   choices=['draw_marginal', 'conditional_rf', 'knock_off'])
    p.add_argument('--hide-hidden-dim', type=int, default=32)
    p.add_argument('--seek-hidden-dim', type=int, default=32)
    p.add_argument('--data-seed-base', type=int, default=101000)
    args = p.parse_args()
    if args.epochs < 1 or min(args.train_n, args.validation_n) < 2:
        p.error('epochs must be positive and sample sizes at least two')
    if any(not 0 <= rho < 1 for rho in args.train_rhos + args.eval_rhos):
        p.error('all rho values must be in [0, 1)')
    if len(set(args.seeds)) != len(args.seeds):
        p.error('seeds must be unique')
    args.output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy(); config['output'] = str(args.output)
    config.update(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                  sklearn=sklearn.__version__,
                  protocol='fixed task mechanism; scaler fitted only on each training domain; held-out validation')
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')

    total_train = len(args.datasets) * len(args.seeds) * len(args.train_rhos)
    total_eval = total_train * len(args.eval_rhos)
    train_count = eval_count = 0
    with (args.output / 'metrics.jsonl').open('x', encoding='utf-8') as out:
        for ds_i, dataset in enumerate(args.datasets):
            for seed in args.seeds:
                for rho_i, rho_train in enumerate(args.train_rhos):
                    # Reuse the same random seed across rhos; covariance is the intended change.
                    train_seed = args.data_seed_base + 100 * ds_i + 10 * seed
                    x_train, y_train, _ = generate_data(args.train_n, dataset, train_seed, rho=rho_train)
                    scaler = StandardScaler().fit(x_train)
                    x_train = scaler.transform(x_train)
                    train_count += 1
                    print(f'TRAIN {train_count}/{total_train} dataset={dataset} seed={seed} rho_train={rho_train}', flush=True)
                    if torch.cuda.is_available(): torch.cuda.synchronize()
                    started = time.perf_counter()
                    trained = train_nn(x_train, y_train.argmax(1), lmbda=args.lmbda,
                        n_epochs=args.epochs, hide_hidden_dim=args.hide_hidden_dim,
                        seek_hidden_dim=args.seek_hidden_dim, seed=seed,
                        perturbation_method=args.perturbation_method)
                    if torch.cuda.is_available(): torch.cuda.synchronize()
                    train_seconds = time.perf_counter() - started
                    for eval_i, rho_eval in enumerate(args.eval_rhos):
                        eval_seed = train_seed + 1 + 1000 * eval_i
                        x_eval, y_eval, truth = generate_data(args.validation_n, dataset, eval_seed, rho=rho_eval)
                        x_eval = scaler.transform(x_eval)
                        probs, soft_mask = pred_nn(trained['model'], x_eval, x_train,
                            seed=130000 + 1000 * eval_i + seed)
                        binary = (soft_mask > .5).astype(float)
                        tpr, fdr, _, _ = performance_metric(binary, truth)
                        row = dict(dataset=dataset, seed=seed, rho_train=rho_train, rho_eval=rho_eval,
                            perturbation_method=args.perturbation_method,
                            train_data_seed=train_seed, eval_data_seed=eval_seed,
                            f1_pct=float(compute_f1(binary, truth)), tpr_pct=float(tpr), fdr_pct=float(fdr),
                            selected_fraction=float(binary.mean()), train_seconds=train_seconds,
                            roc_auc=float(roc_auc_score(y_eval.argmax(1), probs[:, 1])),
                            pr_auc=float(average_precision_score(y_eval.argmax(1), probs[:, 1])),
                            ce=float(log_loss(y_eval.argmax(1), probs, labels=[0, 1])))
                        if dataset in ('Syn4', 'Syn5', 'Syn6'):
                            row['switch_accuracy'] = float((binary[:, 10] == truth[:, 10]).mean())
                        eval_count += 1
                        out.write(json.dumps(row) + '\n'); out.flush()
                        print(f'EVAL {eval_count}/{total_eval} RESULT ' + json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
