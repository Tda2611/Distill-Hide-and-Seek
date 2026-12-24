"""Audit Hide&Seek explanation uncertainty without changing its training loss.

Models are trained with different *model* seeds on exactly the same correlated
training data and evaluated on one fixed held-out set.  The result is an
uncertainty audit, not an ensemble predictor: no consensus mask is fed back
into the predictor and no test labels are used for calibration.
"""
import argparse
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths  # noqa: E402,F401
import numpy as np
import sklearn
import torch
from sklearn.preprocessing import StandardScaler

from Data_Generation import generate_data
from hide_and_seek.model import pred_nn, train_nn
from tools import compute_f1, performance_metric


def selective_summary(frequency, truth, threshold):
    """Confidence audit for positive explanation claims.

    Under correlation, a repeatedly *unselected* feature is not necessarily
    irrelevant: it can be a missed true feature substituted by a correlate.
    Therefore precision/recall of confident positive selections are reported
    separately from entry-wise accuracy of positive/negative declarations.
    """
    positive = frequency >= threshold
    negative = frequency <= 1.0 - threshold
    covered = positive | negative
    selected_n = int(positive.sum())
    selected_tp = int((truth[positive] == 1).sum()) if selected_n else 0
    total_true = int((truth == 1).sum())
    precision = selected_tp / selected_n if selected_n else None
    recall = selected_tp / total_true if total_true else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and precision + recall else None)
    correct = ((positive & (truth == 1)) | (negative & (truth == 0)))
    return {
        'threshold': float(threshold),
        'coverage': float(covered.mean()),
        'selected_fraction_all_entries': float(positive.mean()),
        'positive_claim_fraction': float(positive.mean()),
        'selected_precision': precision,
        'selected_recall': recall,
        'selected_f1': f1,
        'selected_fdr': (1.0 - precision if precision is not None else None),
        'accuracy_on_covered_entries': (float(correct[covered].mean()) if covered.any() else None),
    }


def calibration_summary(frequency, truth):
    """Does seed frequency correspond to the probability a feature is true?"""
    rows = []
    for low, high in zip(np.arange(0, 1, .1), np.arange(.1, 1.1, .1)):
        include_high = high == 1.0
        in_bin = ((frequency >= low) & ((frequency <= high) if include_high else (frequency < high)))
        if in_bin.any():
            rows.append({
                'frequency_range': f'[{low:.1f}, {high:.1f}{"]" if include_high else ")"}',
                'entries': int(in_bin.sum()),
                'mean_selection_frequency': float(frequency[in_bin].mean()),
                'truth_positive_rate': float(truth[in_bin].mean()),
            })
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', default=['Syn5', 'Syn6'],
                   choices=['Syn1', 'Syn2', 'Syn3', 'Syn4', 'Syn5', 'Syn6'])
    p.add_argument('--model-seeds', nargs='+', type=int, default=list(range(10)))
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--train-n', type=int, default=10000)
    p.add_argument('--validation-n', type=int, default=10000)
    p.add_argument('--rho', type=float, default=.9)
    p.add_argument('--lmbda', type=float, default=.3)
    p.add_argument('--hide-hidden-dim', type=int, default=32)
    p.add_argument('--seek-hidden-dim', type=int, default=32)
    p.add_argument('--data-seed', type=int, default=96000,
                   help='Fixed training-data seed; validation uses data_seed+1.')
    args = p.parse_args()
    if not 0 <= args.rho < 1 or args.epochs < 1 or min(args.train_n, args.validation_n) < 2:
        p.error('rho must be in [0,1), epochs positive, and sizes at least two')
    if len(set(args.model_seeds)) != len(args.model_seeds):
        p.error('model-seeds must be unique')
    args.output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config['output'] = str(args.output)
    config.update(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                  sklearn=sklearn.__version__,
                  audit='fixed data + varied model seeds; consensus is diagnostic only, never used for prediction')
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')

    with (args.output / 'runs.jsonl').open('x', encoding='utf-8') as log:
        for dataset_index, dataset in enumerate(args.datasets):
            # Different datasets get a different fixed draw, but every seed within
            # a dataset sees exactly the same train/validation data.
            train_seed = args.data_seed + 2 * dataset_index
            x_train, y_train, _ = generate_data(args.train_n, dataset, train_seed, rho=args.rho)
            x_val, y_val, truth = generate_data(args.validation_n, dataset, train_seed + 1, rho=args.rho)
            scaler = StandardScaler().fit(x_train)
            x_train, x_val = scaler.transform(x_train), scaler.transform(x_val)
            masks, run_rows = [], []
            total = len(args.model_seeds)
            for count, model_seed in enumerate(args.model_seeds, start=1):
                print(f'RUN {count}/{total} dataset={dataset} data_seed={train_seed} model_seed={model_seed}', flush=True)
                trained = train_nn(x_train, y_train.argmax(1), lmbda=args.lmbda,
                    n_epochs=args.epochs, hide_hidden_dim=args.hide_hidden_dim,
                    seek_hidden_dim=args.seek_hidden_dim, seed=model_seed)
                _, soft_mask = pred_nn(trained['model'], x_val, x_train, seed=120000 + model_seed)
                binary = (soft_mask > .5).astype(np.uint8)
                tpr, fdr, _, _ = performance_metric(binary, truth)
                row = dict(dataset=dataset, train_data_seed=train_seed,
                    validation_data_seed=train_seed + 1, model_seed=model_seed,
                    f1_pct=float(compute_f1(binary, truth)), tpr_pct=float(tpr), fdr_pct=float(fdr),
                    selected_fraction=float(binary.mean()))
                if dataset in ('Syn4', 'Syn5', 'Syn6'):
                    row['switch_accuracy'] = float((binary[:, 10] == truth[:, 10]).mean())
                log.write(json.dumps(row) + '\n'); log.flush()
                print('RESULT ' + json.dumps(row), flush=True)
                masks.append(binary); run_rows.append(row)

            mask_stack = np.stack(masks)
            frequency = mask_stack.mean(axis=0)
            entropy = -(frequency * np.log(np.clip(frequency, 1e-8, 1)) +
                        (1 - frequency) * np.log(np.clip(1 - frequency, 1e-8, 1)))
            report = dict(
                dataset=dataset, train_data_seed=train_seed, validation_data_seed=train_seed + 1,
                rho=args.rho, n_models=total,
                seed_f1_mean=float(np.mean([r['f1_pct'] for r in run_rows])),
                seed_f1_std=float(np.std([r['f1_pct'] for r in run_rows], ddof=1)) if total > 1 else 0.,
                uncertain_fraction_frequency_40_60=float(((frequency >= .4) & (frequency <= .6)).mean()),
                mean_binary_entropy_nats=float(entropy.mean()),
                calibration=calibration_summary(frequency, truth),
                selective=[selective_summary(frequency, truth, t) for t in (.5, .6, .7, .8, .9)],
            )
            (args.output / f'{dataset}_uncertainty.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            np.savez_compressed(args.output / f'{dataset}_masks.npz', masks=mask_stack,
                                selection_frequency=frequency, binary_entropy=entropy, truth=truth)
            print('AUDIT ' + json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
