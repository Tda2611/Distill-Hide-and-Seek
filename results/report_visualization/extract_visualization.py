"""Extract visualisation data from SAVED results. No model is trained here.

Run from anywhere:  python results/report_visualization/extract_visualization.py

Provenance labels used in every output:
  saved          read directly from an archived result file
  reconstructed  regenerated with numpy from the recorded seed/config
"""
import csv
import io
import json
import pickle
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / 'utils'))
from Data_Generation import generate_data, Label_Generation  # noqa: E402

ARCH = ROOT / 'results' / 'archives'
VAL09 = ROOT / 'results' / 'runs' / 'val_rho09'
FEATS = [f'X{i}' for i in range(1, 12)]
SEEDS_PKL = (0, 1, 2)
N_FIRST = 100


class NumpyOnly(pickle.Unpickler):
    """The archived result dicts only need numpy types; refuse anything else."""
    def find_class(self, module, name):
        if module.split('.')[0] == 'numpy' or (module, name) == ('_codecs', 'encode'):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'blocked {module}.{name}')


def write_csv(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{name}: {len(rows)} rows')


def metrics(mask, truth):
    tp = int((mask & truth).sum())
    fp = int((mask & ~truth).sum())
    fn = int((~mask & truth).sum())
    return dict(TP=tp, FP=fp, FN=fn,
                TPR=tp / (tp + fn) if tp + fn else 0.0,
                FDR=fp / (tp + fp) if tp + fp else 0.0,
                F1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)


# ---------------------------------------------------------------- saved masks
def load_pkl_runs():
    runs = {}
    with zipfile.ZipFile(ARCH / 'hs_reproduction_pkl.zip') as z:
        for name in z.namelist():
            m = re.search(r'/marginal/.*_Syn6_hide_and_seek_.*_l=0\.3_.*_seed=(\d+)_.*rho=0\.9_', name)
            if not m:
                continue
            seed = int(m.group(1))
            d = NumpyOnly(io.BytesIO(z.read(name))).load()
            # run_synthetic_tests / tools.create_data: the test set uses seed + 1
            x, y, truth = generate_data(10000, 'Syn6', seed + 1, rho=0.9)
            check = dict(truth_identical=bool(np.array_equal(truth, d['g_test'])),
                         labels_identical=bool(np.array_equal(y, d['y_test'])))
            # multivariate_normal factorises rho>0 covariances differently across machines,
            # so inputs are kept only when the regenerated set matches the saved one exactly.
            runs[seed] = dict(file=name, d=d, x=x if all(check.values()) else None,
                              y=d['y_test'], truth=d['g_test'].astype(bool), check=check)
    return runs


def sample_record(run, seed, i):
    d = run['d']
    x = None if run['x'] is None else run['x'][i]
    truth = run['truth'][i]
    soft = d['mask'][i]
    binary = d['binary_mask'][i].astype(bool)
    branch = 'U2 (X11 < 0)' if truth[2] else 'U3 (X11 >= 0)'  # read from the saved ground truth
    return dict(
        dataset='Syn6', rho=0.9, lambda_max=0.3, seed=seed, sample_id=int(i),
        source=f"saved: hs_reproduction_pkl.zip::{run['file']}",
        inputs_provenance='not recoverable on this machine' if x is None else 'reconstructed, verified',
        x=None if x is None else {f: float(v) for f, v in zip(FEATS, x)},
        x11=None if x is None else float(x[10]), branch=branch,
        label_rule='P(y=1) = 1/(1+exp(U)); U2 = X3^2+X4^2+X5^2+X6^2-4; '
                   'U3 = -10 sin(0.2 X7) + |X8| + X9 + exp(-X10) - 2.4',
        y=int(run['y'][i].argmax()),
        ground_truth_mask=[int(v) for v in truth],
        hide_and_seek=dict(
            soft_mask=[float(v) for v in soft],
            binary_mask=[int(v) for v in binary],
            predicted_proba=[float(v) for v in d['y_test_pred'][i]],
            predicted_class=int(d['y_test_pred'][i].argmax()),
            selected_correct=[f for f, b, t in zip(FEATS, binary, truth) if b and t],
            selected_wrong=[f for f, b, t in zip(FEATS, binary, truth) if b and not t],
            missed=[f for f, b, t in zip(FEATS, binary, truth) if t and not b],
            **metrics(binary, truth)),
        distill_hide_and_seek=None,
    )


def export_cases(runs):
    """Fixed rules, seeds searched in order 0,1,2; the first seed with a match is used."""
    def bits(run):
        return run['truth'], run['d']['binary_mask'].astype(bool)

    def median_f1(t, b):
        f1 = np.array([metrics(a, c)['F1'] for a, c in zip(b, t)])
        return f1 == np.sort(f1)[len(f1) // 2]

    rules = [
        ('B_base_exactly_correct', 'first sample whose binary mask equals the ground truth',
         lambda t, b: (b == t).all(1)),
        ('M_typical', 'first sample whose F1 equals the median F1 of that seed', median_f1),
        ('D1_switch_missed', 'first sample where X11 is not selected', lambda t, b: ~b[:, 10]),
        ('D2_switch_kept_branch_missed', 'first sample with X11 selected but another true feature missed',
         lambda t, b: b[:, 10] & (t[:, :10] & ~b[:, :10]).any(1)),
        ('E_false_positive', 'first sample with at least one wrongly selected feature',
         lambda t, b: (b & ~t).any(1)),
    ]
    cases = []
    for name, rule, fn in rules:
        counts = {seed: int(fn(*bits(runs[seed])).sum()) for seed in SEEDS_PKL}
        entry = dict(case=name, selection_rule=rule, matching_samples_per_seed=counts, total_samples=10000)
        for seed in SEEDS_PKL:
            if counts[seed]:
                entry['sample'] = sample_record(runs[seed], seed, np.flatnonzero(fn(*bits(runs[seed])))[0])
                break
        cases.append(entry)
    cases.append(exact_case_binary_only())
    unavailable = {
        'A_distill_recovers_missed_feature': 'no per-sample Distill mask was saved for synthetic data',
        'C_distill_worse_than_base': 'no per-sample Distill mask was saved for synthetic data',
    }
    (OUT / 'sample_cases.json').write_text(
        json.dumps(dict(cases=cases, not_available=unavailable), indent=2), encoding='utf-8')
    print(f'sample_cases.json: {len(cases)} cases')


def exact_case_binary_only():
    """No exactly-correct sample exists in the soft-mask runs; take one from the 10-seed binary masks."""
    member = 'hs_paper_1328fde/results_uncertainty_rho09_01/Syn6_masks.npz'
    with zipfile.ZipFile(ARCH / 'hs_earlier_phase.zip') as z:
        d = np.load(io.BytesIO(z.read(member)), allow_pickle=False)
        masks, truth = d['masks'].astype(bool), d['truth'].astype(bool)
    counts = (masks == truth[None]).all(2).sum(1)
    entry = dict(case='B_base_exactly_correct_binary_only',
                 selection_rule='first model seed, then first sample_id, whose binary mask equals the ground truth',
                 matching_samples_per_model_seed=counts.tolist(), total_samples=int(truth.shape[0]))
    hits = np.flatnonzero(counts)
    if len(hits):
        k = int(hits[0])
        i = int(np.flatnonzero((masks[k] == truth).all(1))[0])
        entry['sample'] = dict(
            dataset='Syn6', rho=0.9, lambda_max=0.3, model_seed=k, data_seed=96000, sample_id=i,
            source=f'saved: hs_earlier_phase.zip::{member}',
            branch='U2 (X11 < 0)' if truth[i, 2] else 'U3 (X11 >= 0)',
            ground_truth_mask=[int(v) for v in truth[i]],
            hide_and_seek=dict(soft_mask=None, binary_mask=[int(v) for v in masks[k, i]],
                               **metrics(masks[k, i], truth[i])),
            distill_hide_and_seek=None)
    return entry


def export_masks(runs):
    rows = []
    for seed in SEEDS_PKL:
        run = runs[seed]
        d = run['d']
        for i in range(N_FIRST):
            truth = run['truth'][i]
            binary = d['binary_mask'][i].astype(bool)
            row = dict(method='hide_and_seek', dataset='Syn6', rho=0.9, lambda_max=0.3, seed=seed,
                       sample_id=i, y=int(run['y'][i].argmax()),
                       p_class1=float(d['y_test_pred'][i][1]))
            row.update({f: '' if run['x'] is None else float(run['x'][i][k]) for k, f in enumerate(FEATS)})
            row.update({f'truth_{f}': int(v) for f, v in zip(FEATS, truth)})
            row.update({f'soft_{f}': float(v) for f, v in zip(FEATS, d['mask'][i])})
            row.update({f'bin_{f}': int(v) for f, v in zip(FEATS, binary)})
            row.update(metrics(binary, truth))
            rows.append(row)
    write_csv('sample_masks.csv', rows)
    per_run = []
    for seed in SEEDS_PKL:
        run = runs[seed]
        b = run['d']['binary_mask'].astype(bool)
        t = run['truth']
        per_run.append(dict(
            seed=seed, n=len(t),
            F1_mean_pct=100 * float(np.mean([metrics(a, c)['F1'] for a, c in zip(b, t)])),
            X11_selected_pct=100 * float(b[:, 10].mean()), **run['check']))
    write_csv('saved_mask_runs_summary.csv', per_run)


# ------------------------------------------------- main experiment (metrics)
def export_main_metrics():
    rows = []
    for line in (VAL09 / 'metrics.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        if r['rho_eval'] != 0.9:
            continue
        keys = ['dataset', 'seed', 'method', 'rho_eval', 'f1', 'tpr', 'fdr', 'selected', 'switch_acc', 'acc', 'auc']
        row = {k: r.get(k) for k in keys}
        for beta in ('0.0', '0.33', '0.66'):
            row[f'teacher_mae_beta{beta}'] = r.get(f'teacher_mae_beta{beta}', '')
        rows.append(row)
    write_csv('val_rho09_run_metrics.csv', rows)


def export_curves():
    rows, seen = [], set()
    with tarfile.open(ARCH / 'runs_for_figs.tar.gz') as t:
        text = t.extractfile('curve_equi/metrics.jsonl').read().decode('utf-8')
    for line in text.splitlines():
        r = json.loads(line)
        key = (r['dataset'], r['seed'], r['method'])
        if key in seen:  # the same curve is repeated for every rho_eval
            continue
        seen.add(key)
        for epoch, ce, mean_mask, share in r['curve']:
            rows.append(dict(dataset=key[0], seed=key[1], method=key[2], epoch=epoch,
                             cross_entropy=ce, mean_mask_real_rows=mean_mask,
                             share_mask_gt_05_real_rows=share))
    write_csv('training_curves.csv', rows)


# ------------------------------------------- reconstructed distillation inputs
def export_distill_inputs():
    """Mirrors synthetic_distill_all.train_one for Syn6 (ds_i=2 in val_rho09), seed 100."""
    cfg = json.loads((VAL09 / 'config.json').read_text(encoding='utf-8'))
    seed, ds_i = 100, cfg['datasets'].index('Syn6')
    dseed = cfg['data_seed_base'] + 100000 * ds_i + 100 * seed
    x, _, _ = generate_data(cfg['train_n'], 'Syn6', dseed, rho=cfg['fixed_rho'])
    mean, std = x.mean(0), x.std(0)  # same as StandardScaler
    xs = ((x - mean) / std).astype(np.float32)
    S = np.cov(xs, rowvar=False)
    per = cfg['distill_n'] // len(cfg['distill_betas'])
    mats, samples = [], []

    def add(name, beta, M):
        for i in range(11):
            for j in range(11):
                mats.append(dict(matrix=name, dataset='Syn6', seed=seed, beta=beta,
                                 row=FEATS[i], col=FEATS[j], value=float(M[i, j]),
                                 provenance='reconstructed, not bit-identical to the run'))

    add('real_train_empirical_corr', '', np.corrcoef(xs, rowvar=False))
    for j, beta in enumerate(cfg['distill_betas']):
        cov = (1 - beta) * np.eye(11) + beta * S
        add('synthetic_target_cov', beta, cov)
        L = np.linalg.cholesky(cov)
        z = np.random.RandomState(cfg['data_seed_base'] + 777 + 100 * seed + j).randn(per, 11) @ L.T
        add('synthetic_empirical_corr', beta, np.corrcoef(z, rowvar=False))
        raw = z * std + mean
        p1 = Label_Generation(raw, 'Syn6')[1][:, 1]
        for k in range(20):
            row = dict(dataset='Syn6', seed=seed, beta=beta, row_in_chunk=k,
                       rule_p_class1=float(p1[k]), provenance='illustrative, not the original rows')
            row.update({f: float(v) for f, v in zip(FEATS, raw[k])})
            row.update({f'std_{f}': float(v) for f, v in zip(FEATS, z[k])})
            samples.append(row)
    write_csv('correlation_matrices.csv', mats)
    write_csv('synthetic_samples.csv', samples)


def main():
    runs = load_pkl_runs()
    assert set(runs) == set(SEEDS_PKL), f'expected seeds {SEEDS_PKL}, found {sorted(runs)}'
    for seed, run in runs.items():
        print('input reconstruction check, seed', seed, run['check'],
              '' if run['x'] is not None else '-> X left empty')
    export_cases(runs)
    export_masks(runs)
    export_main_metrics()
    export_curves()
    export_distill_inputs()
    commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True).stdout.strip()
    config = dict(
        code_commit_at_extraction=commit,
        numpy=np.__version__,
        main_experiment=json.loads((VAL09 / 'config.json').read_text(encoding='utf-8')),
        saved_masks_run=dict(source='results/archives/hs_reproduction_pkl.zip (improvement/v0/marginal)',
                             dataset='Syn6', rho=0.9, lambda_max=0.3, epochs=500, seeds=list(SEEDS_PKL),
                             train_n=10000, test_n=10000, train_seed='seed', test_seed='seed+1',
                             method='hide_and_seek only'),
        training_curves=dict(source='results/archives/runs_for_figs.tar.gz (curve_equi)',
                             datasets=['Syn5', 'Syn6'], seeds=[100, 101, 102, 103, 104],
                             note='data seeds differ from val_rho09 because the dataset index differs'),
        binary_threshold=0.5,
    )
    (OUT / 'experiment_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
