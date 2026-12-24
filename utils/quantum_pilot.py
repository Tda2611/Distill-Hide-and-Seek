"""Exploratory differentiable small-qubit simulator for Hide&Seek.

The selector stays on original features; only the predictor receives a feature
map after replacement. A matched classical map uses the same trainable parameter
count and the same qubit-sized bottleneck. Outputs are validation results,
not a test-set evaluation or evidence of quantum advantage.
"""
import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths  # noqa: E402,F401
import numpy as np
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from Data_Generation import generate_data
from hide_and_seek.model import net_hide, net_seek
from hide_and_seek.perturbation_methods import perturb_X
from tools import compute_f1, performance_metric


def rotate_y(state, theta, wire, n=4):
    """Apply real RY on wire (least significant bit is wire zero)."""
    blocks = state.reshape(-1, 2 ** (n - wire - 1), 2, 2 ** wire)
    a, b = blocks[:, :, 0, :], blocks[:, :, 1, :]
    c = torch.cos(theta / 2).reshape(-1, 1, 1)
    s = torch.sin(theta / 2).reshape(-1, 1, 1)
    return torch.stack((c * a - s * b, s * a + c * b), dim=2).reshape(-1, 2 ** n)


def cnot(state, control, target, n=4):
    indices = torch.arange(2 ** n, device=state.device)
    perm = torch.where(((indices >> control) & 1).bool(), indices ^ (1 << target), indices)
    return state[:, perm]


class QuantumMap(nn.Module):
    def __init__(self, n=4):
        super().__init__()
        self.n = n
        self.offset = nn.Parameter(torch.zeros(n))
        indices = torch.arange(2 ** n)
        self.register_buffer('z_signs', torch.stack([1. - 2. * ((indices >> q) & 1) for q in range(n)], dim=1))

    def forward(self, angles):
        initial = torch.zeros(angles.shape[0], 2 ** self.n, dtype=angles.dtype, device=angles.device)
        initial[:, 0] = 1.
        state = initial
        for q in range(self.n):
            state = rotate_y(state, angles[:, q], q, self.n)
        for q in range(self.n - 1):
            state = cnot(state, q, q + 1, self.n)
        for q in range(self.n):
            state = rotate_y(state, self.offset[q].expand(angles.shape[0]), q, self.n)
        return state.square() @ self.z_signs.to(dtype=state.dtype)


class ClassicalMap(nn.Module):
    def __init__(self, n=4):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(n))

    def forward(self, angles):
        return torch.cos(angles + self.offset)


class Pilot(nn.Module):
    def __init__(self, d, method, residual=False, qubits=4):
        super().__init__()
        self.method = method
        self.residual = residual
        self.hide = net_hide(d, 32, num_hidden_layers=2)
        if method == 'original':
            self.seek = net_seek(d, 32, num_hidden_layers=2, lmbda=None,
                                 task='classification', num_classes=2)
        else:
            self.project = nn.Linear(d, qubits)
            self.feature_map = QuantumMap(qubits) if method == 'quantum' else ClassicalMap(qubits)
            self.predictor = nn.Sequential(nn.Linear(qubits + (d if residual else 0), 32), nn.ReLU(),
                                           nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x, replacement):
        mask = self.hide(x)
        if self.method == 'original':
            return self.seek(x, replacement, mask), mask
        z = mask * x + (1 - mask) * replacement
        angles = math.pi * torch.tanh(self.project(z))
        features = self.feature_map(angles)
        if self.residual:
            features = torch.cat((z, features), dim=1)
        return self.predictor(features), mask


def verify_simulator(n=4):
    zero = torch.zeros(1, 2 ** n)
    zero[0, 0] = 1.
    flipped = rotate_y(zero, torch.tensor([math.pi]), 0, n)
    if not torch.allclose(flipped[0, 1], torch.tensor(1.), atol=1e-6):
        raise AssertionError('RY(pi) did not flip wire zero')
    entangled = cnot(flipped, 0, 1, n)
    if not torch.allclose(entangled[0, 3], torch.tensor(1.), atol=1e-6):
        raise AssertionError('CNOT did not flip target wire')
    circuit = QuantumMap(n)
    angles = torch.linspace(.2, 1., n).reshape(1, n).requires_grad_()
    measured = circuit(angles)
    measured.square().sum().backward()
    if not torch.isfinite(measured).all() or not torch.isfinite(angles.grad).all():
        raise AssertionError('Circuit output or gradient is non-finite')
    if not (measured.abs() <= 1.00001).all() or angles.grad.abs().sum() == 0:
        raise AssertionError('Circuit measurements or gradient are invalid')
    print('Circuit checks passed (RY, CNOT, measurement bounds, gradient)', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', default=['Syn1', 'Syn4', 'Syn6'],
                   choices=['Syn1', 'Syn2', 'Syn3', 'Syn4', 'Syn5', 'Syn6'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--train-n', type=int, default=10000)
    p.add_argument('--validation-n', type=int, default=10000)
    p.add_argument('--lambda-value', type=float, default=.3)
    p.add_argument('--draws', type=int, default=5)
    p.add_argument('--data-seed-base', type=int, default=62000)
    p.add_argument('--methods', nargs='+', default=['original', 'classical', 'quantum'],
                   choices=['original', 'classical', 'quantum'])
    p.add_argument('--residual', action='store_true',
                   help='Give the predictor the masked input along with mapped features.')
    p.add_argument('--qubits', type=int, default=4, choices=[4, 8])
    args = p.parse_args()
    if args.epochs < 1 or args.draws < 1 or min(args.train_n, args.validation_n) < 2:
        p.error('epochs/draws must be positive; datasets must have at least 2 samples')
    if (len(set(args.seeds)) != len(args.seeds) or len(set(args.datasets)) != len(args.datasets)
            or len(set(args.methods)) != len(args.methods)):
        p.error('seeds, datasets and methods must be unique')
    verify_simulator(args.qubits)
    args.output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update(output=str(args.output),
                  quantum=f'{args.qubits}-qubit real statevector simulation; RY-CNOT-RY, exact Z expectations',
                  dataset_role='validation; no untouched test evaluated', python=platform.python_version(),
                  torch=torch.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
                  device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with (args.output / 'metrics.jsonl').open('x', encoding='utf-8') as out:
        for dataset in args.datasets:
            for seed in args.seeds:
                train_seed = args.data_seed_base + 2 * seed
                x_train, y_train, _ = generate_data(n=args.train_n, data_type=dataset, seed=train_seed)
                x_val, y_val, truth = generate_data(n=args.validation_n, data_type=dataset, seed=train_seed + 1)
                scaler = StandardScaler().fit(x_train)
                x_train, x_val = scaler.transform(x_train), scaler.transform(x_val)
                train_x = torch.as_tensor(x_train, dtype=torch.float32, device=device)
                train_y = torch.as_tensor(y_train.argmax(axis=1), dtype=torch.long, device=device)
                val_x = torch.as_tensor(x_val, dtype=torch.float32, device=device)
                y = y_val.argmax(axis=1)
                for method in args.methods:
                    print(f'RUN dataset={dataset} seed={seed} method={method}', flush=True)
                    torch.manual_seed(seed)
                    model = Pilot(train_x.shape[1], method, residual=args.residual, qubits=args.qubits).to(device)
                    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    for epoch in range(args.epochs):
                        model.train()
                        replacement = perturb_X(train_x, method='draw_marginal',
                                                random_state=seed + epoch, replace=True)
                        optimizer.zero_grad()
                        logits, mask = model(train_x, replacement)
                        loss = F.cross_entropy(logits, train_y) + args.lambda_value * (epoch / args.epochs) ** 2 * mask.mean()
                        if not torch.isfinite(loss):
                            raise RuntimeError(f'Non-finite loss for {dataset} {seed} {method} epoch {epoch}')
                        loss.backward()
                        optimizer.step()
                        if epoch % max(1, args.epochs // 5) == 0 or epoch == args.epochs - 1:
                            print(f'epoch={epoch} loss={loss.item():.5f}', flush=True)
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    model.eval()
                    draws = []
                    with torch.no_grad():
                        for draw in range(args.draws):
                            draw_seed = 99000 + seed * args.draws + draw
                            sampled = perturb_X(train_x, method='draw_marginal', random_state=draw_seed, replace=False)
                            indices = np.random.RandomState(draw_seed).randint(len(x_train), size=len(x_val))
                            logits, mask = model(val_x, sampled[indices])
                            probs = torch.softmax(logits, dim=1).cpu().numpy()
                            draws.append(dict(draw=draw, auc=float(roc_auc_score(y, probs[:, 1])),
                                pr_auc=float(average_precision_score(y, probs[:, 1])),
                                ce=float(log_loss(y, probs, labels=[0, 1]))))
                    hard = (mask.cpu().numpy() > .5).astype(float)
                    tpr, fdr, _, _ = performance_metric(hard, truth)
                    row = dict(dataset=dataset, seed=seed, method=method, train_data_seed=train_seed,
                               validation_data_seed=train_seed + 1, parameters=sum(p.numel() for p in model.parameters()),
                               train_seconds=elapsed, f1_pct=float(compute_f1(hard, truth)),
                               tpr_pct=float(tpr), fdr_pct=float(fdr), selected_fraction=float(hard.mean()), draws=draws)
                    out.write(json.dumps(row) + '\n')
                    out.flush()
                    print('RESULT ' + json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
