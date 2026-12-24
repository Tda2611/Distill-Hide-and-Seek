"""Explore a small quantum gate on the Hide selector, with matched controls.

Inspired by quantum gating, not an implementation of task-interaction QKD.
The circuit is a differentiable classical statevector simulation using exact
expectations. The gate adds logits to the original per-feature selector; it
does not use softmax or guarantee freedom from information leakage.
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


def ry(state, theta, wire, n):
    blocks = state.reshape(-1, 2 ** (n - wire - 1), 2, 2 ** wire)
    a, b = blocks[:, :, 0, :], blocks[:, :, 1, :]
    c = torch.cos(theta / 2).reshape(-1, 1, 1)
    s = torch.sin(theta / 2).reshape(-1, 1, 1)
    return torch.stack((c * a - s * b, s * a + c * b), dim=2).reshape(-1, 2 ** n)


def cnot(state, control, target, n):
    indices = torch.arange(2 ** n, device=state.device)
    permutation = torch.where(((indices >> control) & 1).bool(), indices ^ (1 << target), indices)
    return state[:, permutation]


class QuantumMap(nn.Module):
    def __init__(self, n, entangle=True):
        super().__init__()
        self.n, self.entangle = n, entangle
        self.offset = nn.Parameter(torch.zeros(n))
        index = torch.arange(2 ** n)
        self.register_buffer('z_signs', torch.stack([1. - 2. * ((index >> q) & 1) for q in range(n)], dim=1))

    def forward(self, angles):
        state = angles.new_zeros((angles.shape[0], 2 ** self.n))
        state[:, 0] = 1.
        for q in range(self.n):
            state = ry(state, angles[:, q], q, self.n)
        if self.entangle:
            for q in range(self.n - 1):
                state = cnot(state, q, q + 1, self.n)
        for q in range(self.n):
            state = ry(state, self.offset[q].expand(angles.shape[0]), q, self.n)
        return state.square() @ self.z_signs.to(dtype=state.dtype)


class ClassicalMap(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(n))

    def forward(self, angles):
        return torch.cos(angles + self.offset)


class SelectorGatePilot(nn.Module):
    def __init__(self, d, method, qubits):
        super().__init__()
        self.method = method
        # Initialize these in the same order for all methods.
        self.hide = net_hide(d, 32, num_hidden_layers=2)
        self.seek = net_seek(d, 32, num_hidden_layers=2, lmbda=None,
                             task='classification', num_classes=2)
        if method != 'original':
            self.project = nn.Linear(32, qubits)
            self.feature_map = (ClassicalMap(qubits) if method == 'classical_gate'
                else QuantumMap(qubits, entangle=method == 'quantum_gate'))
            self.gate_head = nn.Linear(qubits, d)
            # Start each gated method at the original selector's output.
            nn.init.zeros_(self.gate_head.weight)
            nn.init.zeros_(self.gate_head.bias)

    def forward(self, x, replacement):
        if self.method == 'original':
            mask = self.hide(x)
        else:
            hidden = self.hide.net[:-2](x)
            base_logits = self.hide.net[-2](hidden)
            angles = math.pi * torch.tanh(self.project(hidden))
            gate_logits = self.gate_head(self.feature_map(angles))
            mask = torch.sigmoid(base_logits + gate_logits)
        return self.seek(x, replacement, mask), mask


def verify(n):
    zero = torch.zeros(1, 2 ** n)
    zero[0, 0] = 1.
    flipped = ry(zero, torch.tensor([math.pi]), 0, n)
    assert torch.allclose(flipped[0, 1], torch.tensor(1.), atol=1e-6)
    assert torch.allclose(cnot(flipped, 0, 1, n)[0, 3], torch.tensor(1.), atol=1e-6)
    angles = torch.linspace(.2, 1., n).reshape(1, n).requires_grad_()
    values = QuantumMap(n)(angles)
    values.square().sum().backward()
    assert torch.isfinite(values).all() and torch.isfinite(angles.grad).all()
    assert (values.abs() <= 1.00001).all() and angles.grad.abs().sum() > 0
    # Without entanglement, local Z readouts equal the classical cosine map.
    no_cnot = QuantumMap(n, entangle=False)
    classical = ClassicalMap(n)
    with torch.no_grad():
        no_cnot.offset.copy_(torch.linspace(-.4, .4, n))
        classical.offset.copy_(no_cnot.offset)
        assert torch.allclose(no_cnot(angles), classical(angles), atol=1e-6)
    # Ensure the added gate initially preserves original model behavior.
    x = torch.randn(7, 11)
    replacement = torch.randn(7, 11)
    torch.manual_seed(11)
    original = SelectorGatePilot(11, 'original', n)
    for method in ['classical_gate', 'quantum_gate', 'quantum_no_cnot']:
        torch.manual_seed(11)
        candidate = SelectorGatePilot(11, method, n)
        y0, m0 = original(x, replacement)
        y1, m1 = candidate(x, replacement)
        assert torch.allclose(m0, m1, atol=1e-6)
        assert torch.allclose(y0, y1, atol=1e-6)
    print('Circuit, gradients, and matched initialization checks passed', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', default=['Syn4', 'Syn6'],
                   choices=['Syn1', 'Syn2', 'Syn3', 'Syn4', 'Syn5', 'Syn6'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--methods', nargs='+',
                   choices=['original', 'classical_gate', 'quantum_gate', 'quantum_no_cnot'],
                   default=['original', 'classical_gate', 'quantum_gate', 'quantum_no_cnot'])
    p.add_argument('--qubits', type=int, choices=[4, 8], default=4)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--train-n', type=int, default=10000)
    p.add_argument('--validation-n', type=int, default=10000)
    p.add_argument('--lambda-value', type=float, default=.3)
    p.add_argument('--draws', type=int, default=5)
    p.add_argument('--data-seed-base', type=int, default=74000)
    args = p.parse_args()
    if args.epochs < 1 or args.draws < 1 or min(args.train_n, args.validation_n) < 2:
        p.error('epochs/draws must be positive; dataset sizes must be at least 2')
    if any(len(set(a)) != len(a) for a in (args.seeds, args.datasets, args.methods)):
        p.error('seeds, datasets and methods must be unique')
    verify(args.qubits)
    args.output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update(output=str(args.output), python=platform.python_version(), numpy=np.__version__,
                  torch=torch.__version__, sklearn=sklearn.__version__,
                  device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                  eval_role='exploratory validation, not untouched test',
                  quantum='statevector simulation, exact Z expectations, not QKD reproduction')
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
                    model = SelectorGatePilot(train_x.shape[1], method, args.qubits).to(device)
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
                            raise RuntimeError(f'Non-finite loss: {dataset} {seed} {method} epoch={epoch}')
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
                            ids = np.random.RandomState(draw_seed).randint(len(x_train), size=len(x_val))
                            logits, mask = model(val_x, sampled[ids])
                            probs = torch.softmax(logits, dim=1).cpu().numpy()
                            draws.append(dict(draw=draw, auc=float(roc_auc_score(y, probs[:, 1])),
                                pr_auc=float(average_precision_score(y, probs[:, 1])),
                                ce=float(log_loss(y, probs, labels=[0, 1]))))
                    binary = (mask.cpu().numpy() > .5).astype(float)
                    tpr, fdr, _, _ = performance_metric(binary, truth)
                    row = dict(dataset=dataset, seed=seed, method=method,
                        train_data_seed=train_seed, validation_data_seed=train_seed + 1,
                        parameters=sum(p.numel() for p in model.parameters()), train_seconds=elapsed,
                        f1_pct=float(compute_f1(binary, truth)), tpr_pct=float(tpr), fdr_pct=float(fdr),
                        selected_fraction=float(binary.mean()), draws=draws)
                    if dataset in ['Syn4', 'Syn5', 'Syn6']:
                        row['switch_accuracy'] = float((binary[:, 10] == truth[:, 10]).mean())
                    if method != 'original':
                        row['gate_head_weight_norm'] = float(model.gate_head.weight.detach().norm().cpu())
                    out.write(json.dumps(row) + '\n')
                    out.flush()
                    print('RESULT ' + json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
