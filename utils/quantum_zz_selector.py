"""Sparse ZZ-feature-map residual gate for Hide&Seek's selector.

The circuit is deliberately small and targeted: 11 original features are
re-uploaded through learned 11->q angle encoders; only neighbouring qubit
pairs receive a data-dependent RZZ phase.  This tests pairwise phase
interactions, not generic CNOT mixing.  It is an exact statevector simulator,
not a hardware or quantum-advantage claim.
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


def _two_by_two(state, wire, n, matrix):
    blocks = state.reshape(-1, 2 ** (n - wire - 1), 2, 2 ** wire)
    a, b = blocks[:, :, 0, :], blocks[:, :, 1, :]
    return torch.stack((matrix[0, 0] * a + matrix[0, 1] * b,
                        matrix[1, 0] * a + matrix[1, 1] * b), dim=2).reshape(-1, 2 ** n)


class ZZMap(nn.Module):
    def __init__(self, d, qubits, depth, use_zz=True):
        super().__init__()
        self.q, self.depth, self.use_zz = qubits, depth, use_zz
        self.encoders = nn.ModuleList(nn.Linear(d, qubits) for _ in range(depth))
        # A non-zero analyser rotation is essential: RZZ is diagonal and a
        # near-zero RY readout makes local <Z> almost blind to its phase.
        # gate_head starts at zero, so this does not change Hide&Seek's initial
        # selector output.
        self.theta = nn.Parameter(torch.full((depth, qubits), math.pi / 4))
        self.edges = [(i, i + 1) for i in range(qubits - 1)]
        # One learned strength per sparse hardware-neighbour edge and layer.
        self.pair_strength = nn.Parameter(.50 * torch.ones(depth, len(self.edges)))
        basis = torch.arange(2 ** qubits)
        z = torch.stack([1. - 2. * ((basis >> w) & 1) for w in range(qubits)], dim=1)
        self.register_buffer('z', z)

    def h(self, state, wire):
        inv_sqrt2 = 1 / math.sqrt(2)
        matrix = state.new_tensor([[inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2]])
        return _two_by_two(state, wire, self.q, matrix)

    def ry(self, state, angle, wire):
        c, s = torch.cos(angle / 2), torch.sin(angle / 2)
        # Matrix is batch-dependent, so implement directly.
        blocks = state.reshape(-1, 2 ** (self.q - wire - 1), 2, 2 ** wire)
        a, b = blocks[:, :, 0, :], blocks[:, :, 1, :]
        c, s = c.reshape(-1, 1, 1), s.reshape(-1, 1, 1)
        return torch.stack((c * a - s * b, s * a + c * b), dim=2).reshape(-1, 2 ** self.q)

    def rz(self, state, angle, wire):
        signs = self.z[:, wire].to(dtype=angle.dtype)
        phase = torch.exp((-0.5j) * angle[:, None].to(torch.complex64) * signs[None, :])
        return state * phase

    def rzz(self, state, angle, first, second):
        signs = (self.z[:, first] * self.z[:, second]).to(dtype=angle.dtype)
        phase = torch.exp((-0.5j) * angle[:, None].to(torch.complex64) * signs[None, :])
        return state * phase

    def forward(self, x):
        batch = len(x)
        state = torch.zeros(batch, 2 ** self.q, dtype=torch.complex64, device=x.device)
        state[:, 0] = 1
        for wire in range(self.q):
            state = self.h(state, wire)
        for layer, encoder in enumerate(self.encoders):
            angles = math.pi * torch.tanh(encoder(x))
            for wire in range(self.q):
                state = self.rz(state, angles[:, wire], wire)
            if self.use_zz:
                for edge_idx, (first, second) in enumerate(self.edges):
                    # Bounded pairwise, data-dependent phase interaction.
                    phase = (torch.tanh(self.pair_strength[layer, edge_idx]) *
                             angles[:, first] * angles[:, second] / math.pi)
                    state = self.rzz(state, phase, first, second)
            for wire in range(self.q):
                state = self.ry(state, self.theta[layer, wire].expand(batch), wire)
        probabilities = state.abs().square()
        return probabilities @ self.z.to(dtype=probabilities.dtype)


class ClassicalPairMap(nn.Module):
    """Matched encoder/edge-parameter classical control."""
    def __init__(self, d, qubits, depth):
        super().__init__()
        self.q, self.depth = qubits, depth
        self.encoders = nn.ModuleList(nn.Linear(d, qubits) for _ in range(depth))
        self.theta = nn.Parameter(torch.full((depth, qubits), math.pi / 4))
        self.edges = [(i, i + 1) for i in range(qubits - 1)]
        self.pair_strength = nn.Parameter(.50 * torch.ones(depth, len(self.edges)))

    def forward(self, x):
        outputs = []
        for layer, encoder in enumerate(self.encoders):
            angles = math.pi * torch.tanh(encoder(x))
            interaction = torch.zeros_like(angles)
            for edge_idx, (first, second) in enumerate(self.edges):
                value = torch.tanh(self.pair_strength[layer, edge_idx]) * angles[:, first] * angles[:, second] / math.pi
                interaction[:, first] += value
                interaction[:, second] += value
            outputs.append(torch.cos(angles + interaction + self.theta[layer]))
        return torch.stack(outputs).mean(0)


class Selector(nn.Module):
    def __init__(self, d, method, qubits, depth):
        super().__init__()
        self.method = method
        self.hide = net_hide(d, 32, num_hidden_layers=2)
        self.seek = net_seek(d, 32, num_hidden_layers=2, lmbda=None,
                             task='classification', num_classes=2)
        if method != 'original':
            if method == 'classical_pair':
                self.map = ClassicalPairMap(d, qubits, depth)
            else:
                self.map = ZZMap(d, qubits, depth, use_zz=method == 'quantum_zz')
            self.gate_head = nn.Linear(qubits, d)
            nn.init.zeros_(self.gate_head.weight); nn.init.zeros_(self.gate_head.bias)

    def forward(self, x, replacement):
        if self.method == 'original':
            mask = self.hide(x)
        else:
            hidden = self.hide.net[:-2](x)
            base_logits = self.hide.net[-2](hidden)
            mask = torch.sigmoid(base_logits + self.gate_head(self.map(x)))
        return self.seek(x, replacement, mask), mask


def verify():
    x = torch.randn(3, 11, requires_grad=True)
    values = ZZMap(11, 4, 2)(x)
    values.square().sum().backward()
    assert values.shape == (3, 4) and torch.isfinite(values).all()
    assert values.abs().max() <= 1.00001 and x.grad.abs().sum() > 0
    replacement = torch.randn(3, 11)
    torch.manual_seed(19); base = Selector(11, 'original', 4, 2)
    for method in ('classical_pair', 'quantum_z', 'quantum_zz'):
        torch.manual_seed(19); candidate = Selector(11, method, 4, 2)
        assert torch.allclose(base(x.detach(), replacement)[1], candidate(x.detach(), replacement)[1], atol=1e-6)
    print('ZZ circuit normalization, gradient, bounds, and matched initialization passed', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', default=['Syn6'], choices=['Syn4', 'Syn5', 'Syn6'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--methods', nargs='+', default=['original', 'classical_pair', 'quantum_z', 'quantum_zz'],
                   choices=['original', 'classical_pair', 'quantum_z', 'quantum_zz'])
    p.add_argument('--qubits', type=int, choices=[4, 8], default=4)
    p.add_argument('--depth', type=int, choices=[1, 2], default=2)
    p.add_argument('--rho', type=float, default=.9)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--train-n', type=int, default=10000)
    p.add_argument('--validation-n', type=int, default=10000)
    p.add_argument('--draws', type=int, default=5)
    p.add_argument('--lambda-value', type=float, default=.3)
    p.add_argument('--data-seed-base', type=int, default=111000)
    args = p.parse_args()
    if not 0 <= args.rho < 1 or args.epochs < 1 or args.draws < 1:
        p.error('rho must be in [0,1); epochs and draws must be positive')
    if len(set(args.methods)) != len(args.methods): p.error('methods must be unique')
    verify(); args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = vars(args).copy(); config['output'] = str(args.output)
    config.update(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
                  circuit='H; reuploaded RZ(x); sparse line RZZ(tanh(a)*x_i*x_j); trainable RY; <Z>',
                  caveat='exploratory validation, exact statevector simulation, matched classical and no-ZZ controls')
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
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
                for method in args.methods:
                    print(f'RUN dataset={dataset} seed={seed} method={method} rho={args.rho}', flush=True)
                    torch.manual_seed(seed); model = Selector(tx.shape[1], method, args.qubits, args.depth).to(device)
                    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                    if device.type == 'cuda': torch.cuda.synchronize()
                    started = time.perf_counter()
                    for epoch in range(args.epochs):
                        replacement = perturb_X(tx, 'draw_marginal', random_state=seed + epoch, replace=True)
                        optimizer.zero_grad(); logits, mask = model(tx, replacement)
                        loss = F.cross_entropy(logits, ty) + args.lambda_value * (epoch / args.epochs) ** 2 * mask.mean()
                        if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
                        loss.backward(); optimizer.step()
                        if epoch % max(1, args.epochs // 5) == 0 or epoch == args.epochs - 1:
                            print(f'epoch={epoch} loss={loss.item():.5f}', flush=True)
                    if device.type == 'cuda': torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started; model.eval(); draws = []
                    with torch.no_grad():
                        for draw in range(args.draws):
                            draw_seed = 150000 + seed * args.draws + draw
                            sampled = perturb_X(tx, 'draw_marginal', random_state=draw_seed, replace=False)
                            ids = np.random.RandomState(draw_seed).randint(len(tx), size=len(vx))
                            probs = torch.softmax(model(vx, sampled[ids])[0], 1).cpu().numpy()
                            draws.append(dict(draw=draw, auc=float(roc_auc_score(y, probs[:, 1])), pr_auc=float(average_precision_score(y, probs[:, 1])), ce=float(log_loss(y, probs, labels=[0, 1]))))
                        _, mask = model(vx, sampled[ids])
                    binary = (mask.cpu().numpy() > .5).astype(float); tpr, fdr, _, _ = performance_metric(binary, truth)
                    row = dict(dataset=dataset, seed=seed, method=method, rho=args.rho, qubits=args.qubits, depth=args.depth,
                        train_data_seed=data_seed, validation_data_seed=data_seed + 1, parameters=sum(v.numel() for v in model.parameters()), train_seconds=elapsed,
                        f1_pct=float(compute_f1(binary, truth)), tpr_pct=float(tpr), fdr_pct=float(fdr), selected_fraction=float(binary.mean()),
                        switch_accuracy=float((binary[:, 10] == truth[:, 10]).mean()), draws=draws)
                    if method != 'original':
                        with torch.no_grad():
                            gate = model.gate_head(model.map(vx))
                            gate_norm = float(model.gate_head.weight.norm().cpu())
                            gate_mean = float(gate.abs().mean().cpu())
                        row.update(gate_head_weight_norm=gate_norm, gate_logit_abs_mean=gate_mean)
                    out.write(json.dumps(row) + '\n'); out.flush(); print('RESULT ' + json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
