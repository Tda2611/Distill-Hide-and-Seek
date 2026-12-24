"""Progressive data-reuploading quantum gate for Hide&Seek's selector.

This is an exploratory *selector* experiment, not a claim of quantum
advantage.  Unlike the earlier one-shot 32->q compression, every one of the
original d features is connected to every re-upload block.  Thus q controls
the circuit width, not a PCA-like irreversible reduction of feature identity.

Circuit for L blocks:
  |0...0> -- RY(pi*tanh(W_l x+b_l)) on each wire -- CNOT ring --
             RY(theta_l) -- repeat; measure <Z_q>.
The q measured values only add a residual correction to the original d mask
logits.  The selector still emits one mask probability per original feature.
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
from quantum_selector_gate import cnot, ry


class ReuploadQuantumMap(nn.Module):
    def __init__(self, d, qubits, depth, entangle=True):
        super().__init__()
        self.qubits, self.depth, self.entangle = qubits, depth, entangle
        self.encoders = nn.ModuleList(nn.Linear(d, qubits) for _ in range(depth))
        self.theta = nn.Parameter(torch.zeros(depth, qubits))
        index = torch.arange(2 ** qubits)
        self.register_buffer('z_signs', torch.stack(
            [1. - 2. * ((index >> q) & 1) for q in range(qubits)], dim=1))

    def forward(self, x):
        batch = x.shape[0]
        state = x.new_zeros((batch, 2 ** self.qubits))
        state[:, 0] = 1.
        for layer, encoder in enumerate(self.encoders):
            angles = math.pi * torch.tanh(encoder(x))
            for q in range(self.qubits):
                state = ry(state, angles[:, q], q, self.qubits)
            if self.entangle and self.qubits > 1:
                # Ring rather than a chain: every wire participates equally.
                for q in range(self.qubits):
                    state = cnot(state, q, (q + 1) % self.qubits, self.qubits)
            for q in range(self.qubits):
                state = ry(state, self.theta[layer, q].expand(batch), q, self.qubits)
        return state.square() @ self.z_signs.to(dtype=state.dtype)


class ReuploadClassicalMap(nn.Module):
    """Matched-parameter non-quantum control for the re-upload experiment."""
    def __init__(self, d, qubits, depth):
        super().__init__()
        self.encoders = nn.ModuleList(nn.Linear(d, qubits) for _ in range(depth))
        self.theta = nn.Parameter(torch.zeros(depth, qubits))

    def forward(self, x):
        values = []
        for layer, encoder in enumerate(self.encoders):
            angles = math.pi * torch.tanh(encoder(x))
            values.append(torch.cos(angles + self.theta[layer]))
        return torch.stack(values, dim=0).mean(dim=0)


class ReuploadSelector(nn.Module):
    def __init__(self, d, method, qubits, depth):
        super().__init__()
        self.method = method
        self.hide = net_hide(d, 32, num_hidden_layers=2)
        self.seek = net_seek(d, 32, num_hidden_layers=2, lmbda=None,
                             task='classification', num_classes=2)
        if method != 'original':
            self.map = (ReuploadClassicalMap(d, qubits, depth)
                        if method == 'classical_reupload'
                        else ReuploadQuantumMap(d, qubits, depth,
                                                entangle=method == 'quantum_ring'))
            self.gate_head = nn.Linear(qubits, d)
            nn.init.zeros_(self.gate_head.weight)
            nn.init.zeros_(self.gate_head.bias)

    def forward(self, x, replacement):
        if self.method == 'original':
            mask = self.hide(x)
        else:
            hidden = self.hide.net[:-2](x)
            base_logits = self.hide.net[-2](hidden)
            mask = torch.sigmoid(base_logits + self.gate_head(self.map(x)))
        return self.seek(x, replacement, mask), mask


def verify(d, q, depth):
    x = torch.randn(5, d, requires_grad=True)
    output = ReuploadQuantumMap(d, q, depth)(x)
    output.square().sum().backward()
    assert output.shape == (5, q)
    assert torch.isfinite(output).all() and torch.isfinite(x.grad).all()
    assert (output.abs() <= 1.00001).all() and x.grad.abs().sum() > 0
    replacement = torch.randn(5, d)
    torch.manual_seed(17)
    original = ReuploadSelector(d, 'original', q, depth)
    for method in ('classical_reupload', 'quantum_no_entangle', 'quantum_ring'):
        torch.manual_seed(17)
        candidate = ReuploadSelector(d, method, q, depth)
        _, m0 = original(x.detach(), replacement)
        _, m1 = candidate(x.detach(), replacement)
        assert torch.allclose(m0, m1, atol=1e-6)
    print('Re-upload circuit, gradients, bounds, and matched initialization passed', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', default=['Syn4', 'Syn6'],
                   choices=['Syn1', 'Syn2', 'Syn3', 'Syn4', 'Syn5', 'Syn6'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--methods', nargs='+', default=['original', 'classical_reupload',
                   'quantum_no_entangle', 'quantum_ring'], choices=['original',
                   'classical_reupload', 'quantum_no_entangle', 'quantum_ring'])
    p.add_argument('--qubits', type=int, choices=[4, 8], default=4)
    p.add_argument('--depth', type=int, choices=[1, 2, 3], default=3)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--train-n', type=int, default=10000)
    p.add_argument('--validation-n', type=int, default=10000)
    p.add_argument('--draws', type=int, default=5)
    p.add_argument('--lambda-value', type=float, default=.3)
    p.add_argument('--data-seed-base', type=int, default=84000)
    args = p.parse_args()
    if args.depth < 1 or args.epochs < 1 or args.draws < 1:
        p.error('depth, epochs, and draws must be positive')
    if len(set(args.methods)) != len(args.methods):
        p.error('methods must be unique')
    verify(11, args.qubits, args.depth)
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = vars(args).copy()
    config.update(output=str(args.output), python=platform.python_version(),
        torch=torch.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        circuit='per-block learned d->q angle encoding; RY, optional ring CNOT, trainable RY; Z expectations',
        caveat='exploratory validation; exact statevector simulation, not hardware result')
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    with (args.output / 'metrics.jsonl').open('x', encoding='utf-8') as out:
        for dataset in args.datasets:
            for seed in args.seeds:
                train_seed = args.data_seed_base + 2 * seed
                x_train, y_train, _ = generate_data(args.train_n, dataset, train_seed)
                x_val, y_val, truth = generate_data(args.validation_n, dataset, train_seed + 1)
                scaler = StandardScaler().fit(x_train)
                x_train, x_val = scaler.transform(x_train), scaler.transform(x_val)
                tx = torch.as_tensor(x_train, dtype=torch.float32, device=device)
                ty = torch.as_tensor(y_train.argmax(1), dtype=torch.long, device=device)
                vx = torch.as_tensor(x_val, dtype=torch.float32, device=device)
                y = y_val.argmax(1)
                for method in args.methods:
                    print(f'RUN dataset={dataset} seed={seed} method={method} q={args.qubits} depth={args.depth}', flush=True)
                    torch.manual_seed(seed)
                    model = ReuploadSelector(tx.shape[1], method, args.qubits, args.depth).to(device)
                    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                    if device.type == 'cuda': torch.cuda.synchronize()
                    start = time.perf_counter()
                    for epoch in range(args.epochs):
                        replacement = perturb_X(tx, method='draw_marginal', random_state=seed + epoch, replace=True)
                        optimizer.zero_grad()
                        logits, mask = model(tx, replacement)
                        loss = F.cross_entropy(logits, ty) + args.lambda_value * (epoch / args.epochs) ** 2 * mask.mean()
                        if not torch.isfinite(loss): raise RuntimeError(f'non-finite loss at {dataset}/{seed}/{method}/{epoch}')
                        loss.backward(); optimizer.step()
                        if epoch % max(1, args.epochs // 5) == 0 or epoch == args.epochs - 1:
                            print(f'epoch={epoch} loss={loss.item():.5f}', flush=True)
                    if device.type == 'cuda': torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    model.eval(); draws = []
                    with torch.no_grad():
                        for draw in range(args.draws):
                            draw_seed = 99000 + seed * args.draws + draw
                            sampled = perturb_X(tx, method='draw_marginal', random_state=draw_seed, replace=False)
                            ids = np.random.RandomState(draw_seed).randint(len(tx), size=len(vx))
                            probs = torch.softmax(model(vx, sampled[ids])[0], 1).cpu().numpy()
                            draws.append(dict(draw=draw, auc=float(roc_auc_score(y, probs[:, 1])),
                                pr_auc=float(average_precision_score(y, probs[:, 1])), ce=float(log_loss(y, probs, labels=[0, 1]))))
                    with torch.no_grad(): _, mask = model(vx, sampled[ids])
                    binary = (mask.cpu().numpy() > .5).astype(float)
                    tpr, fdr, _, _ = performance_metric(binary, truth)
                    row = dict(dataset=dataset, seed=seed, method=method, qubits=args.qubits, depth=args.depth,
                        train_data_seed=train_seed, validation_data_seed=train_seed + 1,
                        parameters=sum(v.numel() for v in model.parameters()), train_seconds=elapsed,
                        f1_pct=float(compute_f1(binary, truth)), tpr_pct=float(tpr), fdr_pct=float(fdr),
                        selected_fraction=float(binary.mean()), draws=draws)
                    if dataset in ('Syn4', 'Syn5', 'Syn6'):
                        row['switch_accuracy'] = float((binary[:, 10] == truth[:, 10]).mean())
                    if method != 'original':
                        # Report whether the residual gate is actually used.  A tiny
                        # value means near-parity with Hide&Seek is unsurprising.
                        gate_values = model.gate_head(model.map(vx))
                        row['gate_head_weight_norm'] = float(model.gate_head.weight.norm().cpu())
                        row['gate_logit_abs_mean'] = float(gate_values.abs().mean().cpu())
                        row['gate_logit_std'] = float(gate_values.std().cpu())
                    out.write(json.dumps(row) + '\n'); out.flush()
                    print('RESULT ' + json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
