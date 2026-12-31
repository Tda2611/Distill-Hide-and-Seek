"""Minimal additional run: ONE seed, `fixed` and `distill`, saving checkpoints and masks.

Training and evaluation are the unchanged functions of utils/synthetic_distill_all.py.
The only addition is bookkeeping: the teacher network is kept by wrapping `mlp`.
Run on the GPU machine, from the repository root:

    python results/report_visualization/run_one_seed_with_masks.py

Writes to a new folder (refuses to overwrite).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'utils'))
import synthetic_distill_all as S  # noqa: E402
from Data_Generation import generate_data, Label_Generation  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='Syn6', choices=['Syn5', 'Syn6'])
    p.add_argument('--seed', type=int, default=100)
    p.add_argument('--out', type=Path, default=ROOT / 'results' / 'runs' / 'viz_one_seed')
    p.add_argument('--epochs', type=int, default=None, help='override only for a dry run')
    p.add_argument('--teacher-epochs', type=int, default=None, help='override only for a dry run')
    cli = p.parse_args()

    cfg = json.loads((ROOT / 'results' / 'runs' / 'val_rho09' / 'config.json').read_text(encoding='utf-8'))
    args = argparse.Namespace(**cfg)
    args.log_curve = True
    args.cov_structure = 'equi'
    args.teacher_ensemble, args.filter_keep = 1, 1.0
    if cli.epochs is not None:
        args.epochs = cli.epochs
    if cli.teacher_epochs is not None:
        args.teacher_epochs = cli.teacher_epochs
    ds_i = cfg['datasets'].index(cli.dataset)  # same data seeds as val_rho09
    seed, rho = cli.seed, 0.9
    eval_i = cfg['eval_rhos'].index(rho)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print('WARNING: no GPU. Replacement draws differ from the original run.')
    cli.out.mkdir(parents=True, exist_ok=False)

    created, original_mlp = [], S.mlp

    def recording_mlp(i, h, o, layers):
        net = original_mlp(i, h, o, layers)
        created.append((h, net))
        return net

    S.mlp = recording_mlp

    old = {}
    for line in (ROOT / 'results' / 'runs' / 'val_rho09' / 'metrics.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        if r['dataset'] == cli.dataset and r['seed'] == seed and r['rho_eval'] == rho:
            old[r['method']] = r['f1']

    report = {}
    for method in ('fixed', 'distill'):
        created.clear()
        model, scaler, pool, seconds, info = S.train_one(method, cli.dataset, seed, ds_i, args, device)
        result = S.evaluate(model, scaler, pool, cli.dataset, seed, ds_i, rho, eval_i, args, device)

        # Rebuild the evaluation batch exactly as S.evaluate does (last draw).
        vseed = args.data_seed_base + 5_000_000 + 100000 * ds_i + 100 * seed + eval_i
        x, y, truth = generate_data(args.validation_n, cli.dataset, vseed, rho=rho)
        vx = torch.as_tensor(scaler.transform(x), dtype=torch.float32, device=device)
        gen = torch.Generator(device=device)
        gen.manual_seed(160000 + seed * args.draws + (args.draws - 1) + 7919 * eval_i)
        idx = torch.randint(len(pool), (len(vx), vx.shape[1]), device=device, generator=gen)
        x_hat = pool.gather(0, idx)
        with torch.no_grad():
            logits, mask = model(vx, x_hat)
            z = mask * vx + (1 - mask) * x_hat
        np.savez_compressed(
            cli.out / f'{method}_eval.npz',
            x=x, x_std=vx.cpu().numpy(), x_hat_std=x_hat.cpu().numpy(), z_std=z.cpu().numpy(),
            y=y.argmax(1), truth=truth.astype(np.uint8), soft_mask=mask.cpu().numpy(),
            binary_mask=(mask > .5).cpu().numpy().astype(np.uint8),
            proba=torch.softmax(logits, 1).cpu().numpy())
        torch.save(dict(model=model.state_dict(), scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                        config=vars(args), seed=seed, dataset=cli.dataset, method=method),
                   cli.out / f'{method}.pt')

        teacher = [net for h, net in created if h == 64]
        if method == 'distill' and teacher:
            d = vx.shape[1]
            dseed = args.data_seed_base + 100000 * ds_i + 100 * seed
            xtr, _, _ = generate_data(args.train_n, cli.dataset, dseed, rho=args.fixed_rho)
            cov_s = np.cov(scaler.transform(xtr), rowvar=False)
            per = args.distill_n // len(args.distill_betas)
            syn = []
            for j, b in enumerate(args.distill_betas):
                L = np.linalg.cholesky((1 - b) * np.eye(d) + b * cov_s)
                syn.append(np.random.RandomState(args.data_seed_base + 777 + 100 * seed + j).randn(per, d) @ L.T)
            syn = np.concatenate(syn)
            with torch.no_grad():
                q = torch.softmax(teacher[0](torch.as_tensor(syn, dtype=torch.float32, device=device)), 1)
            np.savez_compressed(
                cli.out / 'teacher_soft_labels.npz',
                x_syn_std=syn.astype(np.float32), soft_label=q.cpu().numpy(),
                rule_p_class1=Label_Generation(scaler.inverse_transform(syn), cli.dataset)[1][:, 1],
                beta=np.repeat(args.distill_betas, per))
            torch.save(teacher[0].state_dict(), cli.out / 'teacher.pt')

        report[method] = dict(f1=result['f1'], f1_recorded_val_rho09=old.get(method),
                              switch_acc=result['switch_acc'], train_seconds=seconds, info=info)
        print(method, 'F1 =', round(result['f1'], 2), '| recorded =', old.get(method), flush=True)

    (cli.out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Saved to', cli.out, '- compare F1 with the recorded value before using the masks.')


if __name__ == '__main__':
    main()
