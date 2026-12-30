"""Vẽ biểu đồ báo cáo (chú thích tiếng Việt) từ kết quả đã chạy.

Chạy từ thư mục gốc repo:  python analysis/ve_bieu_do_bao_cao.py
Hình quét lambda chỉ được vẽ khi có thư mục results/lambda_sweep/lam_*/metrics.jsonl.
"""
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
SYN = ['Syn4', 'Syn5', 'Syn6']
SYN_COLOR = ['#2a78d6', '#eb6834', '#1baf7a']
METHODS = [('fixed', 'Hide&Seek gốc', '#2a78d6', 'o'),
           ('distill', 'Hide&Seek + distill', '#eb6834', 's')]
plt.rcParams.update({'font.size': 11, 'axes.grid': True, 'grid.alpha': .3, 'grid.linestyle': '--'})


def load(run):
    with zipfile.ZipFile(ROOT / 'results' / 'archives' / 'hs_all_results.zip') as z:
        return [json.loads(x) for x in z.read(f'{run}/metrics.jsonl').decode().splitlines() if x]


def pick(rows, key, **cond):
    vals = [r[key] for r in rows if all(r[k] == v for k, v in cond.items())]
    assert vals, cond
    return np.array(vals)


def switch_box():
    rows = load('val_rho09')
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for i, (m, *_) in enumerate(METHODS):
        for j, syn in enumerate(SYN):
            v = 100 * pick(rows, 'switch_acc', dataset=syn, method=m, rho_eval=.9)
            x = i + (j - 1) * .26
            ax.boxplot(v, positions=[x], widths=.22, patch_artist=True, showfliers=False,
                       boxprops={'facecolor': SYN_COLOR[j]}, medianprops={'color': 'black'})
            ax.scatter(x + np.linspace(-.06, .06, len(v)), v, s=12, color='black', zorder=3)
            print('switch', m, syn, len(v), 'trung vị', round(float(np.median(v)), 1))
    ax.set_xticks([0, 1], [label for _, label, *_ in METHODS])
    ax.set_xlim(-.5, 1.5)
    ax.set_ylim(-3, 104)
    ax.set_ylabel('Độ chính xác chọn đặc trưng chuyển mạch X11 (%)')
    ax.legend(handles=[Patch(color=c, label=s) for s, c in zip(SYN, SYN_COLOR)], loc='lower right')
    fig.tight_layout()
    fig.savefig(OUT / 'bc_switch_accuracy.png', dpi=200)
    plt.close(fig)


def f1_vs_rho():
    runs = [(0., load('val_rho00')), (.5, load('val_rho05')), (.9, load('val_rho09'))]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, syn in zip(axes, SYN):
        for m, label, color, marker in METHODS:
            vals = [pick(rows, 'f1', dataset=syn, method=m, rho_eval=rho) for rho, rows in runs]
            mean = [v.mean() for v in vals]
            ax.errorbar([r for r, _ in runs], mean, yerr=[v.std(ddof=1) for v in vals],
                        label=label, color=color, marker=marker, markersize=8, lw=2, capsize=3)
            print('rho', syn, m, [len(v) for v in vals], [round(float(x), 1) for x in mean])
        ax.set_title(syn)
        ax.set_xticks([0, .5, .9])
        ax.set_xlabel('Mức tương quan ρ')
        ax.set_ylim(0, 100)
    axes[0].set_ylabel('F1 chọn đặc trưng (%)')
    axes[0].legend(loc='lower left')
    fig.tight_layout()
    fig.savefig(OUT / 'bc_f1_theo_tuong_quan.png', dpi=200)
    plt.close(fig)


def lambda_sweep():
    runs = {}
    for f in (ROOT / 'results' / 'lambda_sweep').glob('lam_*/metrics.jsonl'):
        lam = json.loads((f.parent / 'config.json').read_text())['lmbda']
        runs[lam] = [json.loads(x) for x in f.read_text().splitlines() if x]
    if len(runs) < 4:
        print('Bỏ qua hình lambda: chưa có đủ kết quả trong results/lambda_sweep/')
        return
    lams = sorted(runs)
    panels = [('f1', 'F1 chọn đặc trưng (%)', 1), ('auc', 'ROC AUC', 1),
              ('selected', 'Tỉ lệ đặc trưng được chọn (%)', 100)]
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.5), sharex=True, sharey='row')
    for col, syn in enumerate(SYN):
        axes[0, col].set_title(syn)
        axes[2, col].set_xlabel('Hệ số phạt độ thưa λ')
        for row, (key, _, scale) in enumerate(panels):
            for m, label, color, marker in METHODS:
                y = [scale * pick(runs[l], key, dataset=syn, method=m).mean() for l in lams]
                axes[row, col].plot(lams, y, label=label, color=color, marker=marker, lw=2)
    for row, (_, name, _) in enumerate(panels):
        axes[row, 0].set_ylabel(name)
    axes[0, 0].legend(loc='lower center')
    fig.tight_layout()
    fig.savefig(OUT / 'bc_quet_lambda.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    switch_box()
    f1_vs_rho()
    lambda_sweep()
