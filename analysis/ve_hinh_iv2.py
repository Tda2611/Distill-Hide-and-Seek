"""Hình IV.2 của báo cáo: F1 và tỷ lệ chọn X11 theo rho (21 lần chạy mỗi điểm)."""
import csv
import io
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
with tarfile.open(root / 'goc/hide_seek_results_for_chat.tar.gz') as archive:
    member = archive.extractfile('reproduction/reports/scope/experiment3_correlated_by_dataset.csv')
    rows = list(csv.DictReader(io.TextIOWrapper(member, encoding='utf-8')))
assert len(rows) == 60 and all(int(r['runs']) == 21 for r in rows)

# màu, ký hiệu điểm, kiểu nét: mỗi bộ khác nhau cả ba nên in đen trắng vẫn đọc được
STYLE = {
    'Syn1': ('#0072B2', 'o', '-'),
    'Syn2': ('#E69F00', 's', '--'),
    'Syn3': ('#009E73', '^', ':'),
    'Syn4': ('#CC79A7', 'D', '-.'),
    'Syn5': ('#D55E00', 'v', (0, (5, 1))),
    'Syn6': ('#000000', 'X', '-'),
}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ds, (color, marker, line) in STYLE.items():
    group = sorted((r for r in rows if r['dataset'] == ds), key=lambda r: float(r['rho']))
    x = np.array([float(r['rho']) for r in group])
    y = np.array([float(r['F1_percent_mean']) for r in group])
    kw = dict(color=color, marker=marker, linestyle=line, lw=1.8, ms=7, label=ds,
              markerfacecolor='white' if ds in ('Syn1', 'Syn2', 'Syn3') else color,
              markeredgewidth=1.6)
    axes[0].plot(x, y, **kw)
    if ds in ('Syn5', 'Syn6'):
        sd = np.array([float(r['F1_percent_std']) for r in group])
        axes[0].fill_between(x, y - sd, y + sd, color=color, alpha=.09, lw=0)
    if ds in ('Syn4', 'Syn5', 'Syn6'):
        axes[1].plot(x, [float(r['switch_accuracy_percent_mean']) for r in group], **kw)
    print(ds, ' '.join(f"{float(r['rho']):.1f}:{float(r['F1_percent_mean']):.1f}" for r in group))

for ax in axes:
    ax.set_xticks(np.arange(0, 1, .1), [f'{v:.1f}'.replace('.', ',') for v in np.arange(0, 1, .1)])
    ax.grid(alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel('Hệ số tương quan ρ')
    ax.legend(loc='lower left', ncol=3, frameon=False, handlelength=3.2)
axes[0].set_title('(a) Khả năng chọn đúng đặc trưng', loc='left', fontweight='bold')
axes[0].set_ylabel('F1 trung bình (%)')
axes[0].set_ylim(35, 104)
axes[1].set_title('(b) Nhận diện biến chuyển mạch', loc='left', fontweight='bold')
axes[1].set_ylabel('Tỷ lệ chọn đúng X11 (%)')
axes[1].set_ylim(70, 102)
fig.suptitle('Hide&Seek khi tương quan tăng (21 lần chạy mỗi điểm)', fontweight='bold')
fig.tight_layout()

out = root / 'results/report_fix'
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / 'hinh_iv2.pdf')
fig.savefig(out / 'hinh_iv2.png', dpi=220)
