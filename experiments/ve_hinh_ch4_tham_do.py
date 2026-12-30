"""Gộp Hình 8, 9, 10 (chương IV) thành một hình ba bảng. Số lấy đúng như trong báo cáo."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'figures_report'
BASE, ALT = '#2a78d6', '#eb6834'
plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})

# (tiêu đề, nhãn mốc, nhãn biến thể, F1 mốc, F1 biến thể, chữ mốc, chữ biến thể)
PANELS = [
    ('(a) Trung bình nhiều\nmặt nạ, Syn6', 'Mô hình đơn\ntốt nhất', 'Tổ hợp\nmặt nạ', 77, 59, '≈77', '59–62'),
    ('(b) Thay bộ chọn bằng\nVIBMask, Syn5', 'Hide&Seek', 'VIBMask', 97.0, 83.4, '97,0', '83,4'),
    ('(c) Mô phỏng cổng\nRZZ, Syn6, ρ = 0,9', 'Đối chứng\ncổ điển', 'Mô phỏng\nRZZ', 12.74, 12.75, '12,74', '12,75'),
]

fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.7), sharey=True)
for ax, (title, a, b, va, vb, ta, tb) in zip(axes, PANELS):
    ax.bar([0, 1], [va, vb], width=.6, color=[BASE, ALT])
    top = [va, vb]
    if tb == '59–62':  # khoảng kết quả 59-62
        ax.bar(1, 3, width=.6, bottom=59, color=ALT, alpha=.4)
        top[1] = 62
    for x, (y, text) in enumerate(zip(top, [ta, tb])):
        ax.text(x, y + 2, text, ha='center', va='bottom', fontweight='bold')
    ax.set_title(title, fontsize=9)
    ax.set_xticks([0, 1], [a, b])
    ax.set_ylim(0, 110)
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.grid(True, alpha=.3)
    ax.set_axisbelow(True)
axes[0].set_ylabel('F1 chọn đặc trưng (%)')
fig.tight_layout(w_pad=1)
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'ch4_thu_nghiem_ban_dau.{ext}', dpi=250)
