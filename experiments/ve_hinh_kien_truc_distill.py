"""Vẽ lại Hình 14: kiến trúc chưng cất tri thức cho Hide&Seek."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / 'figures_report'
plt.rcParams.update({'font.size': 8.5, 'pdf.fonttype': 42, 'mathtext.fontset': 'cm'})
INK, TEAL, BLUE, ORANGE = '#22364a', '#0f7b6c', '#2a78d6', '#c4561f'

fig, ax = plt.subplots(figsize=(6.6, 3.7))
ax.set_xlim(0, 100)
ax.set_ylim(0, 56)
ax.axis('off')


def box(x, y, w, h, text, color=INK, fill='white'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.4',
                                ec=color, fc=fill, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', color=INK, linespacing=1.45)


def arrow(*pts, color=INK, style='-'):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-2],), ys[:-1] + (ys[-2],), color=color, lw=1, ls=style)
    ax.annotate('', xy=pts[-1], xytext=pts[-2],
                arrowprops={'arrowstyle': '-|>', 'color': color, 'lw': 1, 'ls': style,
                            'shrinkA': 0, 'shrinkB': 0})


# Hàng trên: tạo nhãn mềm
ax.text(0, 54, 'Bước 1. Tạo mẫu bổ sung và nhãn mềm', color=TEAL, fontweight='bold')
box(0, 42, 18, 8, 'Dữ liệu gốc\n$(x,\\ y)$')
box(29, 42, 23, 8, 'Mạng giáo viên\n(cố định sau khi học)', TEAL, '#eef7f5')
box(0, 30, 18, 8, 'Mẫu bổ sung\n$\\tilde{x}\\sim\\mathcal{N}(0,\\Sigma_\\beta)$', TEAL)
box(56, 30, 20, 8, 'Cặp bổ sung\n$(\\tilde{x},\\ q(\\tilde{x}))$', TEAL)
arrow((18, 46), (29, 46))
ax.text(23.5, 47, 'huấn luyện', ha='center', fontsize=7.5)
arrow((18, 34), (56, 34), color=TEAL)
arrow((40.5, 34), (40.5, 42), color=TEAL)
arrow((52, 46), (66, 46), (66, 38), color=TEAL)
ax.text(59.5, 47, 'nhãn mềm $q(\\tilde{x})$', ha='center', fontsize=7.5)
ax.text(0, 27.5, '$\\Sigma_\\beta=(1-\\beta)I+\\beta S$', fontsize=8)

# Hàng dưới: huấn luyện Hide&Seek
ax.text(24, 22.5, 'Bước 2. Huấn luyện Hide&Seek', color=BLUE, fontweight='bold')
box(0, 9, 18, 9, 'Trộn 1 : 1\n$(v,\\ u)$', BLUE)
box(24, 9, 17, 9, 'Mạng tạo\nmặt nạ', BLUE, '#eef4fc')
box(50, 9, 24, 9, 'Che đặc trưng\n$z=m\\odot v+(1-m)\\odot\\hat{v}$', BLUE)
box(81, 9, 19, 9, 'Mạng\ndự đoán', BLUE, '#eef4fc')
arrow((18, 13.5), (24, 13.5))
arrow((41, 13.5), (50, 13.5))
ax.text(45.5, 14.5, '$m$', ha='center')
arrow((74, 13.5), (81, 13.5))
ax.text(77.5, 14.5, '$z$', ha='center')
# đầu vào chưa che đi thẳng tới khối che
arrow((9, 18), (9, 20), (62, 20), (62, 18))
ax.text(36, 18.9 + 1.5, 'đầu vào $v$ chưa che', ha='center', fontsize=7.5)
box(52, 0, 20, 5, 'Giá trị thay thế $\\hat{v}$', INK)
arrow((62, 5), (62, 9))
box(81, 0, 19, 5, 'Hàm mất mát\n$\\ell(u,\\hat{y})+$ phạt $m$', ORANGE)
arrow((90.5, 9), (90.5, 5))
ax.text(92, 6.6, '$\\hat{y}$')

# Hai nguồn đổ vào bước trộn
arrow((4, 42), (4, 40), (-2.5, 40), (-2.5, 13.5), (0, 13.5))
arrow((66, 30), (66, 25), (14, 25), (14, 18), color=TEAL)
ax.set_xlim(-4, 101)
fig.subplots_adjust(0, 0, 1, 1)
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'ch4_kien_truc_distill.{ext}', dpi=250)
