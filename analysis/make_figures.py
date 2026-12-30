"""Figures for the report / talk, drawn from the numbers recorded in the report document.

Static PNGs (16:9) for slides.  Palette = slots 1-2 of the reference categorical palette
(validated: worst adjacent CVD dE 24.7, normal-vision 33.6) on a light surface; everything
else in neutral ink.  All numbers are copied from the report tables (main tab, Phu luc B and
the decomposition in Ket qua 4); nothing is recomputed here.

    python make_figures.py        # writes fig1..fig4 *.png next to this file
"""
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'figures'
SURFACE, INK, INK2, MUTED = '#fcfcfb', '#0b0b0b', '#52514e', '#898781'
GRID, BASE = '#e1e0d9', '#c3c2b7'
BLUE, ORANGE, BLUE_LIGHT = '#2a78d6', '#eb6834', '#9ec5f4'
GRAY_LINES = ['#898781', '#a7a59d', '#c3c2b7']

mpl.rcParams.update({
    'font.family': ['Segoe UI', 'DejaVu Sans'], 'font.size': 12,
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': BASE, 'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0,
})


def comma(x, nd=1):
    return f'{x:.{nd}f}'.replace('.', ',').replace('-', '−')


SLIDE = '--slide' in __import__('sys').argv   # slide versions: no baked-in title/source, smaller canvas (text ~1.3x larger)
K = 1.0


def fsz(w, h):
    return (w * K, h * K) if SLIDE else (w, h)


def save(fig, name):
    if SLIDE:
        fig.savefig(OUT / ('slide_' + name), dpi=220, bbox_inches='tight', pad_inches=0.08)
    else:
        fig.savefig(OUT / name, dpi=200)


def titled(fig, title, sub):
    if SLIDE:
        fig.subplots_adjust(top=.93)
        return
    fig.text(0.055, 0.955, title, fontsize=17, fontweight='bold', va='top', ha='left', color=INK)
    fig.text(0.055, 0.893, textwrap.fill(sub, 118), fontsize=11, va='top', ha='left', color=INK2, linespacing=1.35)


def foot(fig, text):
    if SLIDE:
        return
    fig.text(0.055, 0.025, text, fontsize=9.5, va='bottom', ha='left', color=MUTED)


# ----------------------------------------------------------------------------- fig 1
# (subset, mean |corr| of the 11 columns, gap indep - fixed on Syn5, on Syn6)
GAP = [('superconduct cao', .876, 76.8, 71.1), ('Ailerons cao', .415, 20.1, 19.3),
       ('house_sales cao', .315, 14.2, 18.6), ('elevators cao', .276, 12.4, 19.6),
       ('house_16H cao', .269, .8, 6.5), ('Higgs cao', .245, .5, 4.1),
       ('house_16H thấp', .218, 4.7, 4.9), ('elevators thấp', .210, 1.6, 7.5),
       ('Ailerons thấp', .177, 1.1, .8), ('superconduct thấp', .141, .1, 11.2),
       ('Higgs thấp', .018, -1.7, 1.8)]


def fig1():
    fig, ax = plt.subplots(figsize=fsz(10, 5.6))
    fig.subplots_adjust(left=.09, right=.96, top=.80, bottom=.16)
    x = np.array([g[1] for g in GAP])
    # Syn5 = circle, Syn6 = diamond: a second channel besides colour, and overlapping points stay visible
    for col, idx, name, mk, sz in ((BLUE, 2, 'Syn5', 'o', 74), (ORANGE, 3, 'Syn6', 'D', 46)):
        ax.scatter(x, [g[idx] for g in GAP], s=sz, marker=mk, color=col, edgecolor=SURFACE, linewidth=1.4,
                   zorder=3, label=name)
    ax.axhline(0, color=BASE, linewidth=1, zorder=1)
    lab = {  # name: (dx, dy, ha, value index used for the anchor)
        'superconduct cao': (-.014, -1, 'right', 2), 'Ailerons cao': (.014, 0.5, 'left', 2),
        'house_sales cao': (.016, -0.5, 'left', 2), 'elevators cao': (-.014, 3.0, 'right', 3),
        'superconduct thấp': (0.0, 4.2, 'center', 3), 'Higgs thấp': (.016, -1.2, 'left', 2)}
    for name, xx, g5, g6 in GAP:
        if name in lab:
            dx, dy, ha, idx = lab[name]
            ax.text(xx + dx, (g5 if idx == 2 else g6) + dy, name, fontsize=11, color=INK2, ha=ha, va='center')
    ax.set_xlim(-.02, .95)
    ax.set_ylim(-6, 82)
    ax.set_xlabel('Tương quan tuyệt đối trung bình của 11 cột (sau biến đổi theo hạng)')
    ax.set_ylabel('Khoảng cách F1: indep − fixed (điểm)')
    ax.set_xticks([0, .2, .4, .6, .8])
    ax.set_xticklabels([comma(v, 1) for v in (0, .2, .4, .6, .8)])
    ax.legend(loc='upper center', frameon=False, ncol=2, bbox_to_anchor=(.5, 1.0), fontsize=11, labelcolor=INK2)
    ax.text(.945, 40, 'Spearman +0,79 (p = 0,004)\ntrung bình hai Syn, n = 11', fontsize=11, color=INK2, ha='right', va='center')
    titled(fig, 'Baseline hỏng nặng hơn khi tương quan cao, nhưng quan hệ không chặt',
           'Mỗi điểm là một bộ 11 cột đặc trưng thật; Syn5 và Syn6 cùng bộ cột. Khoảng cách lớn = selector huấn luyện trên dữ liệu thật kém xa mô hình huấn luyện độc lập.')
    foot(fig, 'Nguồn: báo cáo, Kết quả 3 và Phụ lục B. 10 seed mỗi điểm; nhãn Syn sinh trên đặc trưng thật.')
    save(fig, 'fig1_gap_vs_correlation.png')
    plt.close(fig)


# ----------------------------------------------------------------------------- fig 2
SHARE = [25, 50, 70, 80, 90, 100]
F1_S5 = [95.7, 96.3, 82.0, 68.2, 40.8, 41.1]
F1_S6 = [95.2, 91.3, 88.0, 73.2, 50.5, 30.7]


def fig2():
    fig, ax = plt.subplots(figsize=fsz(10, 5.6))
    fig.subplots_adjust(left=.09, right=.93, top=.80, bottom=.16)
    for col, ys, name in ((BLUE, F1_S5, 'Syn5'), (ORANGE, F1_S6, 'Syn6')):
        ax.plot(SHARE, ys, color=col, linewidth=2, marker='o', markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=1.6, label=name, zorder=3)
    for xx, y5, y6 in zip(SHARE, F1_S5, F1_S6):
        if xx in (50, 100):
            hi, lo = (y5, y6) if y5 >= y6 else (y6, y5)
            hc, lc = (BLUE, ORANGE) if y5 >= y6 else (ORANGE, BLUE)
            ax.text(xx, hi + 3.2, comma(hi), color=INK2, fontsize=11, ha='center', va='bottom')
            ax.text(xx, lo - 3.2, comma(lo), color=INK2, fontsize=11, ha='center', va='top')
    ax.annotate('trộn {0; 0,3; 0,6; 0,9}', xy=(25, 87.5), fontsize=10.5, color=MUTED, ha='center', va='center')
    ax.set_xlim(18, 107)
    ax.set_ylim(15, 108)
    ax.set_xticks(SHARE)
    ax.set_xticklabels([f'{v}%' for v in SHARE])
    ax.set_xlabel('Tỉ lệ dòng ρ = 0,9 trong dữ liệu huấn luyện (phần còn lại ít tương quan hơn)')
    ax.set_ylabel('F1 chọn feature (%), đánh giá ở ρ = 0,9')
    ax.legend(loc='lower left', frameon=False, ncol=2, fontsize=11, labelcolor=INK2, bbox_to_anchor=(.0, .02))
    titled(fig, 'Cho selector thấy dữ liệu ít tương quan hơn có nhãn đúng thì F1 hồi phục dần',
           'Tương quan đều, cùng tổng 10.000 dòng huấn luyện; phần còn lại là dữ liệu ρ = 0 (trừ điểm 25%). Đây là oracle: nhãn sinh lại từ cơ chế thật.')
    foot(fig, 'Nguồn: báo cáo, Kết quả 1 (đáp ứng theo liều), seed 0–9. Hồi phục dần, không phải một ngưỡng đột ngột.')
    save(fig, 'fig2_dose_response.png')
    plt.close(fig)


# ----------------------------------------------------------------------------- fig 3
BETAS = [0, .33, .66, .9]
TEACHER = [('superconduct cao', [.271, .206, .132, .073], BLUE, 2.4),
           ('Ailerons cao', [.229, .200, .159, .116], ORANGE, 2.4),
           ('elevators cao', [.184, .159, .129, .100], GRAY_LINES[0], 1.6),
           ('house_sales cao', [.160, .144, .127, .112], GRAY_LINES[1], 1.6),
           ('Higgs thấp', [.106, .106, .106, .105], GRAY_LINES[2], 1.6)]


def fig3():
    fig, ax = plt.subplots(figsize=fsz(10, 5.6))
    fig.subplots_adjust(left=.09, right=.96, top=.80, bottom=.16)
    for name, ys, col, lw in TEACHER:
        ax.plot(BETAS, ys, color=col, linewidth=lw, marker='o', markersize=7, markeredgecolor=SURFACE,
                markeredgewidth=1.4, zorder=3)
        # labels sit above the first point, where the five lines are well separated
        below = name == 'house_sales cao'  # keeps it clear of the elevators line just above
        ax.annotate(name, xy=(0, ys[0]), xytext=(9, -8 if below else 7), textcoords='offset points',
                    fontsize=11, color=INK2, ha='left', va='top' if below else 'bottom')
    ax.set_xlim(-.04, .94)
    ax.set_ylim(0, .30)
    ax.set_xticks(BETAS)
    ax.set_xticklabels([comma(b, 2) if b not in (0,) else '0' for b in BETAS])
    ax.set_xlabel('β của điểm giả (0 = đầu vào độc lập; 0,9 = gần phân phối dữ liệu thật)')
    ax.set_ylabel('Sai số nhãn teacher so với P(y = 1) thật')
    ax.set_yticklabels([comma(v, 2) for v in ax.get_yticks()])
    titled(fig, 'Tương quan càng cao, nhãn teacher càng sai đúng ở các điểm độc lập',
           'Sai số tuyệt đối trung bình của nhãn teacher trên đầu vào giả (trung bình 2 Syn, 3 seed). Đúng ở các điểm này lợi ích tiềm năng lại lớn nhất.')
    foot(fig, 'Nguồn: báo cáo, Kết quả 4. Higgs thấp (gần như không tương quan) phẳng theo β, nên không có gì để sửa.')
    save(fig, 'fig3_teacher_label_error.png')
    plt.close(fig)


# ----------------------------------------------------------------------------- fig 4
# (cell, ceiling = oracle - fixed, achieved = distill - fixed)
DECOMP = [('superconduct cao, Syn6', 65.7, 27.6), ('superconduct cao, Syn5', 65.2, 13.5),
          ('Ailerons cao, Syn5', 22.1, -.2), ('Ailerons cao, Syn6', 21.4, 1.2),
          ('elevators cao, Syn6', 20.5, 7.0), ('house_sales cao, Syn6', 16.0, 9.4),
          ('house_sales cao, Syn5', 15.6, 6.7), ('elevators cao, Syn5', 14.9, 2.3),
          ('superconduct thấp, Syn6', 12.8, -1.5), ('house_16H cao, Syn6', 8.1, 0.0),
          ('Benchmark ρ = 0,9, Syn6', 60.6, 31.7), ('Benchmark ρ = 0,9, Syn5', 47.3, 16.1)]


def fig4():
    fig, ax = plt.subplots(figsize=fsz(10, 6.2))
    fig.subplots_adjust(left=.27, right=.92, top=.74, bottom=.12)
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', visible=True)
    n = len(DECOMP)
    ys = np.arange(n)[::-1]
    h = .36
    for y, (name, ceil, got) in zip(ys, DECOMP):
        ax.barh(y + h / 2 + .02, ceil, height=h, color=BLUE_LIGHT, edgecolor='none', zorder=3)
        ax.barh(y - h / 2 - .02, got, height=h, color=BLUE, edgecolor='none', zorder=3)
        ax.text(ceil + .8, y + h / 2 + .02, comma(ceil), fontsize=9.5, color=INK2, va='center')
        ax.text(max(got, 0) + .8, y - h / 2 - .02, comma(got), fontsize=9.5, color=INK2, va='center')
    ax.axvline(0, color=BASE, linewidth=1, zorder=2)
    ax.set_yticks(ys)
    ax.set_yticklabels([d[0] for d in DECOMP], color=INK2, fontsize=11)
    ax.set_xlim(-3, 74)
    ax.set_xlabel('Điểm F1 so với fixed')
    ax.set_xticklabels([comma(v, 0) for v in ax.get_xticks()])
    handles = [mpl.patches.Patch(color=BLUE_LIGHT, label='Trần: dùng nhãn đúng cho cùng điểm giả (oracle)'),
               mpl.patches.Patch(color=BLUE, label='Đạt được: distill với nhãn teacher')]
    ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(-.02, 1.0), frameon=False, ncol=2,
              fontsize=10.5, labelcolor=INK2, handlelength=1.2, columnspacing=1.6)
    titled(fig, 'Distill chỉ lấy được một phần của trần cải thiện, và gần như không có ở Ailerons',
           'Mười ô thật có trần từ 8 điểm trở lên, cộng hai ô benchmark. Đạt được / trần: 21–59% ở phần lớn các ô, khoảng 0 ở Ailerons cao.')
    foot(fig, 'Nguồn: báo cáo, Kết quả 4. Nhãn oracle dùng gấp đôi lượng dữ liệu có nhãn, nên trần hơi lạc quan.')
    save(fig, 'fig4_ceiling_vs_achieved.png')
    plt.close(fig)


if __name__ == '__main__':
    fig1(); fig2(); fig3(); fig4()
    print('wrote', *sorted(p.name for p in OUT.glob('fig*.png')))
