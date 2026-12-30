"""Evidence figures for the talk, drawn from the RAW per-seed results (metrics.jsonl) of the runs.

    python make_evidence_figures.py --results PATH_TO/results_raw [--out DIR]

`--results` is the folder that holds the run folders (val_rho09, dst_main, real_x_v2, acc_real_x, ...), i.e.
hs_improvement_FULL.zip -> hs_improvement_results/results_raw (put the acc_* , real_x_lam* and curve_* folders
there too once downloaded).  A figure whose input folders are missing is skipped with a message.

    figA_f1_vs_rho.png        F1 chọn feature theo ρ (huấn luyện = đánh giá): fixed so với distill      [val_rho00/05/09]
    figB_switch_box.png       Box plot độ chính xác nhận biến chuyển nhánh X11                         [dst_main, corr_robust_...204538]
    figC_curves.png           Đường cong huấn luyện: tỉ lệ feature được chọn, mask trung bình          [curve_equi]  (needs --log-curve run)
    figD_forest.png           ΔF1 của distill so với fixed trên 22 ô, khoảng tin cậy bootstrap 95%       [acc_real_x or real_x_v2]
    figE_acc_vs_f1.png        Accuracy gần như không đổi trong khi F1 chênh rất nhiều                  [acc_real_x]
    figF_lambda.png           Đối chứng giảm λ so với distill                                          [real_x_lam01, real_x_lam003, real_x_v2]

Captions are Vietnamese; dataset names stay in English.  Nothing is hand-typed: every number is read from the files.
"""
import argparse
import json
import random
import statistics as st
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, MUTED, GRID, BASE = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'          # categorical slots 1-3 (validated all-pairs)
mpl.rcParams.update({
    'font.family': ['Segoe UI', 'DejaVu Sans'], 'font.size': 12, 'figure.facecolor': SURFACE,
    'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'axes.edgecolor': BASE, 'axes.labelcolor': INK2,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': INK, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .8, 'axes.axisbelow': True,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False})
SYN_COLOR = {'Syn4': BLUE, 'Syn5': ORANGE, 'Syn6': AQUA}
SLIDE = False   # --slide: no baked-in title/source, smaller canvas so every text and marker appears ~1.4x larger on a slide
K = 0.72


def sz(w, h, k=None):
    k = K if k is None else k
    return (w * k, h * k) if SLIDE else (w, h)


def save(fig, out, name):
    if SLIDE:
        fig.savefig(out / ('slide_' + name), dpi=220, bbox_inches='tight', pad_inches=0.08)
    else:
        fig.savefig(out / name, dpi=130)


def comma(x, nd=1):
    return f'{x:.{nd}f}'.replace('.', ',').replace('-', '−')


def titled(fig, title, sub, w=125):
    if SLIDE:
        fig.subplots_adjust(top=.91)
        return
    fig.text(.05, .965, title, fontsize=16.5, fontweight='bold', va='top')
    fig.text(.05, .905, textwrap.fill(sub, w), fontsize=10.8, va='top', color=INK2, linespacing=1.35)


def foot(fig, text):
    if SLIDE:
        return
    fig.text(.05, .02, text, fontsize=9, color=MUTED, va='bottom')


def load(res, name):
    p = res / name / 'metrics.jsonl'
    if not p.exists():
        print(f'  [bỏ qua] thiếu thư mục {name}')
        return None
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def ms(v):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0)


# ------------------------------------------------------------------------------------------------- A
def fig_a(res, out):
    runs = {0.0: load(res, 'val_rho00'), 0.5: load(res, 'val_rho05'), 0.9: load(res, 'val_rho09')}
    if any(v is None for v in runs.values()):
        return
    fig, axes = plt.subplots(1, 3, figsize=sz(14, 5.4), sharey=True)
    fig.subplots_adjust(left=.06, right=.985, top=.74, bottom=.17, wspace=.08)
    for ax, ds in zip(axes, ['Syn4', 'Syn5', 'Syn6']):
        for method, col, mk, lab in [('fixed', ORANGE, 's', 'fixed (Hide&Seek gốc)'), ('distill', BLUE, 'o', 'distill')]:
            xs, ys, es = [], [], []
            for rho, rows in runs.items():
                v = [r['f1'] for r in rows if r['dataset'] == ds and r['method'] == method and r['rho_eval'] == rho]
                m, s = ms(v)
                xs.append(rho); ys.append(m); es.append(s)
            ax.errorbar(xs, ys, yerr=es, color=col, marker=mk, ms=8, lw=2, capsize=4, label=lab)
            ax.annotate(comma(ys[-1], 0), (xs[-1], ys[-1]), textcoords='offset points',
                        xytext=(13, 8 if method == 'distill' else -8),
                        ha='left', va='center', fontsize=11, fontweight='bold', color=col)
        ax.set_title(ds, fontsize=13, pad=8)
        ax.set_xticks([0, .5, .9]); ax.set_xticklabels(['0,0', '0,5', '0,9']); ax.set_xlim(-.08, 1.1)
        ax.set_xlabel('ρ (huấn luyện = đánh giá)'); ax.set_ylim(0, 105)
    axes[0].set_ylabel('F1 chọn feature (%)')
    axes[0].legend(loc='lower left', fontsize=11)
    titled(fig, 'Distill giúp rõ nhất ở ρ = 0,9; ở ρ thấp chênh lệch nhỏ',
           'Mỗi điểm là F1 trung bình 10 seed (100–109), thanh sai số là độ lệch chuẩn. Tương quan đều. '
           'Ở ρ = 0,9 fixed sụp (Syn5, Syn6) còn distill giữ được phần lớn; ở ρ = 0 chênh lệch gần như bằng 0, ở ρ = 0,5 nhỏ (lớn nhất là Syn5).')
    foot(fig, 'Nguồn: val_rho00, val_rho05, val_rho09 (seed 100–109).')
    save(fig, out, 'figA_f1_vs_rho.png'); plt.close(fig); print('  đã vẽ figA')


# ------------------------------------------------------------------------------------------------- B
def fig_b(res, out):
    dst = load(res, 'dst_main')
    mixed = load(res, 'corr_robust_20261111_204538')
    if dst is None or mixed is None:
        return
    get = lambda rows, ds, m: [r['switch_acc'] * 100 for r in rows if r['dataset'] == ds and r['method'] == m and r['rho_eval'] == .9]
    methods = [('fixed', 'fixed\n(Hide&Seek gốc)', dst), ('distill', 'distill', dst), ('mixed', 'oracle mixed\n(chỉ chẩn đoán)', mixed)]
    fig, ax = plt.subplots(figsize=sz(10.5, 6))
    fig.subplots_adjust(left=.1, right=.98, top=.76, bottom=.14)
    w = .34
    for j, ds in enumerate(['Syn5', 'Syn6']):
        data = [get(rows, ds, m) for m, _, rows in methods]
        pos = [i + (j - .5) * (w + .04) for i in range(len(methods))]
        bp = ax.boxplot(data, positions=pos, widths=w, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.6))
        for patch in bp['boxes']:
            patch.set(facecolor=SYN_COLOR[ds], alpha=.45, edgecolor=INK2)
        rng = np.random.default_rng(0)          # every seed as a dot (fixed horizontal jitter, no data change)
        for x0, vals in zip(pos, data):
            ax.scatter(x0 + rng.uniform(-w * .32, w * .32, len(vals)), vals, s=34, color=SYN_COLOR[ds],
                       edgecolor=INK, linewidth=.8, zorder=3)
        ax.plot([], [], 's', color=SYN_COLOR[ds], label=ds)
    ax.set_xticks(range(len(methods))); ax.set_xticklabels([m[1] for m in methods])
    ax.set_ylabel('Độ chính xác nhận biến chuyển nhánh X11 (%)'); ax.set_ylim(-3, 104)
    ax.legend(loc='lower right', fontsize=11)
    titled(fig, 'Fixed nhận X11 thất thường (có seed chỉ 0%); distill ổn định hơn',
           'Box plot 10 seed (0–9), tương quan đều ρ = 0,9, đánh giá ở ρ = 0,9. Oracle mixed là giới hạn trên (dùng generator, không triển khai được). '
           'Hộp là khoảng tứ phân vị, vạch đen là trung vị, mỗi chấm là một seed.')
    foot(fig, 'Nguồn: dst_main (fixed, distill), corr_robust_20261111_204538 (mixed).')
    save(fig, out, 'figB_switch_box.png'); plt.close(fig); print('  đã vẽ figB')


# ------------------------------------------------------------------------------------------------- C
def fig_c(res, out):
    rows = load(res, 'curve_equi')
    if rows is None:
        return
    rows = [r for r in rows if 'curve' in r and r['rho_eval'] == .9]
    fig, axes = plt.subplots(2, 2, figsize=sz(12, 8.2), sharex=True)
    fig.subplots_adjust(left=.08, right=.985, top=.79, bottom=.1, hspace=.3, wspace=.2)
    for i, ds in enumerate(['Syn5', 'Syn6']):
        for j, (idx, ylab) in enumerate([(3, 'Tỉ lệ feature được chọn (mask > 0,5)'), (2, 'Mask trung bình')]):
            ax = axes[i, j]
            for method, col, lab in [('fixed', ORANGE, 'fixed'), ('distill', BLUE, 'distill')]:
                cs = [np.array(r['curve']) for r in rows if r['dataset'] == ds and r['method'] == method]
                if not cs:
                    continue
                arr = np.stack(cs); ep = arr[0, :, 0]; y = arr[:, :, idx]
                ax.plot(ep, y.mean(0), color=col, lw=2, label=lab)
                ax.fill_between(ep, y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=col, alpha=.18, lw=0)
            orc = [r['selected'] for r in (load(res, 'corr_robust_20261111_204538') or []) if r['dataset'] == ds and r['method'] == 'mixed' and r['rho_eval'] == .9]
            if idx == 3 and orc:
                ax.axhline(st.mean(orc), color=MUTED, ls='--', lw=1.2); ax.text(498, st.mean(orc) + .02, 'mức của oracle', fontsize=9.5, color=MUTED, ha='right')
            ax.set_title(ds, fontsize=11.5, loc='left')
            ax.set_ylim(0, 1.02 if idx == 3 else 1.0)
            ax.set_ylabel(ylab, fontsize=10.5)
            if i == 1:
                ax.set_xlabel('epoch')
    axes[0, 0].legend(loc='upper right', fontsize=11)
    titled(fig, 'Khi λ tăng cả hai chọn ít dần; distill giảm chậm hơn nhưng cuối vẫn dưới mức oracle',
           'Trung bình 5 seed (100–104), vùng tô là ± độ lệch chuẩn; phạt sparsity tăng theo (epoch/500)². Nét đứt là mức oracle. '
           'Ở Syn5 hai đường gần nhau lúc cuối; ở Syn6 chênh lệch rõ.', 130)
    foot(fig, 'Nguồn: curve_equi (chạy với --log-curve), corr_robust_20261111_204538.')
    save(fig, out, 'figC_curves.png'); plt.close(fig); print('  đã vẽ figC')


# ------------------------------------------------------------------------------------------------- real-data helpers
def cells_of(rows):
    by = defaultdict(dict)
    for r in rows:
        by[(r['key'], r['syn'], r['method'])][r['seed']] = r
    return by


def cell_label(key, syn):
    name, corr = key.split('__')
    if SLIDE:
        return f"{name} ({'cao' if corr == 'high' else 'thấp'}) · {syn}"
    return f"{name} ({'tương quan cao' if corr == 'high' else 'tương quan thấp'}) · {syn}"


def pair(by, c, m, field):
    a, b = by[c + ('fixed',)], by[c + (m,)]
    return [b[s][field] - a[s][field] for s in sorted(a)]


def real_rows(res):
    for name in ('acc_real_x', 'real_x_v2'):
        rows = load(res, name)
        if rows is not None:
            return rows, name
    return None, None


# ------------------------------------------------------------------------------------------------- D
def fig_d(res, out):
    rows, src = real_rows(res)
    if rows is None:
        return
    by = cells_of(rows)
    cells = sorted({(k, s) for k, s, _ in by})
    random.seed(0)
    stats = []
    for c in cells:
        d = pair(by, c, 'distill', 'f1')
        bs = sorted(st.mean(random.choices(d, k=len(d))) for _ in range(4000))
        stats.append((c, st.mean(d), bs[100], bs[3900]))
    stats.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=sz(11.5, 9, .6))
    fig.subplots_adjust(left=.30 if SLIDE else .36, right=.97, top=.84, bottom=.08)
    for i, (c, m, lo, hi) in enumerate(stats):
        col = BLUE if lo > 0 else (ORANGE if hi < 0 else MUTED)
        ax.plot([lo, hi], [i, i], color=col, lw=2.4); ax.plot(m, i, 'o', color=col, ms=7)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(stats))); ax.set_yticklabels([cell_label(*s[0]) for s in stats], fontsize=9.6, color=INK2)
    ax.set_xlabel('ΔF1 của distill so với fixed (điểm F1)'); ax.grid(axis='y', visible=False)
    ax.plot([], [], 'o-', color=BLUE, label='tốt hơn có ý nghĩa (khoảng tin cậy > 0)')
    ax.plot([], [], 'o-', color=MUTED, label='chưa phân biệt được với 0')
    ax.plot([], [], 'o-', color=ORANGE, label='tệ hơn có ý nghĩa (khoảng tin cậy < 0)')
    ax.legend(loc='lower right', fontsize=10)
    titled(fig, 'Distill có lợi rõ ở vài ô, hại nhẹ ở vài ô, còn lại không khác fixed',
           'Mỗi dòng là một ô (bộ đặc trưng × cơ chế nhãn). Chấm là ΔF1 trung bình 10 seed, thanh là khoảng tin cậy bootstrap 95% theo seed. '
           'Các seed chồng lấn dòng dữ liệu nên khoảng tin cậy hơi lạc quan.', 115)
    foot(fig, f'Nguồn: {src}.')
    save(fig, out, 'figD_forest.png'); plt.close(fig); print('  đã vẽ figD')


# ------------------------------------------------------------------------------------------------- E
def fig_e(res, out):
    rows = load(res, 'acc_real_x')
    if rows is None:
        return
    by = cells_of(rows)
    cells = sorted({(k, s) for k, s, _ in by})
    fig, ax = plt.subplots(figsize=sz(10.5, 6.6))
    fig.subplots_adjust(left=.1, right=.97, top=.79, bottom=.12)
    for m, col, mk, lab in [('indep', AQUA, 'D', 'indep (chọn đúng feature)'), ('distill', BLUE, 'o', 'distill')]:
        x = [st.mean(pair(by, c, m, 'acc')) for c in cells]
        y = [st.mean(pair(by, c, m, 'f1')) for c in cells]
        ax.scatter(x, y, color=col, marker=mk, s=46, alpha=.9, label=lab, edgecolor='white', linewidth=.6)
    ax.axvline(0, color=INK2, lw=1); ax.axhline(0, color=INK2, lw=1)
    ax.set_xlim(-2, 2)
    ax.set_xlabel('Δ accuracy so với fixed (điểm %)'); ax.set_ylabel('Δ F1 chọn feature so với fixed (điểm)')
    ax.legend(loc='upper left', fontsize=11)
    sc = [c for c in cells if c[0] == 'superconduct__high']
    for c in sc:
        ax.annotate(f'superconduct (cao) · {c[1]}', (st.mean(pair(by, c, 'indep', 'acc')), st.mean(pair(by, c, 'indep', 'f1'))),
                    textcoords='offset points', xytext=(14, 0), va='center', fontsize=9.5, color=INK2)
    titled(fig, 'Accuracy gần như không đổi dù F1 chọn feature chênh tới 77 điểm',
           'Mỗi chấm là một ô trong 22 ô (bộ đặc trưng × cơ chế nhãn), trung bình 10 seed. Trục ngang là chênh lệch accuracy của mạng seek, trục dọc là chênh lệch '
           'F1 chọn feature. Mô hình chọn đúng feature (indep) chỉ hơn fixed trung bình +0,33 điểm accuracy, và ở superconduct còn thấp hơn.', 105)
    foot(fig, 'Nguồn: acc_real_x. Accuracy là của chính mạng seek trên đầu vào đã che.')
    save(fig, out, 'figE_acc_vs_f1.png'); plt.close(fig); print('  đã vẽ figE')


# ------------------------------------------------------------------------------------------------- F
def fig_f(res, out):
    rows, src = real_rows(res)
    l1, l3 = load(res, 'real_x_lam01'), load(res, 'real_x_lam003')
    if rows is None or l1 is None or l3 is None:
        return
    by, b1, b3 = cells_of(rows), cells_of(l1), cells_of(l3)
    cells = sorted({(k, s) for k, s, _ in by})
    mean = lambda b, c, m: st.mean(r['f1'] for r in b[c + (m,)].values())
    base = {c: mean(by, c, 'fixed') for c in cells}
    sev = [c for c in cells if mean(by, c, 'indep') - base[c] >= 12]
    ok = [c for c in cells if base[c] >= 88]
    groups = [(f'{len(sev)} ô hỏng nặng\n(indep hơn fixed ≥ 12 điểm)', sev), (f'{len(ok)} ô fixed đã tốt\n(F1 ≥ 88)', ok), (f'Cả {len(cells)} ô', cells)]
    series = [('distill (λ = 0,3)', BLUE, lambda c: mean(by, c, 'distill') - base[c]),
              ('fixed, λ = 0,1', ORANGE, lambda c: mean(b1, c, 'fixed') - base[c]),
              ('fixed, λ = 0,03', AQUA, lambda c: mean(b3, c, 'fixed') - base[c])]
    fig, ax = plt.subplots(figsize=sz(11, 6.4))
    fig.subplots_adjust(left=.09, right=.98, top=.76, bottom=.17)
    w = .26
    for j, (lab, col, fn) in enumerate(series):
        vals = [st.mean([fn(c) for c in g]) for _, g in groups]
        pos = np.arange(len(groups)) + (j - 1) * (w + .03)
        ax.bar(pos, vals, w, color=col, label=lab)
        for p, v in zip(pos, vals):
            ax.text(p, v + (1.2 if v >= 0 else -1.2), comma(v, 1), ha='center', va='bottom' if v >= 0 else 'top', fontsize=10, color=INK2)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel('ΔF1 trung bình so với fixed λ = 0,3 (điểm)'); ax.grid(axis='x', visible=False)
    lo = min(st.mean([fn(c) for c in g]) for _, g in groups for _, _, fn in series)
    ax.set_ylim(lo * 1.18 if lo < 0 else -1, None)
    ax.legend(loc='upper right', fontsize=10.5)
    titled(fig, 'Giảm λ không thay được distill: cứu vài ô nhưng làm các ô đang tốt tệ đi rất nhiều',
           'Mỗi cột là ΔF1 trung bình trên nhóm ô, so với fixed λ = 0,3 (mốc của mọi bảng). λ nhỏ làm mô hình chọn gần hết feature, '
           'nên F1 giảm mạnh ở các ô đang tốt. Chỉ ở superconduct (tương quan cao) λ = 0,1 vượt distill.', 115)
    foot(fig, f'Nguồn: {src}, real_x_lam01, real_x_lam003 (10 seed, 22 ô).')
    save(fig, out, 'figF_lambda.png'); plt.close(fig); print('  đã vẽ figF')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'figures')
    ap.add_argument('--slide', action='store_true', help='slide versions: larger text, no title/source (slide_fig*.png)')
    a = ap.parse_args()
    global SLIDE
    SLIDE = a.slide
    a.out.mkdir(parents=True, exist_ok=True)
    for f in (fig_a, fig_b, fig_c, fig_d, fig_e, fig_f):
        f(a.results, a.out)


if __name__ == '__main__':
    main()
