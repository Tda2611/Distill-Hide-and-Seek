"""Cases A-D, per-sample CSVs and one figure from results/runs/viz_one_seed. No training.

Selection rule (fixed): the smallest sample_id satisfying the criterion of each case.
"""
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent
RUN = OUT.parent / 'runs' / 'viz_one_seed'
METHODS = {'fixed': 'Hide&Seek', 'distill': 'Distill Hide&Seek'}
NAMES = [f'X{i}' for i in range(1, 12)]


def main():
    ev = {m: np.load(RUN / f'{m}_eval.npz') for m in METHODS}
    truth, x, y = ev['fixed']['truth'].astype(bool), ev['fixed']['x'], ev['fixed']['y']
    assert np.array_equal(x, ev['distill']['x']) and np.array_equal(truth, ev['distill']['truth'].astype(bool))
    n = len(x)

    st = {}
    for m, e in ev.items():
        b = e['binary_mask'].astype(bool)
        tp, fp, fn = (b & truth).sum(1), (b & ~truth).sum(1), (~b & truth).sum(1)
        st[m] = dict(b=b, soft=e['soft_mask'], proba=e['proba'], tp=tp, fp=fp, fn=fn,
                     tpr=tp / (tp + fn), fdr=fp / np.maximum(tp + fp, 1), f1=2 * tp / (2 * tp + fp + fn))
    a, d = st['fixed'], st['distill']

    recovered = (truth & ~a['b'] & d['b']).any(1) & (d['f1'] > a['f1'])
    criteria = {
        'A': ('Hide&Seek bỏ sót, Distill khôi phục được',
              'Distill chọn ít nhất một biến đúng mà Hide&Seek bỏ sót và F1 cao hơn', recovered),
        'B': ('Cả hai chọn đúng hoàn toàn', 'cả hai mặt nạ nhị phân trùng tập đúng',
              (a['b'] == truth).all(1) & (d['b'] == truth).all(1)),
        'C': ('Distill kém hơn', 'F1 của Distill thấp hơn Hide&Seek', d['f1'] < a['f1']),
        'D': ('Biến chuyển mạch X11', 'đúng một trong hai phương pháp chọn X11', a['b'][:, 10] != d['b'][:, 10]),
    }
    overall = dict(
        samples=n,
        distill_f1_higher=int((d['f1'] > a['f1']).sum()), equal=int((d['f1'] == a['f1']).sum()),
        distill_f1_lower=int((d['f1'] < a['f1']).sum()),
        x11_only_distill=int((d['b'][:, 10] & ~a['b'][:, 10]).sum()),
        x11_only_hide_and_seek=int((a['b'][:, 10] & ~d['b'][:, 10]).sum()),
        mean_f1={m: float(100 * s['f1'].mean()) for m, s in st.items()},
        x11_selected_pct={m: float(100 * s['b'][:, 10].mean()) for m, s in st.items()})

    def pick(mask):
        return [NAMES[i] for i in np.flatnonzero(mask)]

    cases, chosen = [], {}
    for key, (title, rule, ok) in criteria.items():
        entry = dict(case=key, title=title, selection_rule=rule, matching_samples=int(ok.sum()), total_samples=n)
        if ok.any():
            i = int(np.flatnonzero(ok)[0])
            chosen[key] = i
            low = bool(x[i, 10] < 0)
            entry.update(sample_id=i, x=x[i].tolist(), x11=float(x[i, 10]),
                         branch='U2 (X11 < 0)' if low else 'U3 (X11 >= 0)', y=int(y[i]),
                         ground_truth_mask=truth[i].astype(int).tolist())
            for m, s in st.items():
                entry[m] = dict(
                    soft_mask=s['soft'][i].tolist(), binary_mask=s['b'][i].astype(int).tolist(),
                    x_std=ev[m]['x_std'][i].tolist(), x_hat_std=ev[m]['x_hat_std'][i].tolist(),
                    z_std=ev[m]['z_std'][i].tolist(), predicted_proba=s['proba'][i].tolist(),
                    predicted_class=int(s['proba'][i].argmax()),
                    TP=int(s['tp'][i]), FP=int(s['fp'][i]), FN=int(s['fn'][i]),
                    TPR=float(s['tpr'][i]), FDR=float(s['fdr'][i]), F1=float(s['f1'][i]),
                    selected_correct=pick(s['b'][i] & truth[i]), selected_wrong=pick(s['b'][i] & ~truth[i]),
                    missed=pick(~s['b'][i] & truth[i]))
            entry['recovered_by_distill'] = pick(truth[i] & ~a['b'][i] & d['b'][i])
        cases.append(entry)
    (OUT / 'run_cases.json').write_text(
        json.dumps(dict(source='results/runs/viz_one_seed (Syn6, rho=0.9, seed 100, CPU)',
                        overall=overall, cases=cases), indent=2, ensure_ascii=False), encoding='utf-8')

    with open(OUT / 'run_sample_masks.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['method', 'sample_id', 'y', 'p_class1', *NAMES, *[f'truth_{c}' for c in NAMES],
                    *[f'soft_{c}' for c in NAMES], *[f'bin_{c}' for c in NAMES],
                    'TP', 'FP', 'FN', 'TPR', 'FDR', 'F1'])
        for m, s in st.items():
            for i in range(100):
                w.writerow([m, i, int(y[i]), s['proba'][i, 1], *x[i], *truth[i].astype(int), *s['soft'][i],
                            *s['b'][i].astype(int), s['tp'][i], s['fp'][i], s['fn'][i],
                            s['tpr'][i], s['fdr'][i], s['f1'][i]])

    t = np.load(RUN / 'teacher_soft_labels.npz')
    with open(OUT / 'teacher_soft_labels.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['beta', 'row', *[f'{c}_std' for c in NAMES], 'teacher_p_class1', 'rule_p_class1'])
        for b in np.unique(t['beta']):
            for k, i in enumerate(np.flatnonzero(t['beta'] == b)[:20]):
                w.writerow([b, k, *t['x_syn_std'][i], t['soft_label'][i, 1], t['rule_p_class1'][i]])

    fig, axes = plt.subplots(len(chosen), 1, figsize=(9, 2.05 * len(chosen)), layout='constrained')
    for ax, (key, i) in zip(np.atleast_1d(axes), chosen.items()):
        grid = np.array([truth[i].astype(float), a['soft'][i], d['soft'][i]])
        im = ax.imshow(grid, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        for r in range(3):
            for c in range(11):
                wrong = r > 0 and (grid[r, c] > .5) != truth[i, c]
                ax.text(c, r, f'{grid[r, c]:.0f}' if r == 0 else f'{grid[r, c]:.2f}'.replace('.', ','),
                        ha='center', va='center', fontsize=8.5, color='white' if grid[r, c] > .55 else '#1a1a1a')
                if wrong:
                    ax.add_patch(Rectangle((c - .46, r - .43), .92, .86, fill=False, ec='#d03b3b', lw=2))
        ax.set_xticks(range(11), NAMES)
        ax.set_yticks(range(3), ['Tập đúng', *[f'{METHODS[m]} (F1 {100 * st[m]["f1"][i]:.0f}%)'.replace('.', ',')
                                              for m in METHODS]], fontsize=9)
        ax.tick_params(length=0)
        x11 = f'{x[i, 10]:.2f}'.replace('.', ',')
        ax.set_title(f'{key}. {criteria[key][0]} (mẫu {i}, X11 = {x11})', fontsize=10, loc='left')
    bar = fig.colorbar(im, ax=axes, shrink=.5, label='Giá trị mặt nạ (viền đỏ: chọn sai ở ngưỡng 0,5)')
    bar.ax.yaxis.set_major_formatter(lambda v, _: f'{v:.1f}'.replace('.', ','))
    fig.savefig(OUT / 'hinh_mat_na_theo_mau.png', dpi=220)
    print(json.dumps(overall, indent=1))
    for c in cases:
        print(c['case'], c['matching_samples'], c.get('sample_id'), c.get('recovered_by_distill'))


if __name__ == '__main__':
    main()
