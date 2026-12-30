"""Kiểm định t bắt cặp (một mẫu trên chênh lệch F1 chưng cất - bản gốc), hai phía, hiệu chỉnh Holm.

Chạy từ gốc repo:  python -X utf8 analysis/kiem_dinh_t.py
"""
import collections
import json
import math
import statistics as st
import tarfile
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[1] / 'results'
RES = ROOT / 'runs'


def paired(rows, keys):
    """{cấu hình: [chênh lệch F1 theo từng giá trị khởi tạo]}"""
    g = collections.defaultdict(dict)
    for r in rows:
        g[tuple(r[k] for k in keys), r['seed']][r['method']] = r['f1']
    out = collections.defaultdict(list)
    for (cfg, _), v in sorted(g.items()):
        if 'fixed' in v and 'distill' in v:
            out[cfg].append(v['distill'] - v['fixed'])
    return out


def ttest(d):
    n, m, s = len(d), st.mean(d), st.stdev(d)
    t = m / (s / math.sqrt(n))
    return n, m, s, t, 2 * stats.t.sf(abs(t), n - 1)


def holm(ps):
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def corrected(d, ratio):
    """t hiệu chỉnh Nadeau-Bengio cho chia train/test lặp lại: phương sai nhân (1/n + n_test/n_train)."""
    n, m, s = len(d), st.mean(d), st.stdev(d)
    t = m / (s * math.sqrt(1 / n + ratio))
    return n, m, s, t, 2 * stats.t.sf(abs(t), n - 1)


def show(title, groups, test=ttest):
    res = {k: test(v) for k, v in groups.items()}
    adj = holm([r[4] for r in res.values()])
    print(f'\n## {title}')
    for (k, (n, m, s, t, p)), q in zip(res.items(), adj):
        verdict = 'không có ý nghĩa' if q >= 0.05 else ('tăng' if m > 0 else 'giảm')
        print(f'{" ".join(k):32s} n={n} d={m:7.2f} s={s:6.2f} t={t:6.2f} p={p:.2g} holm={q:.2g}  {verdict}')


def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


rows = []
for name, label in [('val_rho09', 'đều'), ('cov_block', 'khối'), ('cov_toeplitz', 'Toeplitz')]:
    rows += [dict(r, cau_truc=label) for r in read(RES / name / 'metrics.jsonl') if r.get('rho_eval', 0.9) == 0.9]
show('Bảng IV.4, lambda = 0,3', paired(rows, ['cau_truc', 'dataset']))

with tarfile.open(ROOT / 'archives' / 'lambda_full_results.tar.gz') as tar:
    for lam in ('0.1', '0.3'):
        member = next(m for m in tar.getmembers() if m.name.endswith(f'lam{lam}/metrics.jsonl'))
        lines = tar.extractfile(member).read().decode('utf-8').splitlines()
        show(f'Syn1-Syn6, tương quan đều, lambda = {lam}', paired([json.loads(x) for x in lines], ['dataset']))

real = paired(read(RES / 'real_x_v2' / 'metrics.jsonl'), ['key', 'syn'])
cfg = json.loads((RES / 'real_x_v2' / 'config.json').read_text(encoding='utf-8'))
ratio = cfg['val_n'] / cfg['train_n']
show(f'Đặc trưng thực, t hiệu chỉnh (n_test/n_train = {ratio})', real, lambda d: corrected(d, ratio))

# So sánh qua nhiều bộ dữ liệu (Demšar 2006): mỗi bộ một số, kiểm định Wilcoxon
by_data = collections.defaultdict(list)
for (key, syn), v in real.items():
    by_data[key.split('__')[0]].append(st.mean(v))
means = {k: st.mean(v) for k, v in by_data.items()}
print('\n## Trung bình theo bộ dữ liệu', {k: round(v, 2) for k, v in means.items()})
print(f'Wilcoxon, {len(means)} bộ: p = {stats.wilcoxon(list(means.values())).pvalue:.3f}')

# Kiểm tra giả định chuẩn của chênh lệch và đối chiếu bằng Wilcoxon (đợt Bảng IV.4)
print('\n## Bảng IV.4: khoảng tin cậy 95%, Shapiro-Wilk, Wilcoxon')
g = paired(rows, ['cau_truc', 'dataset'])
w = holm([stats.wilcoxon(v).pvalue for v in g.values()])
for (k, v), q in zip(g.items(), w):
    half = stats.t.ppf(0.975, len(v) - 1) * st.stdev(v) / math.sqrt(len(v))
    print(f'{" ".join(k):16s} [{st.mean(v) - half:6.2f}; {st.mean(v) + half:6.2f}] '
          f'shapiro={stats.shapiro(v).pvalue:.3f} wilcoxon_holm={q:.3f}')
