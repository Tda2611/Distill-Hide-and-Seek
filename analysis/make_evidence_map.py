"""Evidence map for the talk: every claim, the number that supports it, and the result folder it comes from.

    python make_evidence_map.py       # writes fig5_evidence_map.png next to this file

Numbers are copied from the report (main tab, Ket qua 1-6, Diem yeu) and from the raw summaries in
hs_improvement_FULL.zip -> results_raw/.  Nothing is recomputed here.  Status is always spelled out in
words (colour is a second channel): VUNG = holds up, MOT PHAN = partly, GIOI HAN = limit / negative result.
"""
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / 'figures'
SURFACE, INK, INK2, MUTED, BASE = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#c3c2b7'
BLUE, ORANGE, BLUE_LIGHT = '#2a78d6', '#eb6834', '#9ec5f4'
CARD = '#ffffff'
STATUS = {'vững': (BLUE, 'VỮNG'), 'một phần': (BLUE_LIGHT, 'MỘT PHẦN'), 'giới hạn': (ORANGE, 'GIỚI HẠN')}

mpl.rcParams.update({'font.family': ['Segoe UI', 'DejaVu Sans'], 'figure.facecolor': SURFACE,
                     'savefig.facecolor': SURFACE, 'text.color': INK})

# stage -> list of (claim, evidence, source folder, status)
STAGES = [
    ('1  Lỗ hổng', 'Hide&Seek hỏng khi tương quan cao', [
        ('Ở ρ = 0,9 chọn sai feature', 'F1 Syn5 / Syn6 = 43,5 / 28,8; bài gốc ghi 40,5 / 35,5', 'val_rho09, dst_main', 'vững'),
        ('Không phải dịch chuyển phân phối', 'Test ở ρ = 0 vẫn hỏng: F1 37 / 22', 'wh_equi (dòng fixed)', 'vững'),
        ('Chỉnh λ, ensemble, VIBMask, quantum không sửa', '16 hướng đã thử, không hướng nào qua kiểm tra giữ lại', 'earlier_phase, bảng "đã loại"', 'vững'),
    ]),
    ('2  Chẩn đoán', 'Lỗi nằm ở tín hiệu huấn luyện', [
        ('Cùng mô hình, dữ liệu ít tương quan thì đúng', 'Oracle: F1 95,7 / 95,2; khối và Toeplitz 96–98; 10/10 seed', 'corr_robust_…204538, cov_*_oracle', 'vững'),
        ('Tác dụng tăng theo liều', '100% dòng ρ = 0,9: 41 / 31; 80%: 68 / 73; 50%: 96 / 91', 'abl_share*, corr_robust_…205418', 'vững'),
        ('Chất lượng dự đoán không báo lỗi', 'AUC 0,813 so với 0,816, F1 19,4 so với 96,2', 'real_x_v2', 'vững'),
    ]),
    ('3  Hướng chọn: distill', 'Biến oracle thành cách làm triển khai được', [
        ('Teacher gán nhãn cho đầu vào giả ít tương quan', 'Đối chứng cùng tương quan chỉ +1,6 / +4,1', 'dst_control_same_corr', 'vững'),
        ('Nút thắt là chất lượng nhãn teacher', 'Cùng đầu vào giả, seed 0–9: nhãn đúng 88,4 / 91,3; nhãn teacher 57,2 / 62,4', 'dst_oracle_labels, cpu_runs', 'một phần'),
    ]),
    ('4  Cải thiện', 'Có, trong phạm vi hẹp', [
        ('Tương quan đều, ρ = 0,9', 'F1 +15,8 / +35,2, thắng 10/10, seed mới 100–109', 'val_rho09, acc_equi', 'vững'),
        ('Dữ liệu thật: house_sales, superconduct', '+6,7 / +9,4 và +13,5 / +27,6', 'real_x_v2', 'vững'),
        ('Accuracy dự đoán', 'Không đổi: chênh dưới 1,2 điểm ở 22 ô', 'acc_real_x, acc_*', 'giới hạn'),
    ]),
    ('5  Điểm yếu', 'Báo cáo trung thực', [
        ('Khối, Toeplitz: lợi ích nhỏ hoặc âm', 'Khối +5,9 / +1,8 / +8,4; Toeplitz −3,3 / +0,1 / +11,1', 'cov_block, cov_toeplitz', 'giới hạn'),
        ('Gây hại khi dữ liệu đã tốt', '3 ô âm có ý nghĩa; −0,65 trên 12 ô; bỏ superconduct cao còn +0,8', 'real_x_v2 + audit_real_x.py', 'giới hạn'),
        ('Giảm λ thắng ở superconduct cao', 'λ = 0,1: 56,7 / 61,1 so với 32,9 / 52,4, nhưng −22,0 trên 12 ô khỏe', 'real_x_lam01', 'giới hạn'),
    ]),
]


def wrap(s, w):
    return '\n'.join(textwrap.wrap(s, w))


def main():
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis('off')
    ax.text(0.45, 8.6, 'Sơ đồ bằng chứng: từ lỗ hổng đến điểm yếu', fontsize=20, fontweight='bold', va='center')
    ax.text(0.45, 8.15, 'Mỗi ô: luận điểm, con số chứng minh, thư mục chứa số liệu thô (trong hs_improvement_FULL.zip, results_raw/).',
            fontsize=11.5, va='center', color=INK2)
    n = len(STAGES)
    margin, gap = 0.45, 0.22
    cw = (16 - 2 * margin - gap * (n - 1)) / n
    top = 7.55
    for i, (name, sub, items) in enumerate(STAGES):
        x0 = margin + i * (cw + gap)
        ax.add_patch(FancyBboxPatch((x0, top - 0.55), cw, 0.95, boxstyle='round,pad=0.02,rounding_size=0.08',
                                    fc=INK, ec=INK))
        ax.text(x0 + 0.15, top + 0.17, name, color='#ffffff', fontsize=14, fontweight='bold', va='center')
        ax.text(x0 + 0.15, top - 0.2, wrap(sub, 34), color='#e1e0d9', fontsize=9.6, va='center')
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x0 + cw + 0.01, top - 0.08), (x0 + cw + gap - 0.01, top - 0.08),
                                         arrowstyle='-|>', mutation_scale=14, color=MUTED, lw=1.6))
        y = top - 0.85
        box_h = 1.88 if len(items) == 3 else 2.55
        box_gap = 0.14
        for claim, ev, src, st in items:
            col, label = STATUS[st]
            y1 = y - box_h
            ax.add_patch(FancyBboxPatch((x0, y1), cw, box_h, boxstyle='round,pad=0.0,rounding_size=0.07',
                                        fc=CARD, ec=BASE, lw=1))
            ax.add_patch(FancyBboxPatch((x0, y1), 0.1, box_h, boxstyle='round,pad=0.0,rounding_size=0.04',
                                        fc=col, ec=col))
            ax.text(x0 + 0.24, y - 0.16, label, fontsize=8.6, fontweight='bold', color=INK2, va='top')
            ax.text(x0 + 0.24, y - 0.42, wrap(claim, 30), fontsize=11, fontweight='bold', va='top', linespacing=1.25)
            nl = len(wrap(claim, 30).split('\n'))
            ax.text(x0 + 0.24, y - 0.42 - 0.27 * nl - 0.1, wrap(ev, 36), fontsize=10, va='top', color=INK2,
                    linespacing=1.3)
            ax.text(x0 + 0.24, y1 + 0.13, wrap(src, 36), fontsize=8.6, va='bottom', color=MUTED, family='monospace')
            y = y1 - box_gap
    ax.text(0.45, 0.28, 'Trạng thái luôn ghi bằng chữ (màu chỉ là kênh thứ hai).  VỮNG: số liệu trụ vững qua kiểm tra.  '
            'MỘT PHẦN: có bằng chứng nhưng chưa kiểm chứng trực tiếp.  GIỚI HẠN: kết quả âm hoặc phạm vi hẹp, đã ghi nhận.',
            fontsize=9.6, color=MUTED, va='center')
    fig.savefig(OUT / 'fig5_evidence_map.png', dpi=130)
    print('wrote', OUT / 'fig5_evidence_map.png')


if __name__ == '__main__':
    main()
