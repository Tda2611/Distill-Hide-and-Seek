"""Crop the paper's figures as vector PDFs and translate the English labels in place.

    python docs/dich_bai_bao/cat_hinh.py <path to arXiv 2608.16689v1 PDF>

Only text labels are replaced; no curve, bar or number is redrawn.
"""
import sys
from pathlib import Path

import pymupdf

OUT = Path(__file__).resolve().parent / 'hinh'
FONT = 'C:/Windows/Fonts/arial.ttf'
LABELS = {
    'cross entropy': 'entropy chéo',
    'regularized parsimony': 'số hạng tiết giảm',
    'combined loss': 'mất mát tổng',
    'Switch Accuracy (X11)': 'Độ chính xác chuyển mạch (X11)',
    'marginal sampling': 'lấy mẫu biên',
    'knockoff sampling': 'lấy mẫu knockoff',
}
# name: (PDF page, clip rectangle in points)
FIGS = {
    'hinh01_goc_tham_khao': (3, (55, 63, 541, 276)),
    'hinh02': (5, (66, 65, 280, 253)),
    'hinh03': (7, (54, 65, 290, 262)),
    'hinh04': (7, (306, 65, 543, 248)),
    'hinh05': (8, (305, 62, 549, 347)),
    'hinh06b': (15, (307, 492, 543, 674)),
    'hinh07a': (18, (54, 260, 276, 482)),
    'hinh07b': (18, (321, 260, 543, 482)),
    'hinh07c': (18, (188, 496, 410, 674)),
    'hinh08': (19, (90, 176, 506, 691)),
    'hinh09': (20, (175, 137, 422, 371)),
    'hinh10a': (21, (54, 65, 291, 231)),
    'hinh10b': (21, (307, 65, 543, 231)),
    'hinh10c': (21, (180, 254, 417, 422)),
    'hinh11': (24, (78, 65, 519, 694)),
    'hinh12': (27, (175, 68, 422, 283)),
}


def translate(page):
    found = []
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', []):
            text = ''.join(s['text'] for s in line['spans']).strip()
            if text in LABELS:
                found.append((pymupdf.Rect(line['bbox']), line['dir'], line['spans'][0]['size'], LABELS[text]))
    if not found:
        return 0
    for rect, *_ in found:
        page.add_redact_annot(rect, fill=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
    font = pymupdf.Font(fontfile=FONT)
    page.insert_font(fontname='vi', fontfile=FONT)
    for rect, direction, size, text in found:
        width = font.text_length(text, size)
        if direction[1] < -0.5:  # vertical label, reads bottom to top
            origin = (rect.x1 - 0.22 * size, (rect.y0 + rect.y1) / 2 + width / 2)
            page.insert_text(origin, text, fontname='vi', fontsize=size, rotate=90)
        else:
            page.insert_text((rect.x0, rect.y1 - 0.22 * size), text, fontname='vi', fontsize=size)
    return len(found)


def main():
    src_path = sys.argv[1]
    OUT.mkdir(exist_ok=True)
    total = 0
    for name, (number, clip) in FIGS.items():
        src = pymupdf.open(src_path)
        page = src[number - 1]
        if name != 'hinh01_goc_tham_khao':
            total += translate(page)
        rect = pymupdf.Rect(clip)
        out = pymupdf.open()
        out.new_page(width=rect.width, height=rect.height).show_pdf_page(
            pymupdf.Rect(0, 0, rect.width, rect.height), src, number - 1, clip=rect)
        out.subset_fonts()
        out.save(OUT / f'{name}.pdf', garbage=4, deflate=True)
    print(len(FIGS), 'figures,', total, 'labels translated')


if __name__ == '__main__':
    main()
