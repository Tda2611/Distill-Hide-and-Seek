"""Slide 15: numbers transcribed from table III.2 of supplied Hide_Seek (2).pdf, p. 50."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

labels = ['Syn1', 'Syn2', 'Syn3', 'Syn4', 'Syn5', 'Syn6']
median = np.array([99.74, 100., 99.53, 96.88, 96.97, 96.63])
mean = np.array([99.61, 99.99, 97.92, 96.07, 96.17, 93.75])
sd = np.array([.46, .02, 4.35, 2.44, 1.93, 4.47])
author_tpr = [100, 100, 99, 99, 97, 98]
ours_tpr = [99.68, 99.99, 99.19, 99., 97.19, 97.84]
author_fdr = [0, 0, 0, 4, 3, 4]
ours_fdr = [0, 0, 0, 4.11, 2.89, 4.07]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14, 'svg.fonttype':'none'})
fig = plt.figure(figsize=(16,9), facecolor='#f7f9fc')
fig.text(.06,.93,'KẾT QUẢ TÁI LẬP TRÊN SYN1–SYN6',fontsize=24,weight='bold',color='#102a43')
fig.text(.06,.885,'Hide&Seek · đặc trưng độc lập (ρ = 0) · 20 seed',fontsize=15,color='#486581')
ax=fig.add_axes([.075,.30,.57,.51],facecolor='#f7f9fc')
x=np.arange(6)
ax.bar(x, median, color='#1976a3', width=.59, label='Trung vị F1 của nhóm')
ax.errorbar(x,mean,yerr=sd,fmt='o',markersize=6,color='#f3a53b',capsize=4,elinewidth=2,label='Trung bình ± độ lệch chuẩn')
for xi,v in zip(x,median): ax.text(xi,v+1, f'{v:.1f}',ha='center', fontsize=12,weight='bold',color='#173c55')
ax.set_xticks(x,labels); ax.set_ylim(0,110); ax.set_ylabel('F1 chọn đặc trưng (%)'); ax.set_yticks([0,25,50,75,100]); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
ax.legend(loc='lower left',bbox_to_anchor=(0,-.25),frameon=False,fontsize=12,ncol=1)
fig.text(.70,.80,'ĐỐI CHIẾU VỚI BÀI BÁO',fontsize=15,weight='bold',color='#102a43')
fig.text(.70,.745,'TPR và FDR (trung vị)',fontsize=13,color='#486581')
ax2=fig.add_axes([.69,.36,.285,.34]); ax2.axis('off')
rows=[[l, f'{a:.0f} / {b:.2f}', f'{c:.0f} / {d:.2f}'] for l,a,b,c,d in zip(labels,author_tpr,ours_tpr,author_fdr,ours_fdr)]
tb=ax2.table(cellText=rows,colLabels=['Bộ','TPR gốc / nhóm','FDR gốc / nhóm'],cellLoc='center',loc='center',colWidths=[.19,.40,.40]); tb.auto_set_font_size(False);tb.set_fontsize(10);tb.scale(1,1.6)
for (i,j),cell in tb.get_celld().items():
    cell.set_edgecolor('#dce5ee'); cell.set_facecolor('#e5f0f6' if i==0 else 'white')
fig.text(.70,.28,'Chênh lệch lớn nhất:\nTPR 0,32 điểm · FDR 0,11 điểm',fontsize=12,color='#173c55',linespacing=1.5)
fig.text(.06,.09,'Nguồn: báo cáo nhóm Hide_Seek (2).pdf, bảng III.2, tr. 50. F1 gốc không có trong bảng; không suy ra F1 từ TPR/FDR.',fontsize=10,color='#486581')
fig.text(.06,.055,'Đối chiếu TPR/FDR cùng chỉ số trung vị; sai khác seed, cấu hình và cách tổng hợp cần kiểm tra trước khi khẳng định tương đương.',fontsize=10,color='#486581')
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'slide15_syn_reproduction.png',dpi=180,facecolor=fig.get_facecolor())
fig.savefig(out/'slide15_syn_reproduction.svg',facecolor=fig.get_facecolor())
