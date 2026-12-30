"""Paired oracle diagnostic plot from archived per-seed metrics."""
from pathlib import Path
import json, zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
with zipfile.ZipFile(root/'results/archives/hs_improvement_FULL.zip') as z:
    name='hs_improvement_results/results_raw/corr_robust_20261111_204538/metrics.jsonl'
    rows=[json.loads(line) for line in z.read(name).decode().splitlines() if line]
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(13.2,6.2),sharey=True)
fig.subplots_adjust(left=.07,right=.97,top=.80,bottom=.25,wspace=.22)
fig.suptitle('CHẨN ĐOÁN BẰNG DỮ LIỆU HỖN HỢP ORACLE',fontsize=20,weight='bold',color='#12304a',y=.95)
for ax,ds in zip(axes,['Syn5','Syn6']):
    fixed={r['seed']:r['f1'] for r in rows if r['dataset']==ds and r['rho_eval']==.9 and r['method']=='fixed'}
    mixed={r['seed']:r['f1'] for r in rows if r['dataset']==ds and r['rho_eval']==.9 and r['method']=='mixed'}
    assert set(fixed)==set(mixed) and len(fixed)==10
    for s in sorted(fixed): ax.plot([0,1],[fixed[s],mixed[s]],color='#c2ced7',alpha=.7,lw=1.3,zorder=1)
    ax.scatter(np.zeros(10),list(fixed.values()),color='#ef946e',s=35,alpha=.8,zorder=2)
    ax.scatter(np.ones(10),list(mixed.values()),color='#5cb8aa',s=35,alpha=.8,zorder=2)
    for x,data,color in [(0,fixed,'#d14e30'),(1,mixed,'#087f75')]:
        avg=np.mean(list(data.values())); ax.scatter([x],[avg],color=color,s=180,edgecolor='white',linewidth=2,zorder=3)
        ax.annotate(f'{avg:.1f}'.replace('.',','),(x,avg),xytext=(0,13),textcoords='offset points',ha='center',fontsize=18,weight='bold',color=color)
    ax.set_title(ds,fontsize=19,weight='bold',color='#173550',pad=12)
    ax.set_xlim(-.32,1.32); ax.set_ylim(0,110); ax.set_xticks([0,1],['Fixed','Mixed oracle'],fontsize=15)
    ax.tick_params(axis='y',labelsize=12); ax.grid(axis='y',alpha=.18); ax.spines[['top','right','bottom']].set_visible(False)
axes[0].set_ylabel('F1 chọn đặc trưng (%)',fontsize=15)
fig.text(.5,.13,'Chấm nhỏ: từng seed  •  Chấm lớn: trung bình  •  Đường nối: cùng seed',ha='center',fontsize=12,color='#465d6d')
fig.text(.5,.075,'Đánh giá tại ρ = 0,9  |  λmax = 0,3  |  10 seed (0–9)  |  Mixed sử dụng nhãn từ bộ sinh',ha='center',fontsize=11,color='#465d6d')
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'slide19_oracle.png',dpi=200,facecolor='white')
fig.savefig(out/'slide19_oracle.svg',facecolor='white')
