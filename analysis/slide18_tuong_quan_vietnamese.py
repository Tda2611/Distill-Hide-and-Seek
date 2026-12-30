"""Draw from recorded goc aggregate CSV: F1 and switch mean over 21 seeds."""
from pathlib import Path
import csv
import io
import tarfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
with tarfile.open(root/'goc/hide_seek_results_for_chat.tar.gz') as archive:
    path='reproduction/reports/scope/experiment3_correlated_by_dataset.csv'
    rows=list(csv.DictReader(io.TextIOWrapper(archive.extractfile(path),encoding='utf-8')))
assert len(rows)==60 and all(int(r['runs'])==21 for r in rows)
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(19,8.4))
fig.subplots_adjust(left=.07,right=.98,top=.84,bottom=.20,wspace=.18)
colors={'Syn1':'#75869e','Syn2':'#356bec','Syn3':'#1993ad','Syn4':'#1fa450','Syn5':'#f25508','Syn6':'#b5161b'}
for ds in colors:
    group=sorted((r for r in rows if r['dataset']==ds),key=lambda r:float(r['rho']))
    x=np.array([float(r['rho']) for r in group]); y=np.array([float(r['F1_percent_mean']) for r in group]); sd=np.array([float(r['F1_percent_std']) for r in group])
    axes[0].plot(x,y,marker='o',markersize=7,lw=2.6 if ds in ('Syn5','Syn6') else 1.9,color=colors[ds],label=ds)
    if ds in ('Syn5','Syn6'):
        axes[0].fill_between(x,y-sd,y+sd,color=colors[ds],alpha=.10)
    if ds in ('Syn4','Syn5','Syn6'):
        sw=np.array([float(r['switch_accuracy_percent_mean']) for r in group])
        axes[1].plot(x,sw,marker='o',markersize=7,lw=2.6,color=colors[ds],label=ds)
for ax in axes:
    ax.set_xticks(np.arange(0,1,.1),[str(round(x,1)).replace('.',',') for x in np.arange(0,1,.1)])
    ax.tick_params(labelsize=13); ax.grid(alpha=.18); ax.spines[['top','right']].set_visible(False)
    ax.set_xlabel('Hệ số tương quan đều ρ',fontsize=15)
axes[0].set_title('(a) Chất lượng chọn đặc trưng',loc='left',fontsize=19,weight='bold')
axes[0].set_ylabel('F1 chọn đặc trưng trung bình (%)',fontsize=15)
axes[0].set_ylim(35,104); axes[0].legend(loc='lower left',ncol=3,frameon=False,fontsize=12)
axes[1].set_title('(b) Nhận diện đặc trưng chuyển mạch',loc='left',fontsize=19,weight='bold')
axes[1].set_ylabel('Tỷ lệ chọn đúng X11 trung bình (%)',fontsize=15)
axes[1].set_ylim(70,102); axes[1].legend(loc='lower left',ncol=3,frameon=False,fontsize=12)
fig.suptitle('Hide&Seek khi tương quan giữa các đặc trưng tăng',fontsize=23,weight='bold')
fig.text(.5,.065,'Trung bình 21 seed; vùng mờ: ± độ lệch chuẩn của Syn5 và Syn6.\nλmax thay đổi theo ρ; từ ρ = 0,6 đến 0,9: λmax = 0,1.',ha='center',fontsize=11,color='#333',linespacing=1.5)
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'slide18_tuong_quan_tieng_viet.png',dpi=200,facecolor='white')
fig.savefig(out/'slide18_tuong_quan_tieng_viet.svg',facecolor='white')
