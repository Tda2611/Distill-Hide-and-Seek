from pathlib import Path
import json, zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
with zipfile.ZipFile(root/'results/archives/hs_improvement_FULL.zip') as z:
    rows=[json.loads(line) for line in z.read('hs_improvement_results/results_raw/corr_robust_20261111_204538/metrics.jsonl').decode().splitlines() if line]
data={}
for ds in ('Syn5','Syn6'):
    data[ds]={}
    for method in ('fixed','mixed'):
        vals=[r['f1'] for r in rows if r['dataset']==ds and r['method']==method and r['rho_eval']==.9]
        assert len(vals)==10
        data[ds][method]=np.mean(vals)
plt.rcParams.update({'font.family':['Segoe UI','DejaVu Sans'],'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(12,6.2),facecolor='#fcfcfb')
fig.subplots_adjust(left=.16,right=.91,top=.78,bottom=.25)
ax.set_facecolor('#fcfcfb')
blue,orange='#2a78d6','#eb6834'
for i,ds in enumerate(('Syn5','Syn6')):
    y=1-i; fixed=data[ds]['fixed']; mixed=data[ds]['mixed']
    ax.plot([fixed,mixed],[y,y],color='#c7d1d6',lw=6,solid_capstyle='round',zorder=1)
    ax.scatter([fixed],[y],s=440,color=blue,edgecolors='white',linewidths=2,zorder=3)
    ax.scatter([mixed],[y],s=440,color=orange,edgecolors='white',linewidths=2,zorder=3)
    for x,color in ((fixed,blue),(mixed,orange)):
        ax.annotate(f'{x:.1f}'.replace('.',','),(x,y),xytext=(0,20),textcoords='offset points',ha='center',fontsize=19,weight='bold',color=color)
    diff=mixed-fixed
    ax.text((fixed+mixed)/2,y-.19,'+'+f'{diff:.1f}'.replace('.',',')+' điểm F1',ha='center',fontsize=13,weight='bold',color='#485d6e')
ax.set_xlim(0,105); ax.set_ylim(-.42,1.42); ax.set_yticks([1,0],['Syn5','Syn6'],fontsize=20,weight='bold')
ax.set_xticks([0,20,40,60,80,100]); ax.tick_params(axis='x',labelsize=13,length=0,colors='#667789'); ax.tick_params(axis='y',length=0,pad=15)
ax.grid(axis='x',color='#e1e0d9',linewidth=.8); ax.set_axisbelow(True)
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_xlabel('F1 chọn đặc trưng trung bình (%)',fontsize=14,color='#52514e',labelpad=14)
fig.text(.16,.92,'Dữ liệu hỗn hợp giúp phục hồi F1',fontsize=22,weight='bold',color='#182d3e')
fig.text(.16,.855,'Chẩn đoán với nhãn từ bộ sinh · đánh giá tại ρ = 0,9',fontsize=13,color='#617386')
fig.text(.30,.10,'●  Fixed: train tại ρ = 0,9',fontsize=13,color=blue)
fig.text(.60,.10,'●  Mixed oracle: train nhiều mức ρ',fontsize=13,color=orange)
fig.text(.16,.035,'10 seed (0–9) · λmax = 0,3 · trung bình từng seed · mixed sử dụng nhãn oracle',fontsize=10,color='#788793')
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'slide19_oracle_chuyen_nghiep.png',dpi=220,facecolor=fig.get_facecolor())
fig.savefig(out/'slide19_oracle_chuyen_nghiep.svg',facecolor=fig.get_facecolor())
