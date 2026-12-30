"""Vẽ Fixed và Mixed oracle từ metrics.jsonl trong gói thực nghiệm."""
from pathlib import Path
import json
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
with zipfile.ZipFile(root/'results/archives/hs_improvement_FULL.zip') as z:
    name='hs_improvement_results/results_raw/corr_robust_20261111_204538/metrics.jsonl'
    rows=[json.loads(line) for line in z.read(name).decode('utf-8').splitlines() if line]
datasets=['Syn5','Syn6']; methods=['fixed','mixed']; colors=['#2a78d6','#eb6834']; labels=['Fixed','Mixed oracle']
plt.rcParams.update({'font.family':['Segoe UI','DejaVu Sans'],'figure.facecolor':'#fcfcfb','axes.facecolor':'#fcfcfb','savefig.facecolor':'#fcfcfb','svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
fig,ax=plt.subplots(figsize=(10,6))
fig.subplots_adjust(left=.12,right=.97,top=.85,bottom=.23)
xs=np.arange(2); width=.30
for method,color,label,offset in zip(methods,colors,labels,[-width/2,width/2]):
    means=[]
    for ds in datasets:
        values=[r['f1'] for r in rows if r['dataset']==ds and r['method']==method and r['rho_eval']==.9]
        assert len(values)==10
        means.append(np.mean(values))
    bars=ax.bar(xs+offset,means,width,color=color,label=label)
    for bar,value in zip(bars,means):
        ax.text(bar.get_x()+bar.get_width()/2,value+1.5,f'{value:.1f}'.replace('.',','),ha='center',va='bottom',fontsize=18,weight='bold',color='#252525')
ax.set_ylim(0,110); ax.set_yticks([0,20,40,60,80,100]); ax.set_ylabel('F1 chọn đặc trưng trung bình (%)',fontsize=15,color='#52514e')
ax.set_xticks(xs,datasets,fontsize=17); ax.tick_params(length=0,labelsize=14); ax.grid(axis='y',color='#e1e0d9',linewidth=.8)
ax.spines['left'].set_visible(False); ax.spines['bottom'].set_color('#c3c2b7')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,frameon=False,fontsize=15)
fig.text(.12,.055,'Đánh giá tại ρ = 0,9 · λmax = 0,3 · 10 seed (0–9)',fontsize=11,color='#777')
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'slide19_fixed_mixed_oracle.png',dpi=220,facecolor='#fcfcfb')
fig.savefig(out/'slide19_fixed_mixed_oracle.svg',facecolor='#fcfcfb')
