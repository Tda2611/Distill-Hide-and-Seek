"""Trung bình sáu bộ và 10 seed, đọc trực tiếp dữ liệu từng lượt."""
from pathlib import Path
import json, tarfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]; results={}
with tarfile.open(root/'results/archives/lambda_full_results.tar.gz') as t:
    for lam in ('0.1','0.3'):
        n=f'experiments/lambda_full_20261121_183023_lam{lam}/metrics.jsonl'
        rows=[json.loads(line) for line in t.extractfile(n) if line.strip()]
        for method in ('fixed','distill'):
            values=[r['f1'] for r in rows if r['method']==method]
            assert len(values)==60
            results[lam,method]=np.mean(values)
surface='#fcfcfb'; blue='#2a78d6'; orange='#eb6834'
plt.rcParams.update({'font.family':['Segoe UI','DejaVu Sans'],'svg.fonttype':'none','figure.facecolor':surface,'axes.facecolor':surface,'savefig.facecolor':surface})
fig,ax=plt.subplots(figsize=(9.5,6.2)); fig.subplots_adjust(left=.13,right=.97,top=.90,bottom=.21)
x=np.arange(2); width=.31
for method,offset,color,label in [('fixed',-width/2,blue,'Fixed'),('distill',width/2,orange,'Distill')]:
    vals=[results[l,method] for l in ('0.1','0.3')]
    bars=ax.bar(x+offset,vals,width,color=color,label=label)
    for bar,v in zip(bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2,v+1.3,f'{v:.2f}'.replace('.',','),ha='center',fontsize=16,weight='bold',color='#263f50')
ax.set_xticks(x,['λmax = 0,1','λmax = 0,3'],fontsize=16)
ax.set_ylabel('F1 chọn đặc trưng trung bình (%)',fontsize=15,color='#52514e')
ax.set_ylim(0,105); ax.set_yticks([0,20,40,60,80,100]); ax.tick_params(length=0,labelsize=13)
ax.grid(axis='y',color='#e1e0d9',linewidth=.8); ax.set_axisbelow(True)
ax.spines[['top','right','left']].set_visible(False); ax.spines['bottom'].set_color('#c3c2b7')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,frameon=False,fontsize=14)
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'slide22_lambda_trungbinh.png',dpi=220,facecolor=surface)
fig.savefig(out/'slide22_lambda_trungbinh.svg',facecolor=surface)
