"""So sánh Fixed/Distill theo λmax từ số liệu từng seed trong archive."""
from pathlib import Path
import tarfile
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
with tarfile.open(root/'results/archives/lambda_full_results.tar.gz') as archive:
    def read(lam):
        name=f'experiments/lambda_full_20261121_183023_lam{lam}/metrics.jsonl'
        return [json.loads(line) for line in archive.extractfile(name) if line.strip()]
    data={0.1:read('0.1'),0.3:read('0.3')}
surface='#fcfcfb'; blue='#2a78d6'; orange='#eb6834'
plt.rcParams.update({'font.family':['Segoe UI','DejaVu Sans'],'figure.facecolor':surface,'axes.facecolor':surface,'savefig.facecolor':surface,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
fig,axes=plt.subplots(1,2,figsize=(15,7),sharey=True)
fig.subplots_adjust(left=.075,right=.98,top=.80,bottom=.22,wspace=.10)
fig.text(.075,.95,'Distill cải thiện có điều kiện khi thay đổi λ',fontsize=22,weight='bold',color='#111')
fig.text(.075,.895,'F1 chọn đặc trưng trên Syn1–Syn6 · tương quan đều ρ = 0,9',fontsize=14,color='#52514e')
for ax,lam in zip(axes,[0.1,0.3]):
    rows=data[lam]; x=np.arange(6); width=.36
    for method,offset,color,label in [('fixed',-width/2,blue,'Fixed'),('distill',width/2,orange,'Distill')]:
        values=[]
        for ds in [f'Syn{i}' for i in range(1,7)]:
            rs=[r for r in rows if r['dataset']==ds and r['method']==method]
            assert len(rs)==10 and set(r['seed'] for r in rs)==set(range(200,210))
            values.append(np.mean([r['f1'] for r in rs]))
        bars=ax.bar(x+offset,values,width,color=color,label=label)
        for b,v in zip(bars,values): ax.text(b.get_x()+b.get_width()/2,v+1,f'{v:.1f}'.replace('.',','),ha='center',va='bottom',fontsize=10,weight='bold',color='#333')
    ax.set_title('λmax = '+str(lam).replace('.',','),fontsize=18,weight='bold',loc='left')
    ax.set_xticks(x,[f'Syn{i}' for i in range(1,7)],fontsize=12)
    ax.set_ylim(0,110); ax.set_yticks([0,20,40,60,80,100]); ax.grid(axis='y',color='#e1e0d9'); ax.tick_params(length=0,labelsize=11)
    ax.spines['left'].set_visible(False); ax.spines['bottom'].set_color('#c3c2b7')
axes[0].set_ylabel('F1 chọn đặc trưng trung bình (%)',fontsize=13,color='#52514e')
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.105),ncol=2,frameon=False,fontsize=13)
fig.text(.075,.035,'Đánh giá trên validation · 10 seed 200–209 · Fixed và Distill ghép cặp theo seed; λ tăng dần theo lịch huấn luyện.',fontsize=10,color='#777')
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'slide_lambda_fixed_distill.png',dpi=200,facecolor=surface)
fig.savefig(out/'slide_lambda_fixed_distill.svg',facecolor=surface)
