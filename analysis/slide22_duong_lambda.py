"""F1 và X11 theo hai λmax, từ metrics từng seed trong lượt lambda_full."""
from pathlib import Path
import json, tarfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parents[1]; data={}
with tarfile.open(root/'results/archives/lambda_full_results.tar.gz') as t:
    for lam in ('0.1','0.3'):
        path=f'experiments/lambda_full_20261121_183023_lam{lam}/metrics.jsonl'
        data[lam]=[json.loads(line) for line in t.extractfile(path) if line.strip()]
colors={'Syn1':'#75869e','Syn2':'#356bec','Syn3':'#1993ad','Syn4':'#1fa450','Syn5':'#f25508','Syn6':'#b5161b'}
plt.rcParams.update({'font.family':['Segoe UI','DejaVu Sans'],'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(16,7.5),facecolor='white')
fig.subplots_adjust(left=.07,right=.97,top=.78,bottom=.27,wspace=.20)
fig.suptitle('Ảnh hưởng của λmax ở tương quan cao',fontsize=23,weight='bold',y=.96)
for ax,metric,datasets,title in [(axes[0],'f1',list(colors),'(a) Chất lượng chọn đặc trưng'),(axes[1],'switch_acc',['Syn4','Syn5','Syn6'],'(b) Nhận diện biến chuyển mạch X11')]:
    for ds in datasets:
        for method,style,marker in [('fixed','-','o'),('distill','--','s')]:
            values=[]
            for lam in ('0.1','0.3'):
                rs=[r for r in data[lam] if r['dataset']==ds and r['method']==method]
                assert len(rs)==10 and set(r['seed'] for r in rs)==set(range(200,210))
                values.append(np.mean([r[metric] for r in rs])*(100 if metric=='switch_acc' else 1))
            ax.plot([0,1],values,linestyle=style,marker=marker,linewidth=2.2,markersize=6,color=colors[ds],alpha=.92)
    ax.set_title(title,loc='left',fontsize=18,weight='bold',pad=15)
    ax.set_xticks([0,1],['0,1','0,3'],fontsize=15); ax.set_xlim(-.15,1.15)
    ax.set_ylim(0,105); ax.set_yticks([0,20,40,60,80,100]); ax.tick_params(labelsize=13)
    ax.grid(alpha=.17); ax.spines[['top','right']].set_visible(False)
    ax.set_xlabel('Mức phạt tối đa λmax',fontsize=15,labelpad=10)
    ax.set_ylabel('F1 chọn đặc trưng trung bình (%)' if metric=='f1' else 'Tỷ lệ chọn đúng X11 trung bình (%)',fontsize=14)
ds_handles=[Line2D([0],[0],color=c,lw=2.5,label=ds) for ds,c in colors.items()]
method_handles=[Line2D([0],[0],color='#343434',lw=2,linestyle='-',marker='o',label='Fixed'),Line2D([0],[0],color='#343434',lw=2,linestyle='--',marker='s',label='Distill')]
fig.legend(handles=ds_handles,loc='lower center',bbox_to_anchor=(.5,.12),ncol=6,frameon=False,fontsize=12)
fig.legend(handles=method_handles,loc='lower center',bbox_to_anchor=(.5,.065),ncol=2,frameon=False,fontsize=12)
fig.text(.5,.018,'Validation · tương quan đều ρ = 0,9 · trung bình 10 seed (200–209); X11 chỉ có trong Syn4–Syn6',ha='center',fontsize=10,color='#52514e')
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'slide22_duong_hai_lambda.png',dpi=200,facecolor='white')
fig.savefig(out/'slide22_duong_hai_lambda.svg',facecolor='white')
