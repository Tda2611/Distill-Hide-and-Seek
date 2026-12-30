from pathlib import Path
import json,tarfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parents[1]; data={}
with tarfile.open(root/'results/archives/lambda_full_results.tar.gz') as t:
    for lam in ('0.1','0.3'):
        name=f'experiments/lambda_full_20261121_183023_lam{lam}/metrics.jsonl'
        data[lam]=[json.loads(x) for x in t.extractfile(name) if x.strip()]
plt.rcParams.update({'font.family':['Segoe UI','DejaVu Sans'],'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(15,7.5),facecolor='white'); fig.subplots_adjust(left=.065,right=.98,top=.80,bottom=.23,wspace=.20)
fig.suptitle('Fixed và Distill ở tương quan cao',fontsize=23,weight='bold',y=.96,color='#172b3a')
settings=[('0.1','fixed','#2a78d6','-','o'),('0.1','distill','#eb6834','-','o'),('0.3','fixed','#2a78d6','--','s'),('0.3','distill','#eb6834','--','s')]
for ax,metric,sets,title in [(axes[0],'f1',[f'Syn{i}' for i in range(1,7)],'(a) F1 chọn đặc trưng'),(axes[1],'switch_acc',['Syn4','Syn5','Syn6'],'(b) Nhận diện biến chuyển mạch X11')]:
    for lam,method,color,style,mark in settings:
        vals=[]
        for ds in sets:
            records=[r for r in data[lam] if r['dataset']==ds and r['method']==method]
            assert len(records)==10
            vals.append(np.mean([r[metric] for r in records])*(100 if metric=='switch_acc' else 1))
        ax.plot(np.arange(len(sets)),vals,color=color,linestyle=style,marker=mark,linewidth=2.5,markersize=7,alpha=.95)
    ax.set_title(title,loc='left',fontsize=18,weight='bold',pad=15,color='#172b3a')
    ax.set_xticks(np.arange(len(sets)),sets,fontsize=14)
    ax.set_ylim(0,105); ax.set_yticks([0,20,40,60,80,100]); ax.tick_params(labelsize=12)
    ax.grid(axis='y',color='#e1e6e9',linewidth=.8); ax.spines[['top','right']].set_visible(False)
    ax.set_ylabel('F1 chọn đặc trưng (%)' if metric=='f1' else 'Tỷ lệ chọn đúng X11 (%)',fontsize=14)
    ax.set_xlabel('Bộ dữ liệu',fontsize=14)
handles=[Line2D([0],[0],color=c,linestyle=s,marker=m,lw=2.5,label=('Fixed' if meth=='fixed' else 'Distill')+' · λmax = '+lam.replace('.',',')) for lam,meth,c,s,m in settings]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.09),ncol=4,frameon=False,fontsize=12)
fig.text(.5,.035,'Validation · ρ = 0,9 · trung bình 10 seed (200–209)',ha='center',fontsize=11,color='#536571')
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'slide22_duong_de_doc.png',dpi=200,facecolor='white'); fig.savefig(out/'slide22_duong_de_doc.svg',facecolor='white')
