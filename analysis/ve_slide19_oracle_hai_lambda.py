from pathlib import Path
import json,tarfile,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
with tarfile.open(root/'results/archives/oracle_syn56_lam01_results.tar.gz') as t:
    cfg01=json.load(t.extractfile('experiments/oracle_syn56_lam01/config.json'))
    r01=[json.loads(s) for s in t.extractfile('experiments/oracle_syn56_lam01/metrics.jsonl') if s.strip()]
with zipfile.ZipFile(root/'results/archives/hs_improvement_FULL.zip') as z:
    base='hs_improvement_results/results_raw/corr_robust_20261111_204538/'
    cfg03=json.loads(z.read(base+'config.json'))
    r03=[json.loads(s) for s in z.read(base+'metrics.jsonl').decode().splitlines() if s.strip()]
assert cfg01['lmbda']==.1 and cfg03['lmbda']==.3
plt.rcParams.update({'font.family':['Segoe UI','DejaVu Sans'],'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(14,7),sharey=True,facecolor='white'); fig.subplots_adjust(left=.07,right=.97,top=.79,bottom=.23,wspace=.18)
fig.suptitle('Chẩn đoán bằng dữ liệu hỗn hợp có nhãn oracle',fontsize=22,weight='bold',y=.96,color='#172b3a')
colors={'fixed':'#2a78d6','mixed':'#eb6834'}
for ax,rows,lam in zip(axes,[r01,r03],['0,1','0,3']):
    for method,label,offset in [('fixed','Fixed',-.17),('mixed','Mixed oracle',.17)]:
        vals=[]
        for ds in ('Syn5','Syn6'):
            runs=[r for r in rows if r['dataset']==ds and r['method']==method and r['rho_eval']==.9]
            assert len(runs)==10 and {r['seed'] for r in runs}==set(range(10))
            vals.append(np.mean([r['f1'] for r in runs]))
        bars=ax.bar(np.arange(2)+offset,vals,width=.34,color=colors[method],label=label)
        for bar,val in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2,val+1.4,f'{val:.1f}'.replace('.',','),ha='center',fontsize=16,weight='bold',color='#233c4e')
    ax.set_title('λmax = '+lam,loc='left',fontsize=18,weight='bold',pad=14)
    ax.set_xticks([0,1],['Syn5','Syn6'],fontsize=15); ax.set_ylim(0,108); ax.set_yticks([0,20,40,60,80,100]); ax.tick_params(labelsize=12,length=0)
    ax.grid(axis='y',color='#e1e6e9',linewidth=.8); ax.set_axisbelow(True); ax.spines[['top','right','left']].set_visible(False); ax.spines['bottom'].set_color('#c3c2b7')
axes[0].set_ylabel('F1 chọn đặc trưng trung bình (%)',fontsize=14)
handles,labels=axes[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.105),ncol=2,frameon=False,fontsize=14)
fig.text(.5,.045,'Đánh giá tại ρ = 0,9 · 10 seed (0–9) · Mixed sử dụng nhãn oracle',ha='center',fontsize=11,color='#536571')
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'slide19_oracle_hai_lambda.png',dpi=220,facecolor='white'); fig.savefig(out/'slide19_oracle_hai_lambda.svg',facecolor='white')
