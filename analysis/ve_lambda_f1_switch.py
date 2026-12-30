"""F1 and switch accuracy for the two lambda runs, from per-seed metrics."""
from pathlib import Path
import json, tarfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
out=Path(__file__).resolve().parents[1]/'figures'
plt.rcParams.update({'font.family':['Segoe UI','DejaVu Sans'],'svg.fonttype':'none'})
with tarfile.open(root/'results/archives/lambda_full_results.tar.gz') as t:
    for lam in ('0.1','0.3'):
        path=f'experiments/lambda_full_20261121_183023_lam{lam}/metrics.jsonl'
        rows=[json.loads(line) for line in t.extractfile(path) if line.strip()]
        fig,axes=plt.subplots(1,2,figsize=(16,7),facecolor='white')
        fig.subplots_adjust(left=.07,right=.98,top=.80,bottom=.20,wspace=.23)
        fig.suptitle('Fixed và Distill khi tương quan cao — λmax = '+lam.replace('.',','),fontsize=22,weight='bold',y=.96)
        for ax,metric,sets,title in [(axes[0],'f1',[f'Syn{i}' for i in range(1,7)],'(a) Chất lượng chọn đặc trưng'),(axes[1],'switch_acc',['Syn4','Syn5','Syn6'],'(b) Nhận diện biến chuyển mạch X11')]:
            for method,color,label in [('fixed','#356bec','Fixed'),('distill','#e66a24','Distill')]:
                means=[]; sds=[]
                for ds in sets:
                    rs=[r for r in rows if r['dataset']==ds and r['method']==method]
                    assert len(rs)==10 and set(r['seed'] for r in rs)==set(range(200,210))
                    v=np.array([r[metric] for r in rs]) * (100 if metric=='switch_acc' else 1)
                    means.append(v.mean()); sds.append(v.std(ddof=0))
                x=np.arange(len(sets)); means=np.array(means); sds=np.array(sds)
                ax.plot(x,means,marker='o',lw=2.8,markersize=8,color=color,label=label)
                # Shading conveys population SD across the ten seeds, clipped at the metric boundaries.
                ax.fill_between(x,np.maximum(0,means-sds),np.minimum(100,means+sds),color=color,alpha=.10)
            ax.set_title(title,loc='left',fontsize=18,weight='bold',pad=15)
            ax.set_xticks(np.arange(len(sets)),sets,fontsize=14)
            ax.set_ylim(0,105); ax.set_yticks([0,20,40,60,80,100]); ax.tick_params(labelsize=13)
            ax.grid(alpha=.18); ax.spines[['top','right']].set_visible(False)
            ax.legend(frameon=False,fontsize=13,loc='lower left',ncol=2)
            ax.set_xlabel('Bộ dữ liệu',fontsize=14)
            ax.set_ylabel('F1 chọn đặc trưng trung bình (%)' if metric=='f1' else 'Tỷ lệ chọn đúng X11 trung bình (%)',fontsize=14)
        fig.text(.5,.065,'Validation · tương quan đều ρ = 0,9 · 10 seed (200–209) · vùng mờ: trung bình ± độ lệch chuẩn',ha='center',fontsize=11,color='#52514e')
        fig.savefig(out/f'slide22_f1_switch_lambda_{lam}.png',dpi=200,facecolor='white')
        fig.savefig(out/f'slide22_f1_switch_lambda_{lam}.svg',facecolor='white')
