"""Biểu đồ dựa trên experiment3_correlated_by_dataset.csv, 21 seed, λ=0.1."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rho=np.array([.7,.8,.9])
syn5=[88.19182357480429,82.28344894423513,71.4775254233278]
syn6=[86.41778929456666,81.50898134193386,62.62483365374222]
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(11.5,6.5),layout='constrained')
fig.patch.set_facecolor('white')
for y,name,color,offset in [(syn5,'Syn5','#147dba',2.5),(syn6,'Syn6','#e07432',-4.2)]:
    ax.plot(rho,y,'o-',lw=3.5,markersize=10,color=color,label=name)
    for x,v in zip(rho,y):
        ax.annotate(f'{v:.1f}'.replace('.',','),(x,v),xytext=(0,offset*4),textcoords='offset points',ha='center',fontsize=16,weight='bold',color=color)
ax.set_xticks(rho,['0,7','0,8','0,9'],fontsize=15)
ax.set_yticks(np.arange(50,101,10)); ax.tick_params(axis='y',labelsize=14)
ax.set_ylim(50,101); ax.set_xlim(.68,.92)
ax.set_xlabel('Hệ số tương quan ρ',fontsize=17,labelpad=12)
ax.set_ylabel('F1 chọn đặc trưng (%)',fontsize=17,labelpad=12)
ax.grid(axis='y',alpha=.22); ax.spines[['top','right']].set_visible(False)
ax.legend(loc='lower left',frameon=False,fontsize=16,ncol=2)
ax.set_title('Tương quan cao và chất lượng chọn đặc trưng',fontsize=20,weight='bold',pad=18)
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'slide18_syn56_f1.png',dpi=200,facecolor='white')
fig.savefig(out/'slide18_syn56_f1.svg',facecolor='white')
