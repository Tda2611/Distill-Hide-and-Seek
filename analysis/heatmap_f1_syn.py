from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

data = np.array([[99.7,100.0,99.5,96.9,97.0,96.6], [95.0,97.2,88.8,89.0,88.2,90.7], [63.9,94.9,92.0,65.6,66.7,72.3], [20.7,100.0,96.4,51.1,47.8,51.1], [31.2,74.6,42.9,38.1,47.0,53.3]])
names=['Hide&Seek','REAL-x','SHAP','LIME','L2X']
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(12,5.8),layout='constrained')
im=ax.imshow(data,cmap='Blues',vmin=0,vmax=100,aspect='auto')
ax.set_xticks(range(6),[f'Syn{i}' for i in range(1,7)],fontsize=18)
ax.set_yticks(range(5),names,fontsize=18)
ax.tick_params(length=0,pad=10)
ax.set_xticks(np.arange(-.5,6,1),minor=True); ax.set_yticks(np.arange(-.5,5,1),minor=True)
ax.grid(which='minor',color='white',linewidth=2); ax.tick_params(which='minor',bottom=False,left=False)
for i in range(5):
    for j in range(6):
        ax.text(j,i,f'{data[i,j]:.1f}',ha='center',va='center',fontsize=18,weight='bold',color='white' if data[i,j]>=60 else '#143047')
for spine in ax.spines.values(): spine.set_visible(False)
cb=fig.colorbar(im,ax=ax,pad=.025,shrink=.91); cb.ax.tick_params(labelsize=13); cb.set_ticks([0,25,50,75,100])
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'heatmap_f1_syn.png',dpi=200,facecolor='white')
fig.savefig(out/'heatmap_f1_syn.svg',facecolor='white')
