"""Reproduced median TPR/FDR transcribed from figure 10, report PDF p. 62."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

names=['Hide&Seek','REAL-x','SHAP','LIME','L2X']
data={
'Hide&Seek':[(99.7,0),(100,0),(99.2,0),(99,4.1),(97.2,2.9),(97.8,4.1)],
'REAL-x':[(100,7.9),(100,4.9),(81.6,.7),(98.3,16.7),(89,9.9),(88,5)],
'SHAP':[(63.9,36),(94.9,5.1),(92,8),(72.2,38.3),(74.2,37.8),(72.3,27.7)],
'LIME':[(20.7,79.3),(100,0),(96.4,3.6),(53.9,50.7),(50.4,54),(51.1,48.9)],
'L2X':[(31.2,68.8),(74.6,25.4),(42.9,57.1),(44,65.5),(53.5,56.8),(53.3,46.7)]}
fig,ax=plt.subplots(figsize=(14,5.6)); fig.patch.set_facecolor('white'); ax.set_xlim(0,11.1); ax.set_ylim(0,7.2); ax.axis('off')
ax.plot([0,11.1],[7.05,7.05],color='#425466',lw=1)
ax.text(.45,6.72,'Dữ liệu',ha='center',fontsize=19,weight='bold')
for k,name in enumerate(names):
    x=1.1+2*k
    ax.text(x+.95,6.72,name,ha='center',fontsize=19,weight='bold')
    ax.text(x+.48,6.15,'TPR',ha='center',fontsize=18,color='#33546b')
    ax.text(x+1.42,6.15,'FDR',ha='center',fontsize=18,color='#33546b')
    ax.plot([x,x],[.1,7.05],color='#d4dce3',lw=.65)
ax.plot([0,11.1],[5.8,5.8],color='#718596',lw=.8)
for i in range(6):
    y=5.25-i*.84
    ax.text(.45,y,'Syn'+str(i+1),ha='center',fontsize=19,weight='bold')
    present=[data[n][i] for n in names if n in data]
    max_t=max(v[0] for v in present); min_f=min(v[1] for v in present)
    for k,name in enumerate(names):
        x=1.1+2*k
        for j in range(2):
            value=data[name][i][j] if name in data else None
            best=value is not None and value==(max_t if j==0 else min_f)
            ax.text(x+.48+j*.94,y,'—' if value is None else f'{value:.1f}',ha='center',fontsize=19,weight='bold' if best else 'normal',color='#788b99' if value is None else '#142f43')
ax.plot([0,11.1],[.1,.1],color='#425466',lw=1)
fig.tight_layout(pad=1)
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'table_syn_reproduction.png',dpi=180,bbox_inches='tight')
fig.savefig(out/'table_syn_reproduction.svg',bbox_inches='tight')
