"""Paired F1 deltas from the lambda_full results, two slide-ready panels."""
from pathlib import Path
import json, tarfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
data={}
with tarfile.open(root/'results/archives/lambda_full_results.tar.gz') as t:
    for lam in ('0.1','0.3'):
        file=f'experiments/lambda_full_20261121_183023_lam{lam}/metrics.jsonl'
        rows=[json.loads(line) for line in t.extractfile(file) if line.strip()]
        data[lam]=rows
surface='#fcfcfb'; pos='#1b9e8e'; neg='#d85f62'; ink='#172e3c'
plt.rcParams.update({'font.family':['Segoe UI','DejaVu Sans'],'svg.fonttype':'none','figure.facecolor':surface,'axes.facecolor':surface,'savefig.facecolor':surface})
fig,axes=plt.subplots(1,2,figsize=(15,6.8),sharey=True)
fig.subplots_adjust(left=.075,right=.98,top=.80,bottom=.20,wspace=.32)
fig.text(.075,.94,'Distill thay đổi F1 khác nhau theo bộ dữ liệu',fontsize=22,weight='bold',color=ink)
fig.text(.075,.89,'Chênh lệch F1 chọn đặc trưng: Distill trừ Fixed',fontsize=14,color='#52514e')
for ax,lam in zip(axes,('0.1','0.3')):
    deltas=[]; wins=[]
    for ds in [f'Syn{i}' for i in range(1,7)]:
        a={r['seed']:r['f1'] for r in data[lam] if r['dataset']==ds and r['method']=='fixed'}
        b={r['seed']:r['f1'] for r in data[lam] if r['dataset']==ds and r['method']=='distill'}
        assert set(a)==set(b)==set(range(200,210))
        dif=np.array([b[s]-a[s] for s in sorted(a)])
        deltas.append(float(dif.mean())); wins.append(int((dif>0).sum()))
    y=np.arange(6)
    ax.barh(y,deltas,color=[pos if v>=0 else neg for v in deltas],height=.56)
    ax.axvline(0,color='#a9b8bd',linewidth=1)
    ax.set_yticks(y,[f'Syn{i}' for i in range(1,7)],fontsize=13,color=ink); ax.invert_yaxis()
    ax.set_xlim(-28,48); ax.set_xticks([-20,0,20,40],['−20','0','+20','+40']); ax.tick_params(axis='x',length=0,labelsize=10,colors='#72818a'); ax.tick_params(axis='y',length=0)
    for i,(v,w) in enumerate(zip(deltas,wins)):
        ax.text(v+(1 if v>=0 else -1),i,('+' if v>=0 else '−')+f'{abs(v):.2f}'.replace('.',','),va='center',ha='left' if v>=0 else 'right',fontsize=11,weight='bold',color=pos if v>=0 else neg)
        ax.text(47,i,f'{w}/10',ha='right',va='center',fontsize=11,color='#536571')
    ax.set_title('λmax = '+lam.replace('.',','),loc='left',fontsize=17,weight='bold',pad=15,color=ink)
    ax.text(47,-.64,'Số seed thắng',ha='right',fontsize=10,color='#71838c')
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlabel('Chênh lệch F1 (điểm phần trăm)',fontsize=11,color='#536571',labelpad=12)
fig.text(.075,.09,'■  Giảm F1',color=neg,fontsize=12); fig.text(.18,.09,'■  Tăng F1',color=pos,fontsize=12)
fig.text(.075,.045,'Validation · ρ = 0,9 · 10 seed (200–209) · ghép cặp theo seed trong cùng pipeline',fontsize=10,color='#71838c')
out=Path(__file__).resolve().parents[1]/'figures'
fig.savefig(out/'slide21_chenh_lech_lambda.png',dpi=200,facecolor=surface)
fig.savefig(out/'slide21_chenh_lech_lambda.svg',facecolor=surface)

for lam in ('0.1','0.3'):
    f,ax=plt.subplots(figsize=(8,5.4),facecolor=surface)
    f.subplots_adjust(left=.13,right=.95,top=.84,bottom=.12)
    ax.set_facecolor(surface)
    deltas=[]; wins=[]
    for ds in [f'Syn{i}' for i in range(1,7)]:
        a={r['seed']:r['f1'] for r in data[lam] if r['dataset']==ds and r['method']=='fixed'}
        b={r['seed']:r['f1'] for r in data[lam] if r['dataset']==ds and r['method']=='distill'}
        assert set(a)==set(b)==set(range(200,210))
        dif=np.array([b[s]-a[s] for s in sorted(a)])
        deltas.append(float(dif.mean())); wins.append(int((dif>0).sum()))
    y=np.arange(6)
    ax.set_title('λmax = '+lam.replace('.',','),loc='left',fontsize=18,weight='bold',color=ink,pad=14)
    ax.barh(y,deltas,color=[pos if v>=0 else neg for v in deltas],height=.56)
    ax.axvline(0,color='#a9b8bd',linewidth=1)
    ax.set_yticks(y,[f'Syn{i}' for i in range(1,7)],fontsize=16,color=ink); ax.invert_yaxis()
    ax.set_xlim(-28,48); ax.set_xticks([-20,0,20,40],['−20','0','+20','+40']); ax.tick_params(axis='x',length=0,labelsize=12,colors='#72818a'); ax.tick_params(axis='y',length=0)
    for i,(v,w) in enumerate(zip(deltas,wins)):
        ax.text(v+(1 if v>=0 else -1),i,('+' if v>=0 else '−')+f'{abs(v):.2f}'.replace('.',','),va='center',ha='left' if v>=0 else 'right',fontsize=14,weight='bold',color=pos if v>=0 else neg)
        ax.text(47,i,f'{w}/10',ha='right',va='center',fontsize=14,color='#536571')
    for sp in ax.spines.values(): sp.set_visible(False)
    f.savefig(out/f'slide21_delta_lam{lam}.png',dpi=220,facecolor=surface)
    f.savefig(out/f'slide21_delta_lam{lam}.svg',facecolor=surface)
