from __future__ import annotations

import csv
import io
import os
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(os.environ.get('ECE253_ROOT', Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / 'outputs' / 'ECE253_clean70_degraded'
DL = Path(os.environ.get('ECE253_ARCHIVES', ROOT / 'archives'))
NAVY, TEAL, GOLD, RED = '#193540', '#0b8890', '#d5a847', '#b55945'
LIGHT = '#f7f4ee'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.facecolor':'white', 'savefig.facecolor':'white'})

def save(name):
    plt.savefig(OUT / name, bbox_inches='tight', pad_inches=.08, dpi=240)
    plt.close()

def zipcsv(name, ending):
    with zipfile.ZipFile(DL / name) as z:
        member = next(x for x in z.namelist() if x.endswith(ending))
        return list(csv.DictReader(io.StringIO(z.read(member).decode('utf-8-sig'))))

def box(ax, xy, wh, title, body, face='#edf5f4'):
    x,y=xy; w,h=wh
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012,rounding_size=.018',
                                linewidth=1.1,edgecolor='#97bbc0',facecolor=face))
    ax.text(x+.025,y+h-.075,title,weight='bold',color=NAVY,fontsize=12.5,va='top')
    ax.text(x+.025,y+h-.17,body,color='#45616c',fontsize=10.5,va='top',linespacing=1.15)

# Figure 1: complete system and experimental controls.
fig,ax=plt.subplots(figsize=(11.9,4.6)); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis('off')
ax.text(.01,.97,'Paired acquisition and task-level evaluation',fontsize=19,weight='bold',color=NAVY,va='top')
box(ax,(.01,.49),(.205,.36),'SOURCE','70 clean scenes\n53 / 11 / 6 split\nFour paired views')
box(ax,(.265,.49),(.21,.36),'ARTIFACT MODEL','0.16 exposure + noise\n9-18 px line PSF\nBlur then low light', '#f8f0e2')
box(ax,(.525,.49),(.21,.36),'RESTORATION','CLAHE / Zero-DCE\nCNN / Wiener / NAFNet\nBranch ordering', '#eaf5f3')
box(ax,(.785,.49),(.205,.36),'FIXED READER','Exact ID / CER\nPSNR / SSIM\nTarget / latency', '#e7eff0')
for x in [.225,.485,.745]:
    ax.add_patch(FancyArrowPatch((x,.67),(x+.03,.67),arrowstyle='-|>',mutation_scale=16,
                                 linewidth=1.7,color=TEAL))
box(ax,(.01,.11),(.30,.24),'SOURCE-LEVEL SPLIT','All variants stay together\nValidation selects checkpoint.', '#f4f6f6')
box(ax,(.35,.11),(.30,.24),'COMPARISON CONTROL','Matched IDs and OCR model\nTrue PSF marked as oracle.', '#f4f6f6')
box(ax,(.69,.11),(.30,.24),'TWO ENDPOINTS','Image fidelity and exact text\nare measured separately.', '#f4f6f6')
save('pipeline.pdf')

# Figure 2: same physically photographed source under 4 conditions.
ids=['C038','C040','C043']
conds=['clean','low_light','motion_blur','low_light_motion_blur']
labels=['Clean reference','Low light','Motion blur','Low light + blur']
fig,axs=plt.subplots(3,4,figsize=(11.6,5.6))
for i,k in enumerate(ids):
    for j,c in enumerate(conds):
        im=Image.open(DATA/c/(k+'.png')).convert('RGB')
        im.thumbnail((520,300))
        axs[i,j].imshow(im)
        axs[i,j].set_xticks([]); axs[i,j].set_yticks([])
        for sp in axs[i,j].spines.values(): sp.set_visible(True);sp.set_edgecolor('#d7e0df')
        if i==0: axs[i,j].set_title(labels[j],color=NAVY,fontsize=14,weight='bold')
        if j==0: axs[i,j].set_ylabel(k,fontsize=13,color=TEAL,weight='bold')
fig.subplots_adjust(wspace=.045,hspace=.15)
save('paired_grid.pdf')

# Figure 3: public IIIT5K, independent held-out confirmatory low-light results.
low=list(csv.DictReader(open(ROOT/'outputs/ECE253_confirmatory_lowlight_results/confirmatory_lowlight_400/summary.csv',newline='')))
low=[r for r in low if r['exposure']=='0.055' and r['method'] in ('raw','clahe','zero_dce','gate_fixed_denoise')]
order={'raw':0,'clahe':1,'zero_dce':2,'gate_fixed_denoise':3};low.sort(key=lambda r:order[r['method']])
fig,ax=plt.subplots(figsize=(5.4,3.25)); names=['Raw','CLAHE','Zero-DCE','Fixed denoise gate']
vals=[float(r['exact_pct']) for r in low]; cols=['#82949b',TEAL,GOLD,NAVY]
ax.barh(names[::-1],vals[::-1],color=cols[::-1],height=.58)
ax.set(xlim=(0,90),xlabel='Exact word accuracy (%)');ax.grid(axis='x',alpha=.16)
for y,v in enumerate(vals[::-1]):ax.text(v+.75,y,f'{v:.2f}%',va='center',fontsize=12,color=NAVY)
ax.set_title('IIIT5K, 400 paired words; exposure 0.055',loc='left',fontsize=14,weight='bold',color=NAVY)
save('lowlight_public.pdf')

# Figure 4: PSF mismatch is the crucial control.
blur=[r for r in csv.DictReader(open(ROOT/'outputs/ECE253_followup_results/followup_200_300/main_summary.csv',newline='')) if r['condition']=='blur']
want=['raw','nafnet','wiener_oracle','wiener_length_plus2','wiener_angle_plus15','wiener_both_error']
blur={r['method']:r for r in blur}
fig,ax=plt.subplots(figsize=(5.4,3.25)); y=np.arange(len(want));v=[100*float(blur[k]['exact_accuracy']) for k in want]
names=['Raw','NAFNet','Wiener: true PSF','Wiener: length +2','Wiener: angle +15°','Wiener: both errors']
ax.barh(y,v,color=['#82949b',TEAL,NAVY,GOLD,'#d7b877',RED],height=.61)
ax.invert_yaxis();ax.set_yticks(y,names);ax.set(xlim=(0,95),xlabel='Exact word accuracy (%)')
ax.grid(axis='x',alpha=.16);ax.set_title('IIIT5K blur, 300 paired words',loc='left',fontsize=14,weight='bold',color=NAVY)
for i,z in enumerate(v):ax.text(z+.8,i,f'{z:.1f}',va='center',fontsize=12,color=NAVY)
save('blur_psf.pdf')

# Figure 5: paired six-source image-fidelity and downstream retrieval.
rows=zipcsv('ECE253_clean70_clahe_residual_results.zip','test_per_image.csv')
sub=[r for r in rows if r['condition']=='low_light_motion_blur']
methods=['raw','clahe','clahe_residual'];labels=['Raw','CLAHE','CLAHE + bounded residual']
colors=['#82949b',TEAL,NAVY]
fig,axs=plt.subplots(1,3,figsize=(11.5,3.15),gridspec_kw={'width_ratios':[1.2,1.2,.9]})
for k,m in enumerate(methods):
    rr=[r for r in sub if r['method']==m]
    axs[0].bar(k,np.mean([float(r['psnr_db']) for r in rr]),color=colors[k],width=.64)
    axs[1].bar(k,np.mean([float(r['ssim']) for r in rr]),color=colors[k],width=.64)
    axs[2].bar(k,sum(int(r['target_hit_exact']) for r in rr),color=colors[k],width=.64)
for ax,title,lim in zip(axs,['PSNR (dB)','SSIM','Target found (of 6)'],[(0,22),(0,.7),(0,6.5)]):
    ax.set_title(title,fontsize=14,color=NAVY,weight='bold');ax.set_ylim(*lim)
    ax.set_xticks(range(3),labels,rotation=25,ha='right');ax.grid(axis='y',alpha=.16)
fig.subplots_adjust(wspace=.35)
save('mixed_endpoints.pdf')

# Figure 6: direct paired source gain, not a bar of unpaired averages.
by={(r['id'],r['method']):float(r['psnr_db']) for r in sub}
fig,ax=plt.subplots(figsize=(5.3,3.05))
for i,k in enumerate(sorted({r['id'] for r in sub})):
    z=[by[(k,m)] for m in methods]
    ax.plot(z,[i]*3,'-',color='#b9c9ca',lw=1.5,zorder=1)
    ax.scatter(z,[i]*3,c=colors,s=[40,40,55],zorder=3)
ax.set_yticks(range(6),sorted({r['id'] for r in sub}));ax.invert_yaxis()
ax.set_xlabel('PSNR against clean reference (dB)');ax.grid(axis='x',alpha=.15)
ax.set_title('Mixed degradation: six paired source scenes',loc='left',fontsize=14,color=NAVY,weight='bold')
ax.legend(['paired source','raw','CLAHE','bounded residual'],loc='lower right',frameon=False,fontsize=10)
save('mixed_paired.pdf')

# Figure 7: recognizer identity as a controlled variable.
s=zipcsv('ECE253_strong_recognizer_results.zip','summary.csv')
fig,ax=plt.subplots(figsize=(5.4,3.05)); x=np.arange(3); w=.34
for delta,model,color,label in [(-w/2,'rapidocr','#82949b','RapidOCR'),(w/2,'PP-OCRv6_medium_rec',NAVY,'PP-OCRv6')]:
    v=[float(next(r for r in s if r['condition']==c and r['view']=='raw' and r['model']==model)['exact_pct']) for c in ['low','blur','mixed']]
    ax.bar(x+delta,v,w,color=color,label=label)
ax.set_xticks(x,['Low light','Motion blur','Both']);ax.set_ylim(0,100);ax.set_ylabel('Exact word accuracy (%)')
ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=12);ax.grid(axis='y',alpha=.16)
ax.set_title('Frozen reader control, 500 words / condition',loc='left',fontsize=14,color=NAVY,weight='bold')
save('ocr_backend.pdf')

# Figure 8: transfer, with sample sizes in labels.
tr=zipcsv('ECE253_lstr_trocr_results.zip','summary.csv')
fig,axs=plt.subplots(1,2,figsize=(8,3.0)); methods=['old_rapid_gate','pretrained_trocr','finetuned_trocr']
for ax,split,title in zip(axs,['fresh_lstr_test','seen_estr_real'],['LSTR synthetic, n=1,000','ESTR real night, n=60']):
    vals=[float(next(r for r in tr if r['split']==split and r['method']==m)['exact_pct']) for m in methods]
    ax.bar(range(3),vals,color=['#82949b',GOLD,NAVY],width=.63)
    ax.set_xticks(range(3),['RapidOCR\ngate','TrOCR\npretrained','TrOCR\nfine-tuned'],fontsize=11)
    ax.set_ylim(0,100);ax.set_title(title,color=NAVY,fontsize=14,weight='bold');ax.grid(axis='y',alpha=.16)
    for i,v in enumerate(vals):ax.text(i,v+1,f'{v:.1f}%',ha='center',fontsize=11)
axs[0].set_ylabel('Exact word accuracy (%)')
save('transfer.pdf')

# Figure 9: qualitative paired restoration, shown at matching scale.
examples=ROOT/'outputs/ECE253_clean70_clahe_residual_audit'
fig,axs=plt.subplots(2,4,figsize=(11.6,3.55))
for i,k in enumerate(['C038','C042']):
    strip=Image.open(examples/f'{k}_low_light_motion_blur.jpg').convert('RGB')
    tile=strip.width//4
    for j in range(4):
        crop=strip.crop((j*tile,32,j*tile+tile,min(strip.height,260)))
        axs[i,j].imshow(crop)
        axs[i,j].axis('off')
        if i==0: axs[i,j].set_title(['Clean','Raw combined','CLAHE','CLAHE + residual'][j],fontsize=14,color=NAVY,weight='bold')
        if j==0: axs[i,j].text(-.02,.5,k,transform=axs[i,j].transAxes,rotation=90,
                              ha='right',va='center',fontsize=12,color=TEAL,weight='bold')
fig.subplots_adjust(wspace=.025,hspace=.12)
save('qualitative.pdf')
print('Created',len(list(OUT.glob('*.pdf'))),'vector figures in',OUT)
