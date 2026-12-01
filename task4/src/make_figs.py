import fitz, pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R='C:/Users/MSI/nlp-task3/task4/'; F=R+'fig/'
NAVY='#1B2A41'; TEAL='#0F8B8D'; AMB='#E09F3E'; RED='#B23A48'; GR='#8A94A6'; LG='#E8ECF1'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':10})
# --- extract Task 3 figs (Fig 2 LDA prevalence, Fig 3 FinBERT PCA) from the submitted PDF
d=fitz.open(r'C:/Users/MSI/Downloads/NLP___Final_Project_Task_3.pdf')
for pn,name in ((2,'lda'),(3,'pca')):
    for im in d[pn].get_images(full=True):
        pix=fitz.Pixmap(d,im[0])
        if pix.n>4: pix=fitz.Pixmap(fitz.csRGB,pix)
        if pix.width>600: pix.save(F+'t3_'+name+'.png'); print(name,pix.width,pix.height)
# --- ablation (numbers from Task 3 report, Table 1; persistence from Task 2 Table 3)
M=['Majority\n(always up)','Persistence\n(B1)','A\nPrice only','B\n+ basic NLP','C1\n+ LDA','C2\n+ FinBERT','C3\n+ both']
acc=[.579,.545,.545,.500,.522,.573,.545]; lo=[.511,.489,.472,.433,.466,.511,.478]; hi=[.652,.618,.624,.568,.584,.640,.624]
f1=[.367,.533,.470,.488,.493,.518,.484]
fig,ax=plt.subplots(1,2,figsize=(10,3.6))
col=[GR,GR,NAVY,NAVY,TEAL,TEAL,TEAL]
x=np.arange(len(M))
ax[0].bar(x,acc,color=col,width=.65); ax[0].errorbar(x,acc,yerr=[np.array(acc)-lo,np.array(hi)-acc],fmt='none',ecolor='#333',capsize=3,lw=1)
ax[0].axhline(.579,color=RED,ls='--',lw=1); ax[0].text(6.45,.59,'majority .579',color=RED,ha='right',fontsize=8)
ax[0].set_ylim(.35,.72); ax[0].set_xticks(x); ax[0].set_xticklabels(M,fontsize=7); ax[0].set_title('Test accuracy (95% block-bootstrap CI)',fontsize=10,loc='left')
for i,v in enumerate(acc): ax[0].text(i,hi[i]+.008,f'{v:.3f}',ha='center',fontsize=8,color='#333')
ax[0].set_ylim(.35,.70)
ax[1].bar(x,f1,color=col,width=.65); ax[1].set_ylim(.3,.58); ax[1].set_xticks(x); ax[1].set_xticklabels(M,fontsize=7); ax[1].set_title('Test macro-F1 (primary metric)',fontsize=10,loc='left')
for i,v in enumerate(f1): ax[1].text(i,v+.005,f'{v:.3f}',ha='center',fontsize=8)
plt.tight_layout(); plt.savefig(F+'ablation.png',dpi=200); plt.close()
# --- correlation chart
c=pd.read_csv(R+'corr.csv')
lab={'news_count':'Total headline count','armed_conflict_count':'Armed conflict count','sanctions_count':'Sanctions count','trade_conflict_count':'Trade conflict count','energy_geopolitics_count':'Energy geopolitics count','political_instability_count':'Political instability count','monetary_geoeconomic_count':'Monetary/geoeconomic count','lm_neg':'LM negative-word share','lm_net':'LM net tone','ret_lag_0':"[price] today's return",'momentum_5':'[price] 5-day momentum','volatility_20':'[price] 20-day volatility','ma_distance_20':'[price] distance to 20d MA'}
c['l']=c.feature.map(lab); c=c.iloc[::-1]
fig,ax=plt.subplots(1,2,figsize=(10,3.9),sharey=True)
for a,k,t in ((ax[0],'dir','Spearman rho with next-day return (direction)'),(ax[1],'abs','Spearman rho with next-day |return| (size of move)')):
    cols=[AMB if f.startswith(('ret','mom','vol','ma_')) else TEAL for f in c.feature]
    a.barh(c.l,c['rho_'+k],color=cols); a.axvline(0,color='#333',lw=.8)
    for i,(r,p) in enumerate(zip(c['rho_'+k],c['p_'+k])):
        if p<.05: a.text(r+(.006 if r>=0 else -.006),i,'*',va='center',ha='left' if r>=0 else 'right',fontsize=13,color=RED)
    a.set_xlim(-.12,.26); a.set_title(t,fontsize=9,loc='left'); a.tick_params(axis='y',labelsize=8)
plt.tight_layout(); plt.savefig(F+'corr.png',dpi=200); plt.close()
# --- monthly accuracy vs up-share
m=pd.read_csv(R+'monthly.csv'); m=m[m.n>=10]
fig,ax=plt.subplots(figsize=(6.4,3.3))
ax.plot(m.month,m.B2,'-o',color=NAVY,label='B2 price-only'); ax.plot(m.month,m.M4,'-o',color=TEAL,label='M4 + basic NLP'); ax.plot(m.month,m.up,'--',color=GR,label='share of up-days')
ax2=ax.twinx(); ax2.bar(m.month,m.absret,color=AMB,alpha=.28,width=.5); ax2.set_ylim(0,1.2); ax2.set_ylabel('mean |next-day return| %',fontsize=8); ax2.spines['top'].set_visible(False)
ax.set_ylim(.2,.85); ax.set_ylabel('accuracy'); ax.tick_params(axis='x',labelsize=7,rotation=45); ax.legend(fontsize=7,loc='upper left',ncol=3,frameon=False); ax.set_title('Monthly test accuracy (Task 2 models, same 178 test days)',fontsize=9,loc='left')
ax.set_zorder(ax2.get_zorder()+1); ax.patch.set_visible(False)
plt.tight_layout(); plt.savefig(F+'monthly.png',dpi=200); plt.close()
# --- architecture diagram
def box(ax,x,y,w,h,t,fc,ec,fs=8,tc='#111'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.06',fc=fc,ec=ec,lw=1.2)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color=tc)
def arr(ax,x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',color='#444',lw=1.2))
fig,ax=plt.subplots(figsize=(10,4.3)); ax.set_xlim(0,10); ax.set_ylim(0,4.3); ax.axis('off')
ax.text(.05,4.05,'BASELINE  (time-series only)',fontsize=9,weight='bold',color=NAVY)
box(ax,.05,3.1,1.9,.7,'JISDOR USD/IDR\n1,202 trading days','#DDEBF7',NAVY)
box(ax,2.35,3.1,2.6,.7,'13 price features: return lag 0-4,\nmomentum 5/20, vol 20, MA-20, weekday','#DDEBF7',NAVY,fs=7)
box(ax,5.35,3.1,1.9,.7,'Impute > scale >\nlogistic regression','#E8ECF1',GR)
box(ax,7.65,3.1,2.2,.7,'P(USD/IDR up tomorrow)\n-> direction','#DFF2EC',TEAL)
arr(ax,1.95,3.45,2.35,3.45); arr(ax,4.95,3.45,5.35,3.45); arr(ax,7.25,3.45,7.65,3.45)
ax.text(.05,2.75,'MULTIMODAL  (early fusion)',fontsize=9,weight='bold',color=TEAL)
box(ax,.05,1.55,1.9,.9,'CNBC headlines\n10,997, 6 geopolitical\ncategories','#DDEBF7',NAVY)
box(ax,2.35,2.0,2.1,.55,'LDA topics (K=6)\nstatic, bag-of-words','#FCEBD0',AMB)
box(ax,2.35,1.2,2.1,.65,'FinBERT (frozen)\nmean-pool 768-d, contextual','#FCEBD0',AMB)
box(ax,4.85,1.2,1.75,1.35,'Daily mean per\ntrade date >\nPCA(16) > 3-day\ntrailing mean\n+ has_news, count','#FCEBD0',AMB,fs=7.5)
box(ax,6.9,1.55,1.4,.9,'Concat with 13\nprice features\n(21/31/37 dims)','#E8ECF1',GR,fs=7.5)
box(ax,8.6,1.55,1.3,.9,'Same logistic\nregression\n> P(up)','#DFF2EC',TEAL,fs=7.5)
arr(ax,1.95,2.0,2.35,2.27); arr(ax,1.95,2.0,2.35,1.52); arr(ax,4.45,2.27,4.85,2.0); arr(ax,4.45,1.52,4.85,1.85); arr(ax,6.6,1.9,6.9,1.9); arr(ax,8.3,2.0,8.6,2.0)
ax.annotate('',xy=(7.6,2.45),xytext=(7.6,3.1),arrowprops=dict(arrowstyle='->',color='#444',lw=1.2,ls='--'))
ax.text(7.7,2.65,'X_time',fontsize=8,color='#444')
ax.text(.05,.5,'Identical for every model: target (next-day direction), chronological 70/15/15 split with 1-day purge, classifier, 16-config tuning grid, test dates.\nEverything learned (vectoriser, LDA, PCA, scaler, classifier) is fit on the fit-window only.',fontsize=8,color='#333')
plt.savefig(F+'architecture.png',dpi=200,bbox_inches='tight'); plt.close()
