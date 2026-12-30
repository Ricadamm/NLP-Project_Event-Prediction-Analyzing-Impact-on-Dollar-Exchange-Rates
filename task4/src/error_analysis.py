"""Task 4 supporting analysis: exploratory correlations + misprediction dates.
Reads only files already in the repo (splits, aligned headlines, Task 2 predictions)."""
import pandas as pd, numpy as np, json
from scipy import stats
from pathlib import Path
R = Path(__file__).resolve().parents[2].as_posix() + '/'
O=R+'task4/'
tr,va,te=[pd.read_csv(R+f'data/splits/{s}.csv') for s in ('train','validation','test')]
al=pd.concat([tr.assign(split='train'),va.assign(split='val'),te.assign(split='test')])
al['abs_next']=al.next_return_pct.abs()
out={}
# --- exploratory correlations (Spearman) over all 1181 days
rows=[]
for c in ['news_count','armed_conflict_count','sanctions_count','trade_conflict_count','energy_geopolitics_count','political_instability_count','monetary_geoeconomic_count','lm_neg','lm_net']:
    r1,p1=stats.spearmanr(al[c],al.next_return_pct); r2,p2=stats.spearmanr(al[c],al.abs_next)
    rows.append(dict(feature=c,rho_dir=r1,p_dir=p1,rho_abs=r2,p_abs=p2))
# price features for reference
for c in ['ret_lag_0','momentum_5','volatility_20','ma_distance_20']:
    r1,p1=stats.spearmanr(al[c],al.next_return_pct); r2,p2=stats.spearmanr(al[c],al.abs_next)
    rows.append(dict(feature=c,rho_dir=r1,p_dir=p1,rho_abs=r2,p_abs=p2))
corr=pd.DataFrame(rows); corr.to_csv(O+'corr.csv',index=False); print(corr.round(3).to_string())
# --- test predictions (Task 2: B2 = Task3 'A', M4 = Task3 'B')
p=pd.read_csv(R+'data/processed/task2_test_predictions.csv').merge(te[['date','next_return_pct','news_count','volatility_20']],on='date')
p['abs_next']=p.next_return_pct.abs()
for m in ['B0','B1','B2','M4']: p[m+'_ok']=(p[m+'_pred']==p.y_true)
big=p.abs_next>0.336
out['test_acc_big_moves']={m:float(p.loc[big,m+'_ok'].mean()) for m in ['B1','B2','M4']}
out['test_acc_small_moves']={m:float(p.loc[~big,m+'_ok'].mean()) for m in ['B1','B2','M4']}
out['n_big']=int(big.sum()); out['n_small']=int((~big).sum())
p['month']=p.date.str[:7]
mon=p.groupby('month').agg(n=('y_true','size'),up=('y_true','mean'),B2=('B2_ok','mean'),M4=('M4_ok','mean'),B1=('B1_ok','mean'),absret=('abs_next','mean'),news=('news_count','mean')).round(3)
mon.to_csv(O+'monthly.csv'); print(mon.to_string())
# --- confident misses of M4 and B2, largest |return|
h=pd.read_csv(R+'data/processed/cnbc_headlines_aligned.csv',usecols=['title','effective_trade_date','matched_categories'])
def top(model,k=6):
    w=p[~p[model+'_ok']].copy()
    w['p']=w[model+'_proba']; w['conf']=(w.p-0.5).abs()
    w=w.sort_values('abs_next',ascending=False).head(k)
    res=[]
    for _,r in w.iterrows():
        hh=h[h.effective_trade_date==r.date].title.tolist()
        res.append(dict(date=r.date,y=int(r.y_true),p_up=round(float(r.p),3),next_ret=round(float(r.next_return_pct),3),n=len(hh),heads=hh[:3]))
    return res
out['B2_top']=top('B2'); out['M4_top']=top('M4')
# both wrong on same day
both=p[(~p.B2_ok)&(~p.M4_ok)]; out['both_wrong']=int(len(both)); out['both_wrong_big_share']=float((both.abs_next>0.336).mean())
out['share_pred_up']={m:float(p[m+'_pred'].mean()) for m in ['B1','B2','M4']}
# pred-up streak on the three biggest next-day moves
out['biggest_moves']=p.sort_values('abs_next',ascending=False).head(8)[['date','next_return_pct','y_true','B2_proba','M4_proba','news_count']].round(3).to_dict('records')
# news volume vs absolute move: quartiles
al['nq']=pd.qcut(al.news_count,4,labels=['Q1 quiet','Q2','Q3','Q4 busy'],duplicates='drop')
q=al.groupby('nq',observed=True).agg(n=('y','size'),up=('y','mean'),absmove=('abs_next','mean')).round(3); q.to_csv(O+'newsq.csv'); print(q)
# power: min detectable acc gap n=178 (McNemar-ish) ~ binomial ci half-width
n=178; out['ci_halfwidth_acc']=1.96*np.sqrt(0.55*0.45/n)
from scipy.stats import binomtest
out['binom_C2_vs_majority_p']=float(binomtest(round(0.573*178),178,0.579).pvalue)
out['binom_C2_vs_50_p']=float(binomtest(round(0.573*178),178,0.5).pvalue)
json.dump(out,open(O+'analysis.json','w'),indent=1,default=str)
print(json.dumps(out,indent=1,default=str)[:6000])

