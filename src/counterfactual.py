import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
R='data/raw'
ad=pd.read_csv(f'{R}/petfinder-adoption-prediction/train/train.csv')
y=ad['AdoptionSpeed'].values.astype(float)
num=['Type','Age','Breed1','Breed2','Gender','Color1','Color2','Color3','MaturitySize',
     'FurLength','Vaccinated','Dewormed','Sterilized','Health','Quantity','Fee','State',
     'VideoAmt','PhotoAmt']
d=ad['Description'].fillna('')
X=ad[num].copy()
X['desc_len']=d.str.len(); X['desc_words']=d.str.split().str.len(); X['has_desc']=(d.str.len()>0).astype(int)
cols=list(X.columns); Xv=X.values.astype(float); g=ad['RescuerID'].values

# honest out-of-fold model for counterfactuals
gkf=GroupKFold(5); models=[]
for tr,te in gkf.split(Xv,y,groups=g):
    m=lgb.LGBMRegressor(n_estimators=600,learning_rate=0.04,num_leaves=31,verbose=-1).fit(Xv[tr],y[tr])
    models.append((m,te))
def pred(M): return np.mean([m.predict(M) for m,_ in models],axis=0)

base=pred(Xv)
print("AdoptionSpeed: 0=same day, 1=1-7d, 2=8-30d, 3=31-90d, 4=no adoption in 100d (LOWER=faster)")
print(f"mean predicted speed (baseline) = {base.mean():.4f}\n")

iP=cols.index('PhotoAmt'); iL=cols.index('desc_len'); iW=cols.index('desc_words')

print("=== Counterfactual: raise PhotoAmt to at least N (association, not proven causation)")
for N in [1,3,5,8]:
    M=Xv.copy(); M[:,iP]=np.maximum(M[:,iP],N)
    delta=pred(M).mean()-base.mean()
    print(f"  PhotoAmt >= {N}:  mean predicted speed {delta:+.4f}  ({'faster' if delta<0 else 'slower'})")

print("\n=== Marginal effect by the listing's CURRENT photo count")
for lo,hi in [(0,0),(1,1),(2,3),(4,6),(7,100)]:
    sel=(ad['PhotoAmt']>=lo)&(ad['PhotoAmt']<=hi)
    if sel.sum()<30: continue
    M=Xv.copy(); M[:,iP]=np.maximum(M[:,iP],5)
    delta=(pred(M)[sel.values]-base[sel.values]).mean()
    print(f"  current photos {lo}-{hi} (n={sel.sum():5}): raising to 5 -> {delta:+.4f}   actual mean speed {y[sel.values].mean():.3f}")

print("\n=== Counterfactual: description length")
med_len=int(np.median(X['desc_len'][X['desc_len']>0])); med_w=int(np.median(X['desc_words'][X['desc_words']>0]))
print(f"  (median non-empty description: {med_len} chars / {med_w} words)")
for mult,label in [(1.0,'to median'),(2.0,'to 2x median')]:
    M=Xv.copy()
    M[:,iL]=np.maximum(M[:,iL],med_len*mult); M[:,iW]=np.maximum(M[:,iW],med_w*mult)
    delta=pred(M).mean()-base.mean()
    print(f"  lengthen description {label}: {delta:+.4f}")

print("\n=== Who is worst served right now (the targeting signal for fundraising)")
noph=(ad['PhotoAmt']==0); nodesc=(X['desc_len']==0)
print(f"  listings with 0 photos      : {noph.sum():5}  ({noph.mean():.1%})  mean speed {y[noph.values].mean():.3f} vs overall {y.mean():.3f}")
print(f"  listings with no description: {nodesc.sum():5}  ({nodesc.mean():.1%})  mean speed {y[nodesc.values].mean():.3f}")
