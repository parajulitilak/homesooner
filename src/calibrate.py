"""Turn the regression score into honest, out-of-fold calibrated outcome probabilities, and
check which photo properties the model rewards (so UI advice is grounded in the model)."""
import numpy as np, pandas as pd, json, warnings, sys
warnings.filterwarnings('ignore'); sys.path.insert(0,'src')
from features import build, R
from ablation_core import PARAMS, oof
import lightgbm as lgb
ad=pd.read_csv(f'{R}/train/train.csv'); y=ad['AdoptionSpeed'].values.astype(int)
im=pd.read_csv('data/image_stats.csv')
I=ad[['PetID']].merge(im,on='PetID',how='left').drop(columns='PetID'); I.index=ad.index
X=pd.concat([build(ad),I],axis=1)
P=np.mean([oof(X,ad,seed=s) for s in (0,1,2)],axis=0)   # OOF score, 3-seed average
NB=10; edges=np.quantile(P,np.linspace(0,1,NB+1)); edges[0]=-np.inf; edges[-1]=np.inf
b=np.clip(np.digitize(P,edges[1:-1]),0,NB-1)
print("decile | n    | P(adopted<=7d) P(<=30d) P(<=90d) P(not in 100d)")
table=[]
for k in range(NB):
    yy=y[b==k]; pr=np.bincount(yy,minlength=5)/len(yy)
    c7=pr[:2].sum(); c30=pr[:3].sum(); c90=pr[:4].sum()
    table.append(dict(lo=float(edges[k]),hi=float(edges[k+1]),probs=pr.tolist()))
    print(f"  {k:2}   | {len(yy):4} |   {c7:.2f}          {c30:.2f}     {c90:.2f}      {pr[4]:.2f}")
json.dump(dict(edges=edges[1:-1].tolist(),probs=[t['probs'] for t in table]),open('models/calibration.json','w'),indent=1)
# Monotonicity sanity check of the calibration
p4=[t['probs'][4] for t in table]
print("P(not adopted) increasing across deciles:", all(np.diff(p4)>-0.02))

m=lgb.LGBMRegressor(**PARAMS,random_state=0).fit(X,y)
print("\nPhoto features: partial dependence (predicted speed, LOWER = faster) at their 10th/50th/90th pct")
for f in ['img_sharp','img_luma','img_contrast','img_colorful','img_dark','img_bright','img_center_gain','img_w','img_aspect']:
    q=X[f].quantile([.1,.5,.9]).values; vals=[]
    for v in q:
        M=X.copy(); M[f]=v; vals.append(m.predict(M).mean())
    print(f"  {f:16} p10 {vals[0]:.3f}   p50 {vals[1]:.3f}   p90 {vals[2]:.3f}   (spread {max(vals)-min(vals):.3f})")
