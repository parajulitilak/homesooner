import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
import lightgbm as lgb
R='data/raw'
rng=np.random.RandomState(42)

print("="*70); print("PAWPULARITY: how much signal is actually there?"); print("="*70)
pw=pd.read_csv(f'{R}/petfinder-pawpularity-score/train.csv')
meta=[c for c in pw.columns if c not in ('Id','Pawpularity')]
y=pw['Pawpularity'].values.astype(float)
X=pw[meta].values.astype(float)
print(f"rows={len(pw)}  target mean={y.mean():.2f} sd={y.std():.2f}")
print(f"metadata flags: {meta}")
kf=KFold(5,shuffle=True,random_state=42)
def rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))
# 1. predict the mean
p0=cross_val_predict(DummyRegressor(strategy='mean'),X,y,cv=kf)
print(f"\n  [baseline] predict-the-mean      RMSE = {rmse(y,p0):.4f}")
# 2. metadata-only ridge
p1=cross_val_predict(Ridge(alpha=1.0),X,y,cv=kf)
print(f"  [model]    ridge on 12 flags      RMSE = {rmse(y,p1):.4f}   (gain {rmse(y,p0)-rmse(y,p1):+.4f})")
# 3. metadata-only LGBM
p2=cross_val_predict(lgb.LGBMRegressor(n_estimators=400,learning_rate=0.03,num_leaves=15,verbose=-1),X,y,cv=kf)
print(f"  [model]    lgbm on 12 flags       RMSE = {rmse(y,p2):.4f}   (gain {rmse(y,p0)-rmse(y,p2):+.4f})")
print("\n  -> Pawpularity metadata carries almost no signal; image content is the only hope,")
print("     and the original competition's winning RMSE was ~17.0 vs ~20.6 for the mean.")

print(); print("="*70); print("ADOPTION SPEED: signal check on tabular features"); print("="*70)
ad=pd.read_csv(f'{R}/petfinder-adoption-prediction/train/train.csv')
print(f"rows={len(ad)}")
ya=ad['AdoptionSpeed'].values
print("class balance:", np.bincount(ya)/len(ya))
num=['Type','Age','Breed1','Breed2','Gender','Color1','Color2','Color3','MaturitySize',
     'FurLength','Vaccinated','Dewormed','Sterilized','Health','Quantity','Fee','State',
     'VideoAmt','PhotoAmt']
Xa=ad[num].copy()
Xa['desc_len']=ad['Description'].fillna('').str.len()
Xa['desc_words']=ad['Description'].fillna('').str.split().str.len()
Xa['has_desc']=(ad['Description'].fillna('').str.len()>0).astype(int)
Xa['fee_free']=(ad['Fee']==0).astype(int)
Xa=Xa.values.astype(float)
from sklearn.metrics import cohen_kappa_score
skf=StratifiedKFold(5,shuffle=True,random_state=42)
pa=cross_val_predict(lgb.LGBMRegressor(n_estimators=600,learning_rate=0.04,num_leaves=31,verbose=-1),
                     Xa,ya,cv=skf)
# threshold to ints
def qwk_at(p,th):
    q=np.digitize(p,th)
    return cohen_kappa_score(ya,q,weights='quadratic')
best=max([( qwk_at(pa,[0.5+i for i in range(4)]),'naive')],key=lambda x:x[0])
print(f"\n  [baseline] predict majority class QWK = {cohen_kappa_score(ya,np.full_like(ya,ya.mean().round().astype(int)),weights='quadratic'):.4f}")
print(f"  [model]    lgbm tabular+desc     QWK = {best[0]:.4f}")
print(f"  [model]    lgbm tabular+desc     RMSE= {rmse(ya.astype(float),pa):.4f}  (sd={ya.std():.4f})")
