import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_predict
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb
R='data/raw'
ad=pd.read_csv(f'{R}/petfinder-adoption-prediction/train/train.csv')
y=ad['AdoptionSpeed'].values
num=['Type','Age','Breed1','Breed2','Gender','Color1','Color2','Color3','MaturitySize',
     'FurLength','Vaccinated','Dewormed','Sterilized','Health','Quantity','Fee','State',
     'VideoAmt','PhotoAmt']
X=ad[num].copy()
d=ad['Description'].fillna('')
X['desc_len']=d.str.len(); X['desc_words']=d.str.split().str.len(); X['has_desc']=(d.str.len()>0).astype(int)
cols=list(X.columns); X=X.values.astype(float)
g=ad['RescuerID'].values

print("rescuers:",ad['RescuerID'].nunique(),"pets:",len(ad))
vc=ad['RescuerID'].value_counts()
print("top rescuer listing counts:",vc.head(5).tolist())
print(f"share of pets from top-100 rescuers: {vc.head(100).sum()/len(ad):.1%}")

mdl=lambda: lgb.LGBMRegressor(n_estimators=600,learning_rate=0.04,num_leaves=31,verbose=-1)
def qwk(p): return cohen_kappa_score(y,np.clip(np.digitize(p,[0.5,1.5,2.5,3.5]),0,4),weights='quadratic')

p_rand=cross_val_predict(mdl(),X,y,cv=StratifiedKFold(5,shuffle=True,random_state=42))
p_grp =cross_val_predict(mdl(),X,y,cv=GroupKFold(5),groups=g)
print(f"\n  random 5-fold          QWK = {qwk(p_rand):.4f}   <- what most public notebooks report")
print(f"  GroupKFold by Rescuer  QWK = {qwk(p_grp):.4f}   <- honest, no rescuer leakage")
print(f"  leakage inflation      = {qwk(p_rand)-qwk(p_grp):+.4f}")

m=mdl().fit(X,y)
imp=sorted(zip(cols,m.feature_importances_),key=lambda t:-t[1])
print("\n  top features:")
for c,v in imp[:12]: print(f"    {c:14} {v}")
