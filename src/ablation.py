import numpy as np, pandas as pd, warnings, sys
warnings.filterwarnings('ignore'); sys.path.insert(0,'src')
from features import build, api_feats, R
from sklearn.model_selection import GroupKFold
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb
ad=pd.read_csv(f'{R}/train/train.csv'); y=ad['AdoptionSpeed'].values.astype(float); g=ad['RescuerID'].values
def qwk_opt(p):
    # thresholds fitted to match the training class distribution (standard for this metric)
    cdf=np.cumsum(np.bincount(y.astype(int)))[:-1]/len(y); th=np.quantile(p,cdf)
    return cohen_kappa_score(y,np.digitize(p,th),weights='quadratic')
def cv(X,seeds=(0,1,2)):
    out=[]
    for s in seeds:
        p=np.zeros(len(y))
        for tr,te in GroupKFold(5,shuffle=True,random_state=s).split(X,y,groups=g):
            m=lgb.LGBMRegressor(n_estimators=800,learning_rate=0.02,num_leaves=31,min_child_samples=40,
                                subsample=0.8,subsample_freq=1,colsample_bytree=0.7,verbose=-1,random_state=s)
            m.fit(X.iloc[tr],y[tr]); p[te]=m.predict(X.iloc[te])
        out.append((qwk_opt(p),np.sqrt(np.mean((p-y)**2))))
    a=np.array(out); return a[:,0].mean(),a[:,0].std(),a[:,1].mean()
base=ad[['Type','Age','Breed1','Breed2','Gender','Color1','Color2','Color3','MaturitySize','FurLength',
         'Vaccinated','Dewormed','Sterilized','Health','Quantity','Fee','State','VideoAmt','PhotoAmt']].astype(float)
base['desc_len']=ad['Description'].fillna('').str.len()
Xt=build(ad); A=api_feats(ad)
res={}
for name,X in [('A. tabular + desc length (previous)',base),
               ('B. + browser text features',Xt),
               ('C. + Google Vision/NL API features',pd.concat([Xt,A],axis=1))]:
    q,sd,r=cv(X); res[name]=q
    print(f"{name:40} QWK {q:.4f} ± {sd:.4f}   RMSE {r:.4f}   ({X.shape[1]} feats)",flush=True)
