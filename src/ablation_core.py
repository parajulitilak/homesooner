import numpy as np, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import cohen_kappa_score
PARAMS=dict(n_estimators=800,learning_rate=0.02,num_leaves=31,min_child_samples=40,
            subsample=0.8,subsample_freq=1,colsample_bytree=0.7,verbose=-1)
def thresholds(p,y):
    cdf=np.cumsum(np.bincount(y.astype(int),minlength=5))[:-1]/len(y); return np.quantile(p,cdf)
def qwk(p,y): return cohen_kappa_score(y,np.digitize(p,thresholds(p,y)),weights='quadratic')
def oof(X,ad,seed=0):
    y=ad['AdoptionSpeed'].values.astype(float); g=ad['RescuerID'].values; p=np.zeros(len(y))
    for tr,te in GroupKFold(5,shuffle=True,random_state=seed).split(X,y,groups=g):
        m=lgb.LGBMRegressor(**PARAMS,random_state=seed).fit(X.iloc[tr],y[tr]); p[te]=m.predict(X.iloc[te])
    return p
def cv(X,ad,seeds=(0,1,2)):
    y=ad['AdoptionSpeed'].values.astype(float); out=[]
    for s in seeds:
        p=oof(X,ad,s); out.append((qwk(p,y),np.sqrt(np.mean((p-y)**2))))
    a=np.array(out); return a[:,0].mean(),a[:,0].std(),a[:,1].mean()
