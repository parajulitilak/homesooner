import numpy as np, pandas as pd, json, sys, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0,'src')
from features import build, api_feats, R
from ablation_core import PARAMS, qwk
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV
import lightgbm as lgb
ad=pd.read_csv(f'{R}/train/train.csv'); y=ad['AdoptionSpeed'].values.astype(float); g=ad['RescuerID'].values
im=pd.read_csv('data/image_stats.csv')
I=ad[['PetID']].merge(im,on='PetID',how='left').drop(columns='PetID'); I.index=ad.index
base=pd.concat([build(ad),I],axis=1)
EMBF=sys.argv[1] if len(sys.argv)>1 else 'data/clip_emb.npy'; FAST=len(sys.argv)>2
E=np.load(EMBF); E/=np.linalg.norm(E,axis=1,keepdims=True)
ids=pd.read_csv('data/clip_ids.csv').iloc[:,0].tolist(); pos={p:i for i,p in enumerate(ids)}
row=np.array([pos.get(p,-1) for p in ad.PetID]); has=row>=0
EMB=np.full((len(ad),512),np.nan,np.float32); EMB[has]=E[row[has]]
P=json.load(open('models/clip_prompts.json'))
ZS=pd.DataFrame({k:EMB@np.array(v,np.float32) for k,v in P['embeds'].items()},index=ad.index)

def ridge_feature(tr,te):
    """Nested: ridge photo-score for te from a model fit on tr; for tr via inner GroupKFold."""
    f_tr=np.full(len(tr),np.nan); f_te=np.full(len(te),np.nan)
    trh=tr[has[tr]]; teh=te[has[te]]
    alphas=[1,3,10,30,100,300]
    m=RidgeCV(alphas=alphas).fit(EMB[trh],y[trh]); f_te[has[te]]=m.predict(EMB[teh])
    inner=GroupKFold(4)
    loc=np.where(has[tr])[0]
    for a,b in inner.split(loc,groups=g[tr][loc]):
        mi=RidgeCV(alphas=alphas).fit(EMB[tr[loc[a]]],y[tr[loc[a]]]); f_tr[loc[b]]=mi.predict(EMB[tr[loc[b]]])
    return f_tr,f_te

def run(X,use_ridge,seeds=(0,1,2)):
    out=[]
    for s in seeds:
        p=np.zeros(len(y))
        for tr,te in GroupKFold(5,shuffle=True,random_state=s).split(X,y,groups=g):
            Xtr,Xte=X.iloc[tr].copy(),X.iloc[te].copy()
            if use_ridge: Xtr['clip_ridge'],Xte['clip_ridge']=ridge_feature(tr,te)
            m=lgb.LGBMRegressor(**PARAMS,random_state=s).fit(Xtr,y[tr]); p[te]=m.predict(Xte)
        out.append(qwk(p,y))
    return np.mean(out),np.std(out)
cfgs=[('F1 text + photo stats (current final)',base,False),
      ('F2 + CLIP zero-shot prompts (21)',pd.concat([base,ZS],axis=1),False),
      ('F3 + CLIP ridge photo-score (nested)',base,True),
      ('F4 + zero-shot + ridge score',pd.concat([base,ZS],axis=1),True),
      ('G  F1 + paid Google API (reference)',pd.concat([base,api_feats(ad)],axis=1),False)]
if FAST: cfgs=[c for c in cfgs if c[0].startswith('F3')]
for name,X,r in cfgs:
    q,sd=run(X,r); print(f'{name:40} QWK {q:.4f} ± {sd:.4f}',flush=True)

if FAST: sys.exit(0)
print('\nZero-shot prompt vs AdoptionSpeed (Spearman, within species; + means SLOWER adoption):')
from scipy.stats import spearmanr
for k in P['prompts']:
    r=[spearmanr(ZS[k][has&(ad.Type==t).values],y[has&(ad.Type==t).values]).statistic for t in (1,2)]
    print(f'  {k:14} dogs {r[0]:+.3f}  cats {r[1]:+.3f}   "{P["prompts"][k]}"')
