import numpy as np, pandas as pd, warnings, sys
warnings.filterwarnings('ignore'); sys.path.insert(0,'src')
from features import build, api_feats, R
from ablation_core import cv
ad=pd.read_csv(f'{R}/train/train.csv')
im=pd.read_csv('data/image_stats.csv')
Xt=build(ad)
I=ad[['PetID']].merge(im,on='PetID',how='left').drop(columns='PetID'); I.index=ad.index
for name,X in [('B. browser text (baseline for this test)',Xt),
               ('D. B + browser photo stats',pd.concat([Xt,I],axis=1)),
               ('E. D + Google API features',pd.concat([Xt,I,api_feats(ad)],axis=1))]:
    q,sd,r=cv(X,ad)
    print(f"{name:42} QWK {q:.4f} ± {sd:.4f}   RMSE {r:.4f}   ({X.shape[1]} feats)",flush=True)
