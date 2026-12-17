import pandas as pd, sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src')
from features import build, R
from ablation_core import cv
ad=pd.read_csv(f'{R}/train/train.csv'); im=pd.read_csv('data/image_stats.csv')
I=ad[['PetID']].merge(im,on='PetID',how='left').drop(columns='PetID'); I.index=ad.index
q,sd,r=cv(pd.concat([build(ad),I],axis=1),ad); print(f"FINAL (resolution-independent) 3-seed GroupKFold QWK {q:.4f} ± {sd:.4f}  RMSE {r:.4f}")
