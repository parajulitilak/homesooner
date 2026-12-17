"""Earlier stacked model: CLIP ridge photo-score -> LightGBM.

Superseded: the shipped web/model files are exported by notebooks/homesooner-pipeline.ipynb, which adds mirror
test-time augmentation of the CLIP embedding, the optional rescuer-size feature and deterministic LightGBM
settings, and prints the SHA-256 of adoption.onnx. This script reproduces the earlier model only."""
import numpy as np, pandas as pd, json, sys, warnings, os
warnings.filterwarnings('ignore'); sys.path.insert(0,'src')
from features import build, R
from ablation_core import PARAMS, thresholds, qwk
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV
import lightgbm as lgb, onnxmltools, onnxruntime as ort
from onnxmltools.convert.common.data_types import FloatTensorType
EMBF=sys.argv[1]; ALPHAS=[1,3,10,30,100,300]
ad=pd.read_csv(f'{R}/train/train.csv'); y=ad['AdoptionSpeed'].values.astype(float); g=ad['RescuerID'].values
im=pd.read_csv('data/image_stats.csv')
I=ad[['PetID']].merge(im,on='PetID',how='left').drop(columns='PetID'); I.index=ad.index
base=pd.concat([build(ad),I],axis=1)
E=np.load(EMBF); E=E/np.linalg.norm(E,axis=1,keepdims=True)
ids=pd.read_csv('data/clip_ids.csv').iloc[:,0].tolist(); pos={p:i for i,p in enumerate(ids)}
row=np.array([pos.get(p,-1) for p in ad.PetID]); has=row>=0
EMB=np.full((len(ad),512),np.nan); EMB[has]=E[row[has]]

def ridge_oof(idx,k,seed):
    """OOF ridge predictions for rows idx (grouped); NaN where no photo."""
    f=np.full(len(idx),np.nan); loc=np.where(has[idx])[0]
    for a,b in GroupKFold(k,shuffle=True,random_state=seed).split(loc,groups=g[idx][loc]):
        m=RidgeCV(alphas=ALPHAS).fit(EMB[idx[loc[a]]],y[idx[loc[a]]]); f[loc[b]]=m.predict(EMB[idx[loc[b]]])
    return f
def ridge_fit(idx):
    h=idx[has[idx]]; return RidgeCV(alphas=ALPHAS).fit(EMB[h],y[h])

# 1. Fully nested OOF predictions of the whole stack -> honest calibration/percentiles
P=[]
for s in (0,1,2):
    p=np.zeros(len(y))
    for tr,te in GroupKFold(5,shuffle=True,random_state=s).split(base,y,groups=g):
        Xtr,Xte=base.iloc[tr].copy(),base.iloc[te].copy()
        Xtr['clip_ridge']=ridge_oof(tr,4,s)
        rm=ridge_fit(tr); f=np.full(len(te),np.nan); f[has[te]]=rm.predict(EMB[te[has[te]]]); Xte['clip_ridge']=f
        p[te]=lgb.LGBMRegressor(**PARAMS,random_state=s).fit(Xtr,y[tr]).predict(Xte)
    P.append(p); print(f'seed {s}: nested OOF QWK {qwk(p,y):.4f}',flush=True)
P=np.mean(P,axis=0); print(f'3-seed averaged OOF QWK {qwk(P,y):.4f}')

# 2. Final models on all data
allidx=np.arange(len(y))
X=base.copy(); X['clip_ridge']=ridge_oof(allidx,5,0)
rm=ridge_fit(allidx); print(f'ridge alpha chosen: {rm.alpha_}')
m=lgb.LGBMRegressor(**PARAMS,random_state=0).fit(X,y); feats=list(X.columns)
onx=onnxmltools.convert_lightgbm(m,initial_types=[('input',FloatTensorType([None,len(feats)]))],target_opset=15)
os.makedirs('web/model',exist_ok=True); open('web/model/adoption.onnx','wb').write(onx.SerializeToString())
sess=ort.InferenceSession('web/model/adoption.onnx'); Xf=X.values.astype(np.float32)
po=sess.run(None,{'input':Xf})[0].ravel(); pl=m.predict(X); th=thresholds(P,y)
print(f'ONNX vs LightGBM: max abs diff {np.abs(po-pl).max():.2e}; class flips {(np.digitize(po,th)!=np.digitize(pl,th)).sum()}')

# 3. Calibration bands from nested OOF
NB=10; edges=np.quantile(P,np.linspace(0,1,NB+1))[1:-1]; b=np.digitize(P,edges)
probs=[(np.bincount(y[b==k].astype(int),minlength=5)/max(1,(b==k).sum())).tolist() for k in range(NB)]
json.dump(dict(features=feats,thresholds=th.tolist(),oof_quantiles=np.quantile(P,np.linspace(0,1,101)).tolist(),
               cv_qwk=float(qwk(P,y)),calibration=dict(edges=edges.tolist(),probs=probs),
               clip_model=os.path.basename(EMBF)),open('web/model/adoption_meta.json','w'),indent=1)
json.dump(dict(coef=rm.coef_.tolist(),intercept=float(rm.intercept_),alpha=float(rm.alpha_)),open('web/model/photo_ridge.json','w'))
print('P(not adopted in 100d) by band:',' '.join(f'{p[4]:.2f}' for p in probs))
rng=np.random.RandomState(1); idx=rng.choice(len(X),200,replace=False).tolist()+list(np.where(~has)[0][:20])
json.dump([dict(x=[None if np.isnan(v) else float(v) for v in Xf[i]],expect=float(po[i])) for i in idx],open('data/onnx_fixtures.json','w'))
print('model size MB:',round(os.path.getsize('web/model/adoption.onnx')/1e6,2))
