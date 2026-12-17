import numpy as np, pandas as pd, json, warnings, sys
warnings.filterwarnings('ignore'); sys.path.insert(0,'src')
from features import build, R
from ablation_core import PARAMS, oof, thresholds, qwk
import lightgbm as lgb, onnxmltools, onnxruntime as ort
from onnxmltools.convert.common.data_types import FloatTensorType
ad=pd.read_csv(f'{R}/train/train.csv'); y=ad['AdoptionSpeed'].values.astype(float)
im=pd.read_csv('data/image_stats.csv')
I=ad[['PetID']].merge(im,on='PetID',how='left').drop(columns='PetID'); I.index=ad.index
X=pd.concat([build(ad),I],axis=1); feats=list(X.columns)

# honest OOF predictions -> thresholds + percentile table for the UI
p_oof=oof(X,ad,seed=0)
print(f"OOF QWK (GroupKFold) = {qwk(p_oof,y):.4f}")
th=thresholds(p_oof,y)
m=lgb.LGBMRegressor(**PARAMS,random_state=0).fit(X,y)
onx=onnxmltools.convert_lightgbm(m,initial_types=[('input',FloatTensorType([None,len(feats)]))],target_opset=15)
open('models/adoption.onnx','wb').write(onx.SerializeToString())
sess=ort.InferenceSession('models/adoption.onnx')
Xf=X.values.astype(np.float32)
po=sess.run(None,{'input':Xf})[0].ravel(); pl=m.predict(X)
d=np.abs(po-pl); nan_rows=I.isna().any(axis=1).values
print(f"ONNX vs LightGBM over {len(X)} rows: max abs diff {d.max():.2e}, mean {d.mean():.2e}")
print(f"  on the {nan_rows.sum()} zero-photo (missing) rows: max abs diff {d[nan_rows].max():.2e}")
cls_l=np.digitize(pl,th); cls_o=np.digitize(po,th)
print(f"  predicted class disagreements: {(cls_l!=cls_o).sum()} of {len(X)}")
import os; print(f"model size: {os.path.getsize('models/adoption.onnx')/1e6:.2f} MB")
json.dump(dict(features=feats,thresholds=th.tolist(),
               oof_quantiles=np.quantile(p_oof,np.linspace(0,1,101)).tolist(),
               cv_qwk=float(qwk(p_oof,y))),open('models/adoption_meta.json','w'),indent=1)
# fixtures for the browser test: raw inputs + expected predictions
rng=np.random.RandomState(1); idx=rng.choice(len(X),200,replace=False).tolist()+list(np.where(nan_rows)[0][:20])
json.dump([dict(x=[None if np.isnan(v) else float(v) for v in Xf[i]],expect=float(po[i])) for i in idx],open('data/onnx_fixtures.json','w'))
