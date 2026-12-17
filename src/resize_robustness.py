import numpy as np, pandas as pd, json, sys, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0,'src')
from PIL import Image, ImageOps
from image_stats import stats_from_rgb
from features import build, R
import onnxruntime as ort
meta=json.load(open('models/adoption_meta.json')); F=meta['features']
sess=ort.InferenceSession('models/adoption.onnx')
ad=pd.read_csv(f'{R}/train/train.csv'); im=pd.read_csv('data/image_stats.csv')
im['long']=[max(Image.open(f'{R}/train_images/{p}-1.jpg').size) for p in im.PetID]
big=im[im['long']==640].sample(600,random_state=0)
sub=ad.set_index('PetID').loc[big.PetID].reset_index()
Xt=build(sub)
def predict(stats_rows):
    X=pd.concat([Xt.reset_index(drop=True),pd.DataFrame(stats_rows)],axis=1)[F].values.astype(np.float32)
    return sess.run(None,{'input':X})[0].ravel()
def to400(img,method):
    W,H=img.size; s=400/max(W,H); return img.resize((round(W*s),round(H*s)),method)
imgs=[ImageOps.exif_transpose(Image.open(f'{R}/train_images/{p}-1.jpg')).convert('RGB') for p in big.PetID]
def st(ims): return [stats_from_rgb(np.asarray(x),*x.size) for x in ims]
p_orig=predict(st(imgs))
res={}
for name,m in [('bilinear',Image.BILINEAR),('bicubic',Image.BICUBIC),('lanczos',Image.LANCZOS),('box',Image.BOX)]:
    res[name]=predict(st([to400(x,m) for x in imgs]))
print(f"600 training photos at 640px, resized to 400px. Model output range across all listings: sd={p_orig.std():.3f}\n")
print("effect of normalising 640->400 (vs original):")
for k,v in res.items(): print(f"  {k:9} mean shift {np.mean(v-p_orig):+.4f}   mean |diff| {np.mean(np.abs(v-p_orig)):.4f}")
print("\nsensitivity to the RESAMPLER (browser vs server), pairwise mean |diff| at 400px:")
ks=list(res)
for i in range(len(ks)):
    for j in range(i+1,len(ks)): print(f"  {ks[i]:9} vs {ks[j]:9} {np.mean(np.abs(res[ks[i]]-res[ks[j]])):.4f}")
