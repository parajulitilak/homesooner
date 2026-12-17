"""Embed every cover photo with CLIP ViT-B/32 (4-bit q4 ONNX by default, the same file the browser runs)."""
import numpy as np, pandas as pd, onnxruntime as ort, time, os
from PIL import Image, ImageOps
M='models/clip'; R='data/raw/petfinder-adoption-prediction'
import sys; sys.path.insert(0,'src'); from clip_prep import prep
so=ort.SessionOptions(); so.intra_op_num_threads=4
MODEL=sys.argv[1] if len(sys.argv)>1 else f'{M}/vision_model_q4.onnx'; TAG=sys.argv[2] if len(sys.argv)>2 else '_q4'
sess=ort.InferenceSession(MODEL,so)
ad=pd.read_csv(f'{R}/train/train.csv')
ids=[p for p in ad.PetID if os.path.exists(f'{R}/train_images/{p}-1.jpg')]
E=np.zeros((len(ids),512),np.float32); t0=time.time(); B=32
for i in range(0,len(ids),B):
    batch=np.stack([prep(f'{R}/train_images/{p}-1.jpg') for p in ids[i:i+B]])
    E[i:i+B]=sess.run(None,{'pixel_values':batch})[0]
    if i%(B*50)==0: print(f'{i}/{len(ids)}  {time.time()-t0:.0f}s',flush=True)
np.save(f'data/clip_emb{TAG}.npy',E); pd.Series(ids).to_csv('data/clip_ids.csv',index=False)
print('done',E.shape,f'{time.time()-t0:.0f}s')
