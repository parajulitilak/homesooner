"""Exactly-reproducible CLIP preprocessing (mirrored in web/clip.js):
centre-crop to a square, then integer box filter down to 224 (nearest-neighbour if smaller),
rescale to 0..1, normalise with CLIP mean/std. No library resampling."""
import numpy as np
from PIL import Image, ImageOps
MEAN=np.array([0.48145466,0.4578275,0.40821073]); STD=np.array([0.26862954,0.26130258,0.27577711]); T=224
def prep_rgb(a):
    H,W,_=a.shape; s=min(W,H); x0=(W-s)//2; y0=(H-s)//2
    sq=a[y0:y0+s,x0:x0+s].astype(np.float64)
    if s>=T:
        b=(np.arange(s)*T)//s; out=np.zeros((T,T,3)); cnt=np.zeros((T,T,1))
        np.add.at(out,(b[:,None],b[None,:]),sq); np.add.at(cnt,(b[:,None],b[None,:]),1); out/=cnt
    else:
        src=(np.arange(T)*s)//T; out=sq[src[:,None],src[None,:]]
    return ((out/255.0-MEAN)/STD).transpose(2,0,1).astype(np.float32)
def prep(path): return prep_rgb(np.asarray(ImageOps.exif_transpose(Image.open(path)).convert('RGB')))
