"""Browser-reproducible photo statistics, mirrored line-for-line in web/features.js.
decode (EXIF-oriented, as browsers do) -> integer-exact box downsample so the longest side is 128
-> float64 stats on RGB 0..255. No library resampling, so canvas and PIL agree."""
import os, numpy as np, pandas as pd
from PIL import Image, ImageOps
from multiprocessing import Pool
R='data/raw/petfinder-adoption-prediction'; S=128
NORM=400
def box_resize(a,S=S):
    H,W,_=a.shape; M=max(W,H)
    tw=max(1,(W*S*2+M)//(2*M)); th=max(1,(H*S*2+M)//(2*M))
    bx=(np.arange(W)*tw)//W; by=(np.arange(H)*th)//H
    out=np.zeros((th,tw,3)); cnt=np.zeros((th,tw,1))
    np.add.at(out,(by[:,None],bx[None,:]),a); np.add.at(cnt,(by[:,None],bx[None,:]),1)
    return out/cnt
def stats_from_rgb(a, W, H):
    a=a.astype(np.float64)
    if max(W,H)>NORM: a=box_resize(a,NORM)   # resolution-normalise first (phones ~4000px, training <=640px)
    a=box_resize(a,S); r,g,b=a[...,0],a[...,1],a[...,2]
    Y=0.299*r+0.587*g+0.114*b
    rg=np.abs(r-g); yb=np.abs(0.5*(r+g)-b)
    colorful=np.sqrt(rg.std()**2+yb.std()**2)+0.3*np.sqrt(rg.mean()**2+yb.mean()**2)
    lap=np.abs(4*Y[1:-1,1:-1]-Y[:-2,1:-1]-Y[2:,1:-1]-Y[1:-1,:-2]-Y[1:-1,2:]) if min(Y.shape)>2 else np.zeros(1)
    h,w=Y.shape; c=Y[h//4:max(h//4+1,3*h//4), w//4:max(w//4+1,3*w//4)]
    return dict(img_aspect=W/H,img_luma=Y.mean(),img_contrast=Y.std(),
                img_colorful=colorful,img_sharp=lap.mean(),img_dark=(Y<40).mean(),
                img_bright=(Y>215).mean(),img_center_gain=c.mean()-Y.mean())
def stats(path):
    im=ImageOps.exif_transpose(Image.open(path)).convert('RGB'); W,H=im.size
    return stats_from_rgb(np.asarray(im),W,H)
def work(pid):
    p=f'{R}/train_images/{pid}-1.jpg'
    if not os.path.exists(p): return pid,None
    try: return pid,stats(p)
    except Exception: return pid,None
if __name__=='__main__':
    ad=pd.read_csv(f'{R}/train/train.csv')
    with Pool(4) as pool: res=pool.map(work,ad['PetID'].tolist(),chunksize=64)
    rows=[dict(PetID=pid,**s) for pid,s in res if s]
    pd.DataFrame(rows).to_csv('data/image_stats.csv',index=False)
    print('done',len(rows),'of',len(ad))
