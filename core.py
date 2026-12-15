from pathlib import Path
from datetime import datetime
import re
import cv2
import h5py
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.interpolate import griddata

def timestamp(p):
    m=re.search(r'(?<!\d)(\d{14})(?!\d)',Path(p).name)
    if not m: raise ValueError('文件名缺少14位观测时间: '+Path(p).name)
    return datetime.strptime(m[1],'%Y%m%d%H%M%S')

def scan(folder):
    return sorted((p for p in Path(folder).rglob('*') if p.is_file() and p.suffix.lower() in ('.hdf','.h5','.hdf5')),key=timestamp)

def datasets(p):
    out={}
    with h5py.File(p,'r') as f:
        f.visititems(lambda n,o: out.update({n:o.shape}) if isinstance(o,h5py.Dataset) else None)
    return out

def read(p,key,lut,roi):
    with h5py.File(p,'r') as f:
        d=f[key]; a=d[roi].astype(np.float32); valid=np.isfinite(a)
        for name in ('_FillValue','FillValue','missing_value'):
            if name in d.attrs:
                for v in np.asarray(d.attrs[name]).ravel(): valid &= a!=v
        if 'valid_range' in d.attrs:
            r=np.asarray(d.attrs['valid_range']).ravel(); valid &= (a>=r[0])&(a<=r[-1])
        if lut:
            table=f[lut][:].astype(np.float32); valid &= (a>=0)&(a<len(table))&(a==np.floor(a)); b=np.full(a.shape,np.nan,np.float32); b[valid]=table[a[valid].astype(int)]; a=b
            for name in ('_FillValue','FillValue','missing_value'):
                if name in f[lut].attrs:
                    for v in np.asarray(f[lut].attrs[name]).ravel(): valid &= a!=v
        a[~valid]=np.nan; a[~np.isfinite(a)]=np.nan
        return a

def images(a,b):
    lo,hi=np.nanpercentile(np.stack([a,b]),[1,99]); scale=max(hi-lo,1e-6)
    def convert(x):
        valid=np.isfinite(x)
        if not valid.any(): raise ValueError('无有效像元')
        if not valid.all(): x=x[tuple(distance_transform_edt(~valid,return_distances=False,return_indices=True))]
        return np.clip((x-lo)/scale*255,0,255).astype('uint8')
    return convert(a),convert(b)

def grid(shape):
    y,x=np.indices(shape,dtype=np.float32); return x,y

def remap(a,x,y):
    return cv2.remap(a,x.astype(np.float32),y.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=float('nan'))

def hs(a,b,alpha,it):
    a=a.astype(np.float32)/255; b=b.astype(np.float32)/255
    # coarse-to-fine incremental HS
    sizes=[(a.shape[1],a.shape[0])]
    while min(sizes[-1])>=64 and len(sizes)<4: sizes.append(tuple((v+1)//2 for v in sizes[-1]))
    f=None
    for w,h in reversed(sizes):
        A=cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA); B=cv2.resize(b,(w,h),interpolation=cv2.INTER_AREA)
        if f is None: f=np.zeros((h,w,2),np.float32)
        else:
            oh,ow=f.shape[:2]; f=cv2.resize(f,(w,h)); f*=np.array([w/ow,h/oh],np.float32)
        x,y=grid((h,w))
        for _ in range(3):
            W=cv2.remap(B,x+f[...,0],y+f[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            ix=cv2.Sobel((A+W)/2,-1,1,0,ksize=3,scale=1/8); iy=cv2.Sobel((A+W)/2,-1,0,1,ksize=3,scale=1/8); t=W-A
            u=np.zeros_like(A); v=u.copy(); den=alpha**2+ix*ix+iy*iy
            for j in range(it):
                U=cv2.blur(u,(3,3)); V=cv2.blur(v,(3,3)); d=(ix*U+iy*V+t)/den; u=U-ix*d; v=V-iy*d
            f+=np.stack([u,v],-1)
    return f

def estimate(a,b,m,alpha,it):
    if m=='Persistence': return np.zeros((*a.shape,2),np.float32)
    if m=='HS': return hs(a,b,alpha,it)
    if m=='LK':
        p=cv2.goodFeaturesToTrack(a,600,.005,5)
        if p is None: raise ValueError('无足够特征点')
        q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(21,21),maxLevel=3)
        r,t,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,winSize=(21,21),maxLevel=3)
        ok=(s.ravel()>0)&(t.ravel()>0)&(np.linalg.norm(r-p,axis=2).ravel()<1.5)
        if ok.sum()<3: raise ValueError('可靠特征点不足')
        x,y=grid(a.shape); return griddata(p[ok,0],(q-p)[ok,0],(x,y),method='nearest').astype(np.float32)
    if m=='DIS': return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a,b,None)
    return cv2.calcOpticalFlowFarneback(a,b,None,.5,5,21,5,7,1.5,0)

def flow(a,b,m,alpha=.2,iterations=100):
    A,B=images(a,b)
    if m!='双向融合': return estimate(A,B,m,alpha,iterations)
    # current-grid forward velocity from backward estimation; compare opposite direction
    back=estimate(B,A,'DIS',alpha,iterations); forward=estimate(A,B,'Farneback',alpha,iterations)
    x,y=grid(a.shape); warped=np.stack([remap(forward[...,j],x+back[...,0],y+back[...,1]) for j in range(2)],-1)
    err=np.linalg.norm(warped+back,axis=-1); weight=np.where(np.isfinite(err),np.exp(-err**2/4)*.5,0).astype(np.float32)
    current=-back*(1-weight[...,None])+np.nan_to_num(warped)*weight[...,None]
    # map current-grid estimate back to previous grid for common extrapolator
    f=np.stack([remap(current[...,j],x+forward[...,0],y+forward[...,1]) for j in range(2)],-1)
    return np.where(np.isfinite(f),f,forward).astype(np.float32)

def predict(b,f,steps):
    x,y=grid(b.shape)
    # approximate inverse mapping to put forward field on current grid
    X=x.copy(); Y=y.copy()
    for _ in range(4):
        X,Y=(x-cv2.remap(f[...,0],X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE), y-cv2.remap(f[...,1],X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
    u=cv2.remap(f[...,0],X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); v=cv2.remap(f[...,1],X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    X=x.copy(); Y=y.copy(); out=[]
    for _ in range(steps):
        U=cv2.remap(u,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); V=cv2.remap(v,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        mx=X-.5*U; my=Y-.5*V
        X-=cv2.remap(u,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); Y-=cv2.remap(v,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        out.append(remap(b,X,Y))
    return out

def metrics(p,t):
    ok=np.isfinite(p)&np.isfinite(t); a=p[ok].astype(float); b=t[ok].astype(float); e=a-b
    if not len(e): return dict(MAE=np.nan,RMSE=np.nan,Bias=np.nan,coverage=0.,Correlation=np.nan)
    return dict(MAE=np.mean(abs(e)),RMSE=np.sqrt(np.mean(e*e)),Bias=np.mean(e),coverage=ok.mean(),Correlation=np.corrcoef(a,b)[0,1] if len(a)>1 and a.std()>0 and b.std()>0 else np.nan)
