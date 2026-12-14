from pathlib import Path
from datetime import datetime
import re
import h5py
import numpy as np
import cv2
from scipy.interpolate import griddata

def timestamp(p):
    m=re.search(r'(?<!\d)(\d{14})(?!\d)',Path(p).name)
    if not m: raise ValueError(f'文件名缺少14位观测时间: {p}')
    return datetime.strptime(m[1],'%Y%m%d%H%M%S')

def scan(folder):
    return sorted((p for p in Path(folder).rglob('*') if p.suffix.lower() in {'.hdf','.hdf5','.h5'} and p.is_file()),key=timestamp)

def datasets(p):
    out={}
    with h5py.File(p,'r') as f:
        def inspect(group, prefix='', seen=None):
            seen=set() if seen is None else seen
            addr=h5py.h5o.get_info(group.id).addr
            if addr in seen: return
            seen.add(addr)
            for name in group:
                if not isinstance(group.get(name,getlink=True),h5py.HardLink): raise ValueError('不支持 HDF 外部或软链接')
                obj=group[name]; path=prefix+name
                if isinstance(obj,h5py.Group): inspect(obj,path+'/',seen)
                elif isinstance(obj,h5py.Dataset):
                    if obj.is_virtual or obj.external: raise ValueError('不支持外部存储数据集')
                    out[path]=obj.shape
        inspect(f)
    return out

def read(p,key,lut=None,roi=None):
    with h5py.File(p,'r') as f:
        d=f[key]; a=np.asarray(d[roi if roi else np.s_[:,:]],dtype=np.float32)
        valid=np.isfinite(a)
        for k in ('_FillValue','FillValue','missing_value'):
            if k in d.attrs:
                for v in np.asarray(d.attrs[k]).ravel(): valid &= a!=v
        if 'valid_range' in d.attrs:
            lo,hi=np.asarray(d.attrs['valid_range']).ravel(); valid &= (a>=lo)&(a<=hi)
        if lut:
            if f[lut].size>1000000: raise ValueError('定标表过大')
            table=np.asarray(f[lut][:],dtype=np.float32).squeeze()
            if table.ndim!=1: raise ValueError('定标表必须为一维')
            valid &= (a>=0)&(a<len(table))&(a==np.floor(a))
            b=np.full(a.shape,np.nan,np.float32); b[valid]=table[a[valid].astype(int)]
            for k in ('_FillValue','FillValue','missing_value'):
                if k in f[lut].attrs:
                    for v in np.asarray(f[lut].attrs[k]).ravel(): b[b==v]=np.nan
            return b
        a[~valid]=np.nan; return a

def normalize(a,b):
    vals=np.concatenate([a[np.isfinite(a)],b[np.isfinite(b)]])
    if not len(vals): raise ValueError('没有有效像元')
    lo,hi=np.percentile(vals,[1,99]); hi=max(hi,lo+1e-6)
    return [np.nan_to_num(np.clip((x-lo)/(hi-lo)*255,0,255)).astype('uint8') for x in (a,b)]

def flow(a,b,method='Farneback',alpha=1.,iterations=100):
    x,y=normalize(a,b)
    if method=='Persistence': return np.zeros((*a.shape,2),np.float32)
    if method=='Farneback': return cv2.calcOpticalFlowFarneback(x,y,None,.5,4,21,5,7,1.5,0)
    if method=='DIS': return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(x,y,None)
    if method=='LK':
        p=cv2.goodFeaturesToTrack(x,1000,.01,7)
        if p is None: raise ValueError('无可跟踪特征')
        q,s,_=cv2.calcOpticalFlowPyrLK(x,y,p,None); ok=s.ravel()==1
        p=p.reshape(-1,2)[ok]; q=q.reshape(-1,2)[ok]
        if len(p)<3: raise ValueError('有效特征不足')
        yy,xx=np.indices(a.shape); return griddata(p,q-p,(xx,yy),method='nearest').astype('float32')
    x=x.astype('float32')/255; y=y.astype('float32')/255
    ix=cv2.Sobel((x+y)/2,-1,1,0,ksize=3)/8; iy=cv2.Sobel((x+y)/2,-1,0,1,ksize=3)/8; it=y-x
    u=np.zeros_like(x); v=u.copy(); kernel=np.array([[1,2,1],[2,0,2],[1,2,1]],np.float32)/12
    for _ in range(iterations):
        m=cv2.filter2D(u,-1,kernel); n=cv2.filter2D(v,-1,kernel); z=(ix*m+iy*n+it)/(alpha**2+ix**2+iy**2); u=m-ix*z; v=n-iy*z
    return np.stack([u,v],-1)

def predict(a,f,steps):
    yy,xx=np.indices(a.shape,dtype=np.float32); x=xx.copy(); y=yy.copy(); result=[]
    for _ in range(steps):
        u=cv2.remap(f[...,0],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); v=cv2.remap(f[...,1],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        x-=u; y-=v
        result.append(cv2.remap(a,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=float('nan')))
    return result

def metrics(a,b):
    ok=np.isfinite(a)&np.isfinite(b); d=a[ok]-b[ok]
    return dict(MAE=float(np.mean(abs(d))) if len(d) else np.nan,RMSE=float(np.sqrt(np.mean(d*d))) if len(d) else np.nan,coverage=float(ok.mean()))
