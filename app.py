import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import timedelta
import io
from core import scan, timestamp, datasets, read, flow, predict, metrics

st.set_page_config(page_title='CloudFlow V3',layout='wide')
st.title('CloudFlow V3 · 风云四号光流实验室')
st.caption('科研教学 · HDF5 · 像素坐标 · 非业务预报')
with st.expander('算法原理与经典文献'):
 st.latex(r'I_xu+I_yv+I_t=0')
 st.latex(r'E=\iint[(I_xu+I_yv+I_t)^2+\alpha^2(|\nabla u|^2+|\nabla v|^2)]dxdy')
 st.markdown('HS：全局平滑迭代（Horn & Schunck, 1981）；LK：局部特征追踪与最近邻插值（Lucas & Kanade, 1981）；Farneback：多项式展开（2003）；DIS：逆搜索（Kroeger et al., 2016）；Persistence：零运动基线。这里是教学实现，并非原论文完整复现。')
 st.markdown('固定运动场反向轨迹外推：从目标像元反向追踪到当前图像，再插值。不能预测云团生成和消散。')
mode=st.radio('数据来源',['模拟数据','上传 HDF5 文件'],horizontal=True)
uploads=st.file_uploader('上传连续文件（最多12个，总计200 MB）',type=['hdf','hdf5','h5'],accept_multiple_files=True) if mode!='模拟数据' else []

def run(files):
 if len(files)<2: st.info('至少需要两帧'); return
 times=[timestamp(p) for p in files]
 if len(set(times))!=len(times): raise ValueError('观测时间重复')
 shapes=datasets(files[0]); keys=[k for k,s in shapes.items() if len(s)==2]; luts=[k for k,s in shapes.items() if len(s)==1]
 if not keys: raise ValueError('没有二维数据集')
 with st.expander('HDF 数据结构'): st.write({k:str(v) for k,v in shapes.items()})
 key=st.selectbox('观测数据集',keys,index=next((i for i,k in enumerate(keys) if k.endswith('NOMChannel12')),0))
 lut=st.selectbox('定标表（请核对通道和单位）',[None]+luts,index=next((i+1 for i,k in enumerate(luts) if k.endswith('CAL'+key.split('/')[-1].removeprefix('NOM'))),0))
 h,w=shapes[key]; c=st.columns(4)
 x=c[0].number_input('起始列',0,w-1,0); y=c[1].number_input('起始行',0,h-1,0)
 width=c[2].number_input('宽度',1,min(512,w-x),min(256,w-x)); height=c[3].number_input('高度',1,min(512,h-y),min(192,h-y)); roi=np.s_[y:y+height,x:x+width]
 i=st.selectbox('当前帧',range(1,len(files)),format_func=lambda j:files[j].name)
 methods=st.multiselect('算法（可多选）',['Farneback','DIS','HS','LK','Persistence'],default=['Farneback'])
 steps=st.slider('预测步数',1,12,3); alpha=st.slider('HS 平滑系数',.01,2.,.2); iterations=st.slider('HS 迭代次数',10,300,100)
 if not st.button('运行预测',type='primary'): return
 if not methods or min(width,height)<32: raise ValueError('请选择算法，区域至少32×32')
 dt=(times[i]-times[i-1]).total_seconds()/60
 for p in files:
  if datasets(p).get(key)!=(h,w): raise ValueError('数据集网格尺寸不一致')
 a,b=[read(p,key,lut,roi) for p in files[i-1:i+1]]
 if not np.isfinite(a).any() or not np.isfinite(b).any(): raise ValueError('无有效数据')
 lo,hi=np.nanpercentile(np.stack([a,b]),[1,99]); hi=max(hi,lo+1e-6)
 truths={k:read(files[times.index(times[i]+timedelta(minutes=k*dt))],key,lut,roi) for k in range(1,steps+1) if times[i]+timedelta(minutes=k*dt) in times}
 results={}; rows=[]; exports={}
 for m in methods:
  try:
   f=flow(a,b,m,alpha,iterations); results[m]=(f,predict(b,f,steps))
  except Exception as e: st.warning(f'{m}: {e}')
 if not results: return
 for k,t in truths.items():
  common=np.isfinite(t)&np.isfinite(b)
  for f,ps in results.values(): common &= np.isfinite(ps[k-1])
  base=metrics(np.where(common,b,np.nan),t)['RMSE']
  for m,(f,ps) in results.items(): rows.append(dict(algorithm=m,minutes=k*dt,**metrics(np.where(common,ps[k-1],np.nan),t),baseline_RMSE=base))
 for m,(f,ps) in results.items():
  with st.expander(m+' 预测结果',expanded=True):
   fig,ax=plt.subplots(1,3,figsize=(12,4))
   for z,img,title in zip(ax,[a,b,b],['Previous','Current','Flow (px/step)']): z.imshow(img,cmap='gray_r',vmin=lo,vmax=hi);z.set_title(title)
   yy,xx=np.indices(b.shape); s=max(4,min(b.shape)//20); ax[2].quiver(xx[::s,::s],yy[::s,::s],f[::s,::s,0],f[::s,::s,1],color='cyan',angles='xy',scale_units='xy',scale=.35);st.pyplot(fig);plt.close(fig)
   fig,ax=plt.subplots(1,3,figsize=(12,4)); lim=max(float(np.max(np.abs(f))),.01)
   for z,img,title in zip(ax,[f[...,0],f[...,1],np.linalg.norm(f,axis=-1)],['u','v','Speed']):
    im=z.imshow(img,cmap='viridis' if title=='Speed' else 'coolwarm',vmin=0 if title=='Speed' else -lim,vmax=lim if title!='Speed' else max(float(img.max()),.01));z.set_title(title);fig.colorbar(im,ax=z,label='px/step',shrink=.7)
   st.pyplot(fig);plt.close(fig)
   st.caption('箭头放大约2.86倍；位移单位为像素/步。')
   for k,p in enumerate(ps,1):
    t=truths.get(k); fig,ax=plt.subplots(1,3 if t is not None else 1,figsize=(11,3)); z=np.atleast_1d(ax);z[0].imshow(p,cmap='gray_r',vmin=lo,vmax=hi);z[0].set_title(f'+{k*dt:g} min')
    if t is not None:
     z[1].imshow(t,cmap='gray_r',vmin=lo,vmax=hi);z[1].set_title('Truth');e=p-t; l=max(float(np.nanmax(np.abs(e))) if np.isfinite(e).any() else 0,.01);im=z[2].imshow(e,cmap='coolwarm',vmin=-l,vmax=l);z[2].set_title('Error');fig.colorbar(im,ax=z[2])
    st.pyplot(fig);plt.close(fig)
   frames=[Image.fromarray(np.nan_to_num(np.clip((hi-p)/(hi-lo)*255,0,255)).astype('uint8')) for p in [b]+ps];buf=io.BytesIO();frames[0].save(buf,format='GIF',save_all=True,append_images=frames[1:],duration=650,loop=0);st.image(buf.getvalue(),caption=m+' 预测动画');st.download_button('下载 GIF',buf.getvalue(),m+'.gif',key=m+'gif')
   exports[m+'_flow']=f;exports[m+'_predictions']=np.stack(ps)
 if rows:
  df=pd.DataFrame(rows);st.dataframe(df);st.line_chart(df.pivot(index='minutes',columns='algorithm',values='RMSE').assign(Persistence_baseline=df.groupby('minutes').baseline_RMSE.first()));st.caption('所有算法与基线使用相同有效像元交集。');st.download_button('下载评价 CSV',df.to_csv(index=False),'metrics.csv')
 else: st.info('没有匹配的未来观测帧，无法计算误差。')
 buf=io.BytesIO();np.savez_compressed(buf,minutes=np.arange(1,steps+1)*dt,**exports);st.download_button('下载预测及光流 NPZ',buf.getvalue(),'forecast.npz')

try:
 if mode=='模拟数据': run(scan(Path(__file__).parent/'demo_data'))
 elif uploads:
  if len(uploads)>12 or sum(u.size for u in uploads)>200*1024**2: raise ValueError('超过上传限制')
  with TemporaryDirectory() as folder:
   for j,u in enumerate(uploads):
    sub=Path(folder)/str(j);sub.mkdir();(sub/Path(u.name).name).write_bytes(u.getbuffer())
   run(scan(folder))
except Exception as e: st.error(str(e))
st.info('仅使用同一卫星、通道、投影、区域的连续 HDF5 文件。模拟数据不是卫星实测。请勿上传敏感数据。')
