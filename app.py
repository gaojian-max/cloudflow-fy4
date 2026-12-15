import io
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import timedelta
from time import perf_counter
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from PIL import Image
from core import scan, timestamp, datasets, read, flow, predict, metrics

cv2.setNumThreads(1)
st.set_page_config(page_title='CloudFlow V4.1', layout='wide')
st.title('CloudFlow V4.1 · 风云四号光流实验室')
st.caption('科研教学 · HDF5 · 像素坐标 · 非业务预报')
st.caption('大文件不等于大计算区域：仍按选定区域读取，计算预算保持800万像元×步×算法。')
with st.expander('算法原理与经典文献'):
    st.latex(r'I_xu+I_yv+I_t=0')
    st.latex(r'E=\iint[(I_xu+I_yv+I_t)^2+\alpha^2(|\nabla u|^2+|\nabla v|^2)]dxdy')
    st.write('HS: Horn & Schunck (1981)；LK: Lucas & Kanade (1981)；Farneback (2003)；DIS: Kroeger et al. (2016)。教学实现，非完整论文复现。固定运动场外推不能可靠预测云团生成或消散。')

def show(fig):
    try:
        st.pyplot(fig, dpi=95)
    finally:
        fig.clear()

def run(files, source):
    if len(files)<2:
        st.info('至少需要两帧'); return
    times=[timestamp(p) for p in files]
    if len(set(times))!=len(times): raise ValueError('观测时间重复')
    shapes=datasets(files[0]); keys=[k for k,s in shapes.items() if len(s)==2]; luts=[k for k,s in shapes.items() if len(s)==1]
    if not keys: raise ValueError('没有二维数据集')
    with st.expander('HDF 数据结构'): st.write({k:str(v) for k,v in shapes.items()})
    key=st.selectbox('观测数据集',keys,index=next((i for i,k in enumerate(keys) if k.endswith('NOMChannel12')),0))
    lut=st.selectbox('定标表（核对通道和单位）',[None]+luts,index=next((i+1 for i,k in enumerate(luts) if k.endswith('CAL'+key.split('/')[-1].removeprefix('NOM'))),0),key='lut_'+key)
    h,w=shapes[key]
    if min(h,w)<32: raise ValueError('区域至少32×32')
    c=st.columns(4); x=c[0].number_input('起始列',0,w-32,0); y=c[1].number_input('起始行',0,h-32,0)
    width=c[2].number_input('宽度',32,min(1024,w-x),min(256,w-x)); height=c[3].number_input('高度',32,min(1024,h-y),min(192,h-y))
    roi=np.s_[y:y+height,x:x+width]
    i=st.selectbox('当前帧',range(1,len(files)),format_func=lambda j:files[j].name)
    methods=st.multiselect('算法（可多选）',['Farneback','DIS','HS','LK','Persistence','双向融合'],default=['Farneback'])
    steps=st.slider('预测步数',1,12,3); alpha=st.slider('HS 平滑系数',.01,2.,.2); iterations=st.slider('HS 迭代次数',10,300,100)
    sig=(source,key,lut,x,y,width,height,i,tuple(methods),steps,alpha,iterations)
    if st.session_state.get('signature')!=sig:
        st.session_state.pop('result',None); st.session_state.pop('signature',None)
    if st.button('运行预测',type='primary'):
        st.session_state.pop('result',None)
        if not methods: raise ValueError('请选择算法')
        if width*height*steps*len(methods)>8_000_000: raise ValueError('计算规模过大，请减少区域、步数或算法数量')
        start=perf_counter(); dt=(times[i]-times[i-1]).total_seconds()/60
        for p in files:
            ds=datasets(p)
            if ds.get(key)!=(h,w) or (lut and lut not in ds): raise ValueError('数据网格或定标表不一致')
        a,b=[read(p,key,lut,roi) for p in files[i-1:i+1]]
        if min(np.isfinite(a).mean(),np.isfinite(b).mean())<.5: raise ValueError('有效像元不足50%，请选择其他区域')
        lo,hi=np.nanpercentile(np.stack([a,b]),[1,99]); hi=max(hi,lo+1e-6)
        truths={k:read(files[times.index(times[i]+timedelta(minutes=k*dt))],key,lut,roi) for k in range(1,steps+1) if times[i]+timedelta(minutes=k*dt) in times}
        results={}; rows=[]; warnings=[]; progress=st.progress(0)
        try:
            for j,m in enumerate(methods):
                try:
                    f=flow(a,b,m,alpha,iterations)
                    if not np.isfinite(f).all(): raise ValueError('运动场存在非有限值')
                    results[m]=(f,predict(b,f,steps))
                except Exception as e: warnings.append(f'{m}: {e}')
                progress.progress((j+1)/len(methods))
        finally: progress.empty()
        if not results: raise ValueError('所有算法均失败：'+'; '.join(warnings))
        for k,t in truths.items():
            common=np.isfinite(t)&np.isfinite(b)
            for f,ps in results.values(): common &= np.isfinite(ps[k-1])
            base=metrics(np.where(common,b,np.nan),t)['RMSE']
            for m,(f,ps) in results.items(): rows.append(dict(algorithm=m,minutes=k*dt,**metrics(np.where(common,ps[k-1],np.nan),t),baseline_RMSE=base))
        st.session_state['result']=(a,b,lo,hi,truths,results,rows,dt,warnings,perf_counter()-start)
        st.session_state['signature']=sig
    if 'result' not in st.session_state: return
    a,b,lo,hi,truths,results,rows,dt,warnings,elapsed=st.session_state['result']
    st.caption(f'计算耗时 {elapsed:.2f} 秒；结果保存在当前会话。')
    for warning in warnings: st.warning(warning)
    if rows:
        df=pd.DataFrame(rows); st.dataframe(df); st.line_chart(df.pivot(index='minutes',columns='algorithm',values='RMSE').assign(Persistence_baseline=df.groupby('minutes').baseline_RMSE.first())); st.caption('同一时效采用共同有效像元；覆盖率过低时误差不具代表性。'); st.download_button('下载评价 CSV',df.to_csv(index=False),'metrics.csv')
    else: st.info('没有匹配的未来观测帧，无法计算误差。')
    m=st.selectbox('查看算法结果',list(results)); f,ps=results[m]
    fig=Figure(figsize=(12,4)); ax=fig.subplots(1,3)
    for z,img,title in zip(ax,[a,b,b],['Previous','Current','Flow (px/step)']): z.imshow(img,cmap='gray_r',vmin=lo,vmax=hi); z.set_title(title)
    s=max(4,min(b.shape)//20); yy,xx=np.mgrid[0:b.shape[0]:s,0:b.shape[1]:s]; ax[2].quiver(xx,yy,f[::s,::s,0],f[::s,::s,1],color='cyan',angles='xy',scale_units='xy',scale=.35); show(fig)
    fig=Figure(figsize=(12,4)); ax=fig.subplots(1,3); lim=max(float(np.max(np.abs(f))),.01)
    for z,img,title in zip(ax,[f[...,0],f[...,1],np.linalg.norm(f,axis=-1)],['u','v','Speed']):
        im=z.imshow(img,cmap='viridis' if title=='Speed' else 'coolwarm',vmin=0 if title=='Speed' else -lim,vmax=lim if title!='Speed' else max(float(img.max()),.01)); z.set_title(title); fig.colorbar(im,ax=z,label='px/step',shrink=.7)
    show(fig); st.caption('箭头放大约2.86倍；位移单位为像素/步。')
    k=st.slider('查看预测步',1,len(ps),1) if len(ps)>1 else 1
    p=ps[k-1]; t=truths.get(k); fig=Figure(figsize=(11,3)); z=np.atleast_1d(fig.subplots(1,3 if t is not None else 1)); z[0].imshow(p,cmap='gray_r',vmin=lo,vmax=hi); z[0].set_title(f'+{k*dt:g} min')
    if t is not None:
        z[1].imshow(t,cmap='gray_r',vmin=lo,vmax=hi); z[1].set_title('Truth'); e=p-t; l=max(float(np.nanmax(np.abs(e))) if np.isfinite(e).any() else 0,.01); im=z[2].imshow(e,cmap='coolwarm',vmin=-l,vmax=l); z[2].set_title('Error'); fig.colorbar(im,ax=z[2])
    show(fig)
    if st.checkbox('生成当前算法 GIF'):
        frames=[Image.fromarray(np.nan_to_num(np.clip((hi-p)/(hi-lo)*255,0,255)).astype('uint8')) for p in [b]+ps]; buf=io.BytesIO(); frames[0].save(buf,format='GIF',save_all=True,append_images=frames[1:],duration=650,loop=0); st.image(buf.getvalue()); st.download_button('下载 GIF',buf.getvalue(),m+'.gif')
    if st.checkbox('准备全部预测及光流 NPZ'):
        exports={}
        for name,(f,ps) in results.items(): exports[name+'_flow']=f; exports[name+'_predictions']=np.stack(ps)
        buf=io.BytesIO(); np.savez_compressed(buf,minutes=np.arange(1,steps+1)*dt,**exports); st.download_button('下载 NPZ',buf.getvalue(),'forecast.npz')
    if st.button('释放当前实验结果'):
        st.session_state.pop('result',None); st.session_state.pop('signature',None); st.rerun()

mode=st.radio('数据来源',['模拟数据','上传 HDF5 文件'],horizontal=True)
try:
    if mode=='模拟数据': run(scan(Path(__file__).parent/'demo_data'),'demo')
    else:
        limit=st.radio('上传容量模式',['云端稳健（单个200 MiB，总计400 MiB）','大文件（单个500 MiB，总计1000 MiB，建议本地使用）'])
        single,total,count=(200,400,12) if limit.startswith('云端') else (500,1000,24)
        st.caption(f'最多{count}帧；单文件{single} MiB，总计{total} MiB。大文件模式可能超出云端内存。')
        uploads=st.file_uploader('上传连续文件',type=['hdf','hdf5','h5'],accept_multiple_files=True)
        if uploads:
            if len(uploads)>count or sum(u.size for u in uploads)>total*1024**2 or any(u.size>single*1024**2 for u in uploads): raise ValueError('超过当前模式上传限制，请减少文件或切换模式')
            with TemporaryDirectory() as folder:
                ids=[]
                for j,u in enumerate(uploads):
                    sub=Path(folder)/str(j); sub.mkdir(); data=u.getbuffer(); ids.append((u.name,hashlib.sha256(data).hexdigest())); (sub/Path(u.name).name).write_bytes(data)
                run(scan(folder),tuple(ids))
        else:
            st.session_state.pop('result',None); st.session_state.pop('signature',None)
except Exception as e:
    st.error(f'运行失败：{e}')
st.info('仅使用同一卫星、通道、投影、区域的连续 HDF5 文件。模拟数据不是卫星实测。请勿上传敏感数据。')
