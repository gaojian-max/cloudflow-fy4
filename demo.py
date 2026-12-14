from pathlib import Path
import numpy as np,h5py,cv2
from datetime import datetime,timedelta
p=Path(__file__).parent/'demo_data';p.mkdir(exist_ok=True)
y,x=np.indices((192,256)); a=290-55*np.exp(-((x-85)**2/900+(y-90)**2/400))-25*np.exp(-((x-130)**2/300+(y-60)**2/500)); a+=2*np.sin(x/5)*np.cos(y/7)
for i in range(8):
 b=cv2.warpAffine(a.astype('float32'),np.float32([[1,0,3*i],[0,1,2*i]]),(256,192),borderMode=cv2.BORDER_REPLICATE)
 t=(datetime(2025,1,1)+timedelta(minutes=10*i)).strftime('%Y%m%d%H%M%S')
 with h5py.File(p/f'DEMO_{t}.HDF','w') as f:
  f['Data/NOMChannel12']=np.round((b-180)*10).astype('uint16'); f['Calibration/CALChannel12']=180+np.arange(2000)/10
print(p)
