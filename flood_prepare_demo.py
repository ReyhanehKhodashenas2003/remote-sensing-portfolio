from pathlib import Path
import argparse, numpy as np, pandas as pd, rasterio
from rasterio.transform import from_origin

def write(path,arr):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if arr.ndim==2: arr=arr[None]
    prof=dict(driver='GTiff',height=arr.shape[1],width=arr.shape[2],count=arr.shape[0],dtype='float32',crs='EPSG:32639',transform=from_origin(0,2560,10,10))
    with rasterio.open(path,'w',**prof) as ds: ds.write(arr.astype('float32'))

def main(root):
    root=Path(root); rows=[]; rng=np.random.default_rng(7)
    events=['E_train1','E_train2','E_val','E_test']
    split={'E_train1':'train','E_train2':'train','E_val':'val','E_test':'test'}
    for ev in events:
        for i in range(3):
            h=w=64; yy,xx=np.mgrid[:h,:w]; cx=20+8*i; cy=30; flood=((xx-cx)**2+(yy-cy)**2<150).astype('float32')
            s1=np.stack([0.7-0.45*flood+0.05*rng.normal(size=(h,w)),0.6-0.35*flood+0.05*rng.normal(size=(h,w))])
            s2=np.stack([0.2+0.1*rng.random((h,w)),0.35+0.15*flood,0.3+0.1*rng.random((h,w)),0.5-0.3*flood,0.4-0.25*flood,0.3-0.2*flood])
            dem=(yy/h+0.05*rng.normal(size=(h,w)))[None]
            d=root/ev/f'p{i}'; write(d/'s1.tif',s1); write(d/'s2.tif',s2); write(d/'dem.tif',dem); write(d/'mask.tif',flood)
            rows.append(dict(event_id=ev,patch_id=f'{ev}_{i}',split=split[ev],s1=str(d/'s1.tif'),s2=str(d/'s2.tif'),dem=str(d/'dem.tif'),mask=str(d/'mask.tif'),domain='demo'))
    pd.DataFrame(rows).to_csv(root/'index.csv',index=False); print(root/'index.csv')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',default='demo_data'); a=p.parse_args(); main(a.root)
