from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import DataLoader
from flood_models import forward_model, enable_dropout
from flood_metrics import binary_metrics, predictive_entropy
from flood_utils import ensure_dir


def save_geotiff(arr, ref, out, dtype="float32"):
    with rasterio.open(ref) as ds: profile=ds.profile.copy()
    profile.update(count=1,dtype=dtype,compress="deflate",nodata=None)
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    with rasterio.open(out,"w",**profile) as dst: dst.write(np.asarray(arr).astype(dtype),1)


def predict_dataset(model, model_name, ds, device="cpu", batch_size=4, save_dir=None, mc_passes=0):
    dev=torch.device(device); loader=DataLoader(ds,batch_size=batch_size,shuffle=False,num_workers=0); model.to(dev)
    probs=[]; ys=[]; valids=[]; metas=[]; vars_=[]; ents=[]; lat=[]
    model.eval()
    for sar,op,y,v,meta in loader:
        sar,op=sar.to(dev),op.to(dev)
        t0=time.perf_counter()
        if mc_passes and mc_passes>1:
            model.eval(); enable_dropout(model); samples=[]
            with torch.no_grad():
                for _ in range(mc_passes): samples.append(torch.sigmoid(forward_model(model,model_name,sar,op)))
            s=torch.stack(samples); p=s.mean(0); var=s.var(0,unbiased=False); ent=-(p*torch.log(p+1e-7)+(1-p)*torch.log(1-p+1e-7))
        else:
            with torch.no_grad(): p=torch.sigmoid(forward_model(model,model_name,sar,op)); var=torch.zeros_like(p); ent=-(p*torch.log(p+1e-7)+(1-p)*torch.log(1-p+1e-7))
        lat.append((time.perf_counter()-t0)*1000/max(1,sar.shape[0]))
        p=p.cpu().numpy(); var=var.cpu().numpy(); ent=ent.cpu().numpy(); yy=y.numpy(); vv=v.numpy()
        probs.append(p); vars_.append(var); ents.append(ent); ys.append(yy); valids.append(vv)
        # default collate turns meta dict values into lists
        bs=p.shape[0]
        for j in range(bs):
            m={k:(meta[k][j] if isinstance(meta[k],(list,tuple)) else (meta[k][j].item() if hasattr(meta[k],"__len__") and not isinstance(meta[k],str) else meta[k])) for k in meta}
            metas.append(m)
            if save_dir:
                od=ensure_dir(save_dir); pid=str(m.get("patch_id",len(metas)-1)); ref=str(m.get("ref"))
                if Path(ref).exists():
                    save_geotiff(p[j,0],ref,od/f"{pid}_probability.tif"); save_geotiff(ent[j,0],ref,od/f"{pid}_entropy.tif");
                    if mc_passes and mc_passes>1: save_geotiff(var[j,0],ref,od/f"{pid}_mc_variance.tif")
    P=np.concatenate(probs,0); Y=np.concatenate(ys,0); V=np.concatenate(valids,0); VAR=np.concatenate(vars_,0); ENT=np.concatenate(ents,0)
    metrics=binary_metrics(P,Y,valid=V)
    metrics["inference_ms_per_patch"]=float(np.mean(lat)); metrics["mc_passes"]=int(mc_passes or 0)
    return {"prob":P,"target":Y,"valid":V,"variance":VAR,"entropy":ENT,"metas":metas,"metrics":metrics}
