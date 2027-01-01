from __future__ import annotations
from pathlib import Path
import json, random
import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset


def _read(path, bands=None):
    with rasterio.open(path) as ds:
        arr=ds.read() if bands is None else ds.read(bands)
        prof=ds.profile.copy()
    return arr.astype("float32"),prof


def _single(path):
    a,p=_read(path); return a[0],p


def robust_scale(x, lo, hi):
    x=np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    lo=np.asarray(lo)[:,None,None]; hi=np.asarray(hi)[:,None,None]
    return np.clip((x-lo)/(hi-lo+1e-6),0,1).astype("float32")


class TrainingNormalizer:
    def __init__(self, lo=None, hi=None, channel_names=None):
        self.lo=lo; self.hi=hi; self.channel_names=channel_names or []
    def fit(self, arrays, channel_names, max_pixels_per_array=20000):
        vals=[[] for _ in channel_names]
        rng=np.random.default_rng(12345)
        for x in arrays:
            for c in range(x.shape[0]):
                a=x[c].ravel(); a=a[np.isfinite(a)]
                if len(a)>max_pixels_per_array: a=rng.choice(a,max_pixels_per_array,replace=False)
                vals[c].append(a)
        self.lo=np.array([np.percentile(np.concatenate(v),2) for v in vals],dtype=float)
        self.hi=np.array([np.percentile(np.concatenate(v),98) for v in vals],dtype=float)
        self.channel_names=list(channel_names); return self
    def transform(self,x): return robust_scale(x,self.lo,self.hi)
    def save(self,path): Path(path).write_text(json.dumps({"lo":self.lo.tolist(),"hi":self.hi.tolist(),"channel_names":self.channel_names},indent=2),encoding="utf-8")
    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text(encoding="utf-8")); return cls(np.array(d["lo"]),np.array(d["hi"]),d.get("channel_names",[]))


def _get(row, key, default=None):
    try:
        if hasattr(row, "index") and key in row.index:
            return row[key]
    except Exception:
        pass
    if isinstance(row, dict):
        return row.get(key, default)
    return getattr(row, key, default)


def load_modalities(row, s2_bands=None, include_s2=True, include_dem=True, include_indices=True):
    """Return SAR tensor, optical+DEM tensor, names, mask, valid, reference path.

    Accepted index schemas:
      1) s1 (multi-band TIFF), s2 (multi-band TIFF), dem, mask[, valid_mask]
      2) vv, vh, optional b2,b3,b4,b8,b11,b12, dem, mask
      3) image (multi-band TIFF) + mask. For image schema, config must set channel slicing externally.
    """
    names_sar=[]; names_opt=[]
    if _get(row,"s1") and isinstance(_get(row,"s1"),str) and Path(_get(row,"s1")).exists():
        sar,_=_read(_get(row,"s1")); names_sar=[f"s1_b{i+1}" for i in range(sar.shape[0])]
    elif _get(row,"vv") and _get(row,"vh"):
        vv,_=_single(_get(row,"vv")); vh,_=_single(_get(row,"vh")); sar=np.stack([vv,vh]); names_sar=["VV","VH"]
    elif _get(row,"image") and isinstance(_get(row,"image"),str) and Path(_get(row,"image")).exists():
        allx,_=_read(_get(row,"image")); sar=allx[:2]; names_sar=["image_b1","image_b2"]
    else:
        raise FileNotFoundError("No SAR input found. Expected s1, vv/vh, or image columns.")

    opt=[]
    if include_s2:
        if _get(row,"s2") and isinstance(_get(row,"s2"),str) and Path(_get(row,"s2")).exists():
            s2,_=_read(_get(row,"s2"))
            if s2_bands:
                idx=[int(i) for i in s2_bands]
                s2=s2[idx]
            opt.extend(list(s2)); names_opt.extend([f"S2_{i+1}" for i in range(s2.shape[0])])
        else:
            keys=["b2","b3","b4","b8","b11","b12"]
            for k in keys:
                v=_get(row,k)
                if isinstance(v,str) and Path(v).exists():
                    a,_=_single(v); opt.append(a); names_opt.append(k.upper())
    if include_indices and len(opt)>=4:
        # If canonical B3/B8/B11 positions are unavailable, indices are not added.
        nmap={n:i for i,n in enumerate(names_opt)}
        if "B3" in nmap and "B8" in nmap:
            b3,b8=opt[nmap["B3"]],opt[nmap["B8"]]; opt.append((b3-b8)/(b3+b8+1e-6)); names_opt.append("NDWI")
        if "B3" in nmap and "B11" in nmap:
            b3,b11=opt[nmap["B3"]],opt[nmap["B11"]]; opt.append((b3-b11)/(b3+b11+1e-6)); names_opt.append("MNDWI")
    if include_dem:
        v=_get(row,"dem")
        if isinstance(v,str) and Path(v).exists():
            dem,_=_single(v); opt.append(dem); names_opt.append("DEM")
    if not opt:
        # A zero-channel optical branch is represented by one zero plane for shape stability.
        opt=[np.zeros_like(sar[0])]; names_opt=["NO_OPTICAL"]
    opt=np.stack(opt).astype("float32")
    mask,profile=_single(_get(row,"mask"))
    valid=np.isfinite(mask)
    # Common GEOID convention: 0 background, 1 permanent water, 2 flood, 255 invalid.
    if np.nanmax(mask)>1:
        valid &= (mask!=255)
        y=(mask==2).astype("float32")
    else:
        y=(np.nan_to_num(mask)>0).astype("float32")
    vm=_get(row,"valid_mask")
    if isinstance(vm,str) and Path(vm).exists():
        v,_=_single(vm); valid &= (v>0)
    return sar.astype("float32"),opt,names_sar,names_opt,y.astype("float32"),valid.astype("float32"),str(_get(row,"mask")),profile


class MultiSensorDataset(Dataset):
    def __init__(self, frame, normalizer_sar=None, normalizer_opt=None, train=False, include_s2=True, include_dem=True, include_indices=True):
        self.frame=frame.reset_index(drop=True); self.ns=normalizer_sar; self.no=normalizer_opt; self.train=train
        self.include_s2=include_s2; self.include_dem=include_dem; self.include_indices=include_indices
    def __len__(self): return len(self.frame)
    def __getitem__(self,i):
        r=self.frame.iloc[i]
        sar,opt,_,_,y,valid,ref,_=load_modalities(r,include_s2=self.include_s2,include_dem=self.include_dem,include_indices=self.include_indices)
        if self.ns is not None: sar=self.ns.transform(sar)
        else:
            lo=np.percentile(sar,(2),axis=(1,2)); hi=np.percentile(sar,(98),axis=(1,2)); sar=robust_scale(sar,lo,hi)
        if self.no is not None: opt=self.no.transform(opt)
        else:
            lo=np.percentile(opt,(2),axis=(1,2)); hi=np.percentile(opt,(98),axis=(1,2)); opt=robust_scale(opt,lo,hi)
        y=y[None]; valid=valid[None]
        if self.train:
            if random.random()<0.5: sar=sar[:,:,::-1].copy(); opt=opt[:,:,::-1].copy(); y=y[:,:,::-1].copy(); valid=valid[:,:,::-1].copy()
            if random.random()<0.5: sar=sar[:,::-1,:].copy(); opt=opt[:,::-1,:].copy(); y=y[:,::-1,:].copy(); valid=valid[:,::-1,:].copy()
        meta={"patch_id":str(_get(r,"patch_id",i)),"event_id":str(_get(r,"event_id","unknown")),"domain":str(_get(r,"domain","unknown")),"protocol":str(_get(r,"protocol",_get(r,"split","unknown"))),"ref":ref}
        return torch.from_numpy(sar),torch.from_numpy(opt),torch.from_numpy(y),torch.from_numpy(valid),meta


def audit_event_leakage(df):
    if "event_id" not in df.columns or "split" not in df.columns: return {"ok":False,"reason":"event_id/split missing"}
    sets={s:set(df.loc[df.split==s,"event_id"].astype(str)) for s in sorted(df.split.dropna().unique())}
    overlaps={}
    keys=list(sets)
    for i,a in enumerate(keys):
        for b in keys[i+1:]:
            inter=sorted(sets[a]&sets[b])
            if inter: overlaps[f"{a}__{b}"]=inter
    return {"ok":not overlaps,"events_by_split":{k:sorted(v) for k,v in sets.items()},"overlaps":overlaps}


def assign_eventwise_split(df, seed=42, train=0.65, val=0.15):
    if "event_id" not in df.columns: raise ValueError("event_id is required for leakage-safe splitting")
    events=sorted(df.event_id.astype(str).unique()); rng=np.random.default_rng(seed); rng.shuffle(events)
    n=len(events); ntr=max(1,int(round(train*n))); nval=max(1,int(round(val*n))) if n>=3 else 0
    train_e=set(events[:ntr]); val_e=set(events[ntr:ntr+nval]); test_e=set(events[ntr+nval:])
    if not test_e: test_e={events[-1]}; train_e.discard(events[-1])
    out=df.copy(); out["split"]=out.event_id.astype(str).map(lambda e:"train" if e in train_e else ("val" if e in val_e else "test"))
    return out
