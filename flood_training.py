from __future__ import annotations
from pathlib import Path
import time, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from flood_models import build_model, forward_model
from flood_metrics import binary_metrics
from flood_utils import seed_everything, ensure_dir, json_dump


def masked_bce_dice(logits,y,valid,lambda_bce=0.5,pos_weight=None):
    valid=valid.float(); y=y.float()
    if pos_weight is None:
        loss_px=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction="none")
    else:
        loss_px=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction="none",pos_weight=torch.tensor([pos_weight],device=logits.device))
    bce=(loss_px*valid).sum()/(valid.sum()+1e-6)
    p=torch.sigmoid(logits)*valid; yy=y*valid
    inter=(p*yy).sum((1,2,3)); den=p.sum((1,2,3))+yy.sum((1,2,3))
    dice=(1-(2*inter+1)/(den+1)).mean()
    return lambda_bce*bce+(1-lambda_bce)*dice


def train_model(model_name, train_ds, val_ds, out_dir, seed=42, epochs=30, batch_size=8, lr=1e-3, device="cpu", patience=8, lambda_bce=0.5, pos_weight=None):
    seed_everything(seed); out=ensure_dir(out_dir); dev=torch.device(device)
    sample=train_ds[0]; sar_ch=sample[0].shape[0]; opt_ch=sample[1].shape[0]
    model=build_model(model_name,sar_ch,opt_ch).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    tr=DataLoader(train_ds,batch_size=batch_size,shuffle=True,num_workers=0)
    va=DataLoader(val_ds,batch_size=batch_size,shuffle=False,num_workers=0) if val_ds is not None and len(val_ds) else None
    best=float("inf"); bad=0; hist=[]; best_path=out/"best.pt"
    for ep in range(1,epochs+1):
        t0=time.time(); model.train(); losses=[]
        for sar,op,y,v,_ in tr:
            sar,op,y,v=sar.to(dev),op.to(dev),y.to(dev),v.to(dev); opt.zero_grad()
            z=forward_model(model,model_name,sar,op); loss=masked_bce_dice(z,y,v,lambda_bce,pos_weight); loss.backward(); opt.step(); losses.append(float(loss.item()))
        val_loss=float(np.mean(losses))
        if va is not None:
            model.eval(); vl=[]
            with torch.no_grad():
                for sar,op,y,v,_ in va:
                    sar,op,y,v=sar.to(dev),op.to(dev),y.to(dev),v.to(dev); z=forward_model(model,model_name,sar,op); vl.append(float(masked_bce_dice(z,y,v,lambda_bce,pos_weight).item()))
            val_loss=float(np.mean(vl))
        row={"epoch":ep,"train_loss":float(np.mean(losses)),"val_loss":val_loss,"seconds":time.time()-t0}; hist.append(row)
        pd.DataFrame(hist).to_csv(out/"history.csv",index=False)
        state={"model":model.state_dict(),"model_name":model_name,"sar_channels":sar_ch,"opt_channels":opt_ch,"seed":seed,"epoch":ep}
        torch.save(state,out/"last.pt")
        if val_loss<best-1e-6:
            best=val_loss; bad=0; torch.save(state,best_path)
        else:
            bad+=1
            if bad>=patience: break
    return best_path


def load_model_checkpoint(path, device="cpu"):
    state=torch.load(path,map_location=device)
    model=build_model(state["model_name"],state["sar_channels"],state.get("opt_channels",1)).to(device)
    model.load_state_dict(state["model"]); model.eval(); return model,state

def finetune_checkpoint(checkpoint, model_name, train_ds, val_ds, out_dir, seed=42, epochs=8, batch_size=4, lr=1e-4, device="cpu", head_only=False, patience=4):
    seed_everything(seed); out=ensure_dir(out_dir); dev=torch.device(device)
    model,state=load_model_checkpoint(checkpoint,dev)
    if head_only:
        for p in model.parameters(): p.requires_grad=False
        # unfreeze any obvious final/head/decoder output modules
        for n,p in model.named_parameters():
            if any(k in n.lower() for k in ["head","out","segmentation_head","decoder.head"]): p.requires_grad=True
    pars=[p for p in model.parameters() if p.requires_grad]
    if not pars: raise RuntimeError("No trainable parameters after head-only selection")
    opt=torch.optim.AdamW(pars,lr=lr,weight_decay=1e-4)
    tr=DataLoader(train_ds,batch_size=batch_size,shuffle=True,num_workers=0); va=DataLoader(val_ds,batch_size=batch_size,shuffle=False,num_workers=0) if val_ds is not None and len(val_ds) else None
    best=float('inf'); bad=0; hist=[]; best_path=out/'best.pt'
    for ep in range(1,epochs+1):
        model.train(); losses=[]
        for sar,op,y,v,_ in tr:
            sar,op,y,v=sar.to(dev),op.to(dev),y.to(dev),v.to(dev); opt.zero_grad(); z=forward_model(model,model_name,sar,op); loss=masked_bce_dice(z,y,v); loss.backward(); opt.step(); losses.append(float(loss.item()))
        score=float(np.mean(losses))
        if va is not None:
            model.eval(); vl=[]
            with torch.no_grad():
                for sar,op,y,v,_ in va:
                    sar,op,y,v=sar.to(dev),op.to(dev),y.to(dev),v.to(dev); vl.append(float(masked_bce_dice(forward_model(model,model_name,sar,op),y,v).item()))
            score=float(np.mean(vl))
        hist.append({'epoch':ep,'train_loss':float(np.mean(losses)),'val_loss':score}); pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
        newstate={**state,'model':model.state_dict(),'seed':seed,'epoch':ep,'finetuned':True,'head_only':head_only}
        torch.save(newstate,out/'last.pt')
        if score<best-1e-6: best=score; bad=0; torch.save(newstate,best_path)
        else:
            bad+=1
            if bad>=patience: break
    return best_path
