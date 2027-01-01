from __future__ import annotations
import numpy as np
import torch
from flood_metrics import binary_metrics, reliability_bins, predictive_entropy, risk_coverage, uncertainty_deciles, uncertainty_error_metrics


def probs_to_logits(p):
    p=np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6); return np.log(p/(1-p))


def fit_temperature_from_logits(logits, target, valid=None, max_iter=100):
    z=np.asarray(logits).ravel().astype("float32"); y=np.asarray(target).ravel().astype("float32")
    if valid is not None:
        m=np.asarray(valid).ravel().astype(bool); z,y=z[m],y[m]
    zz=torch.tensor(z); yy=torch.tensor(y); logT=torch.nn.Parameter(torch.zeros(()))
    opt=torch.optim.LBFGS([logT],lr=0.1,max_iter=max_iter,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); T=torch.exp(logT); loss=torch.nn.functional.binary_cross_entropy_with_logits(zz/T,yy); loss.backward(); return loss
    opt.step(closure); return float(torch.exp(logT).detach().cpu())


def apply_temperature_logits(logits,T): return 1/(1+np.exp(-np.asarray(logits)/float(T)))


def calibration_bundle(prob,target,valid=None,threshold=0.5,n_bins=15):
    return {"metrics":binary_metrics(prob,target,threshold,valid),"bins":reliability_bins(prob,target,n_bins,valid)}


def uncertainty_bundle(prob,target,uncertainty,valid=None,threshold=0.5):
    out=uncertainty_error_metrics(uncertainty,prob,target,threshold,valid)
    out["risk_coverage"]=risk_coverage(uncertainty,prob,target,threshold,20,valid)
    out["deciles"]=uncertainty_deciles(uncertainty,prob,target,threshold,valid,bins=10)
    return out
